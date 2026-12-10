//! A peer engine process's server side of the peer channel: dispatches incoming jobs from the
//! scheduler node onto this process's [`Route`] and executes data-plane operations in order.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};
use service::{Connection, lock};
use storage::runtime::{Completion, GroupId, Request};

use super::messages::{
    self, DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply,
    PeerReclaim, ToPeer,
};
use super::peers::Liveness;
use super::route::Route;
use crate::batch::BatchOutput;
use crate::process::control::host::CancelSignal;
use crate::process::sanitizer::turnstile::{GroupKey, TurnstileHub};
use crate::worker::completion::{Status, Submission, SubmissionId};
use crate::worker::{Error, Result};

/// What a peer runs a data plane's operation with: its typed [`OperatedReply`], or its failure in
/// words. It runs on the peer's operations thread, one operation at a time, and [`Upstream`]
/// frames the reply directly into [`MainProcessResponse::Operated`].
pub(crate) type Operate =
    Box<dyn FnMut(DataOperation) -> std::result::Result<OperatedReply, String> + Send>;

/// A data plane's operation, with the number of the request that carried it.
type Operation = (u64, DataOperation);

/// One job of this process's ranks the responder waits for, in the order it was passed: the
/// number of the frame that carried it, the group whose ended sequence its response states (none
/// for a generation's switch, commit or rollback), its submission, and whether the responder must
/// await completion of any pending local upstream-notifying (`notify_upstream == true`) sanitizer
/// turn on this host right after `submission` completes (`QuiesceTurnstile { wait_peer_turn: true }`).
type Awaited = (u64, Option<GroupId>, Submission, bool);

/// A peer's side of its connection to the scheduler node: hands every job the scheduler node
/// sends to this process's ranks, and responds to each once its ranks completed it.
pub struct Upstream {
    closing: Arc<AtomicBool>,
    watch_cancel: Arc<CancelSignal>,
    responses: Sender<FromPeer>,
    wake: service::Wake,
    /// The link's thread, which returns the connection when the scheduler node closed it in
    /// order.
    link: Mutex<Option<JoinHandle<Option<Connection>>>>,
    /// The responders and the operations thread.
    threads: Mutex<Vec<JoinHandle<()>>>,
    /// The connection the scheduler node closed in order, kept once [`Upstream::close`] ended
    /// the threads and until this is dropped: its close tells the scheduler node, which waits
    /// for it, that this process's orderly close ended (module documentation).
    held: Mutex<Option<Connection>>,
}

impl Upstream {
    /// Serves the scheduler node's jobs arriving on `channel` with `route` while refusing
    /// data-plane operations.
    ///
    /// # Errors
    ///
    /// When a thread cannot start.
    pub fn serve_jobs(
        channel: Connection,
        route: Arc<Route>,
        liveness: Arc<Liveness>,
    ) -> Result<Self> {
        Self::serve(
            channel,
            route,
            liveness,
            Box::new(|_| Err("this peer runs no operation".to_owned())),
        )
    }

    /// Serves the scheduler node's requests arriving on `channel` with `route`, this process's
    /// ranks, running each data plane's operation with `operate`; a close of the connection
    /// marks `liveness` lost, and the scheduler node's orderly close marks it closed.
    ///
    /// Five threads: the link, which owns the connection and hands every job to the ranks in
    /// the order it arrived; the responder, which waits for each batch and generation job in that
    /// order (each worker takes its jobs in that order) and gives its response to the link, with
    /// the group's ended sequence as this process knows it then; the table responder, which waits
    /// for [`MainProcessRequest::Stamp`] and [`MainProcessRequest::Map`] in arrival order without
    /// waiting behind an in-flight batch whose device work still runs (matching `WorkerExecutor`'s
    /// dedicated stamp waiter so a step's `Commit`/`Release` stamps and subsequent `Grow`s never
    /// stall behind the active GPU batch on a remote host); the readiness responder, which waits
    /// in the same way for each question whether a generation's buckets are ready
    /// ([`MainProcessRequest::Ready`]), which no job's response waits behind; and the operations
    /// thread, which runs the data plane's operations one at a time in the order they arrived.
    ///
    /// # Errors
    ///
    /// When a thread cannot start.
    pub(crate) fn serve(
        channel: Connection,
        route: Arc<Route>,
        liveness: Arc<Liveness>,
        mut operate: Operate,
    ) -> Result<Self> {
        // Keep already-spawned threads in an RAII rollback guard so if any later thread fails to
        // spawn, the channels close first and earlier threads are joined instead of leaked.
        struct Spawned {
            threads: Vec<JoinHandle<()>>,
        }
        impl Drop for Spawned {
            fn drop(&mut self) {
                for thread in self.threads.drain(..) {
                    let _ = thread.join();
                }
            }
        }
        let mut spawned = Spawned {
            threads: Vec::with_capacity(5),
        };

        let (responses, responded) = crossbeam_channel::unbounded::<FromPeer>();
        let (waiting, awaited) = crossbeam_channel::unbounded::<Awaited>();
        let (tables, tabled) = crossbeam_channel::unbounded::<Awaited>();
        let (readying, readiness) = crossbeam_channel::unbounded::<Awaited>();
        let (cold_readying, cold_readiness) = crossbeam_channel::unbounded::<Awaited>();
        let (operations, operating) = crossbeam_channel::unbounded::<(u64, DataOperation)>();
        let (turnstile_watches, watching_turnstile) = crossbeam_channel::unbounded::<u64>();
        let closing = Arc::new(AtomicBool::new(false));
        let watch_cancel = Arc::new(CancelSignal::default());
        let wake = channel.wake();
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let peer_turnstiles = slot_ctx.turnstiles.clone();
        let peer_engine = slot_ctx.epoch_key.as_ref().map(|(_, _, engine)| *engine);

        spawned.threads.push(respond(
            "peer-responder",
            awaited,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
            peer_turnstiles.clone(),
        )?);
        spawned.threads.push(respond(
            "peer-tables",
            tabled,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
            None,
        )?);
        spawned.threads.push(respond(
            "peer-readiness",
            readiness,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
            None,
        )?);
        spawned.threads.push(respond(
            "peer-cold-readiness",
            cold_readiness,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
            None,
        )?);

        let operator = {
            let responses = responses.clone();
            let wake = wake.clone();
            let slot_ctx = slot_ctx.clone();

            std::thread::Builder::new()
                .name("peer-operations".into())
                .spawn(move || {
                    let _ctx = slot_ctx.enter();
                    for (id, operation) in operating {
                        let response = match operate(operation) {
                            Ok(reply) => MainProcessResponse::Operated { reply },
                            Err(reason) => MainProcessResponse::failed(reason, &[], 0),
                        };
                        if responses.send(FromPeer { id, response }).is_err() {
                            return;
                        }
                        wake.wake();
                    }
                })
                .map_err(|error| {
                    Error::transport_source("starting the peer's operations thread", error)
                })?
        };
        spawned.threads.push(operator);

        let turnstile_watcher = {
            let responses = responses.clone();
            let wake = wake.clone();
            let cancel = Arc::clone(&watch_cancel);
            let hub = peer_turnstiles.clone();
            std::thread::Builder::new()
                .name("peer-turnstile".into())
                .spawn(move || {
                    let mut last_token = None;
                    for id in watching_turnstile {
                        let Some(cancel_fd) = cancel.wake_fd() else {
                            return;
                        };
                        let Some(hub) = hub.as_ref() else {
                            return;
                        };
                        let Some(token) = hub.wait_request_or_cancel(last_token, cancel_fd) else {
                            return;
                        };
                        last_token = Some(token);
                        let response = MainProcessResponse::result(BatchOutput::default(), &[], 0);
                        if responses.send(FromPeer { id, response }).is_err() {
                            return;
                        }
                        wake.wake();
                    }
                })
                .map_err(|error| {
                    Error::transport_source("starting the peer's turnstile watcher thread", error)
                })?
        };
        spawned.threads.push(turnstile_watcher);

        let link = {
            let closing = Arc::clone(&closing);
            let outbound = responses.clone();
            let outbound_wake = wake.clone();
            let watch_cancel = Arc::clone(&watch_cancel);

            std::thread::Builder::new()
                .name("peer-upstream".into())
                .spawn(move || {
                    let lanes = DispatchLanes {
                        waiting: &waiting,
                        tables: &tables,
                        readying: &readying,
                        cold_readying: &cold_readying,
                        operations: &operations,
                        responses: &outbound,
                        wake: &outbound_wake,
                        turnstile_watches: &turnstile_watches,
                    };
                    let held = upstream_link(
                        channel,
                        route.as_ref(),
                        lanes,
                        &responded,
                        (&liveness, &closing),
                        (peer_turnstiles.as_deref(), peer_engine),
                    );
                    watch_cancel.trigger();
                    held
                })
                .map_err(|error| Error::transport_source("starting the peer link", error))?
        };

        let threads = std::mem::take(&mut spawned.threads);
        Ok(Self {
            closing,
            watch_cancel,
            responses,
            wake,
            link: Mutex::new(Some(link)),
            threads: Mutex::new(threads),
            held: Mutex::new(None),
        })
    }

    /// Returns a non-blocking notifier that relays unsolicited peer Storage Server reclaim
    /// signals (`Event::Reclaim` / `Event::LiftReclaim`) to the scheduler node over this link.
    pub(crate) fn reclaim_notifier(&self) -> impl Fn(PeerReclaim) + Send + 'static {
        let responses = self.responses.clone();
        let wake = self.wake.clone();
        move |signal| {
            let response = match signal {
                PeerReclaim::Reclaim { gpu, bytes } => MainProcessResponse::Reclaim { gpu, bytes },
                PeerReclaim::LiftReclaim { gpu } => MainProcessResponse::LiftReclaim { gpu },
            };
            if responses.send(FromPeer { id: 0, response }).is_ok() {
                wake.wake();
            }
        }
    }

    /// Ends the link's threads, which release what they hold of this process (the route, the
    /// operations' weight binding). A connection the scheduler node closed in order is kept
    /// until this is dropped, the last step of the process's orderly close: the scheduler node
    /// waits for its close. Any other connection closes now, which the scheduler node reads as
    /// this process's end.
    pub fn close(&self) {
        self.closing.store(true, Ordering::Release);
        self.watch_cancel.trigger();
        self.wake.wake();

        if let Some(link) = lock(&self.link).take() {
            match link.join() {
                Ok(held) => *lock(&self.held) = held,
                Err(_) => tracing::warn!("a peer link's thread panicked"),
            }
        }
        for thread in std::mem::take(&mut *lock(&self.threads)) {
            if thread.join().is_err() {
                tracing::warn!("a peer link's thread panicked");
            }
        }
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.close();
        if let Some(held) = lock(&self.held).take() {
            held.shutdown();
        }
    }
}

/// Starts the thread `name` that waits for each of `awaited`'s submissions in the order they
/// arrive and queues its response for the link: `responses` takes it, and the link's wake has it
/// sent. A response states the group's ended sequence as this process knows it once the job
/// completed.
///
/// # Errors
///
/// When the thread cannot start.
fn respond(
    name: &'static str,
    awaited: Receiver<Awaited>,
    (responses, wake): (Sender<FromPeer>, service::Wake),
    route: Arc<Route>,
    turnstiles: Option<Arc<TurnstileHub>>,
) -> Result<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            for (id, group, submission, wait_peer_turn) in awaited {
                // Each rank stated its ended sequence before its part completed, so the
                // group's is read once the job completed.
                let status = submission.wait();
                if wait_peer_turn
                    && matches!(status, Status::Success(_))
                    && let Some(hub) = &turnstiles
                {
                    hub.wait_pending_upstream_turn();
                }
                let ended = group.map_or(Ok(0), |group| route.completed(group));
                let response = match (status, ended) {
                    (Status::Success((output, requests)), Ok(ended)) => {
                        MainProcessResponse::result(output, &requests, ended)
                    }
                    (Status::Success(_), Err(error)) => {
                        MainProcessResponse::failed(error.to_string(), &[], 0)
                    }
                    (Status::Failed(error), ended) => {
                        // A failed batch returns the `Finish` of each copy it started.
                        let finished = error
                            .downcast_ref::<Error>()
                            .map_or(&[][..], Error::finished);
                        let ended = ended.unwrap_or(0);
                        MainProcessResponse::failed(error.to_string(), finished, ended)
                    }
                    (Status::Cancelled, _) => {
                        MainProcessResponse::failed("the job was cancelled".into(), &[], 0)
                    }
                };
                if responses.send(FromPeer { id, response }).is_err() {
                    return;
                }
                wake.wake();
            }
        })
        .map_err(|error| Error::transport_source(name, error))
}

/// Outbound responder lanes driven by [`upstream_link`].
struct DispatchLanes<'a> {
    waiting: &'a Sender<Awaited>,
    tables: &'a Sender<Awaited>,
    readying: &'a Sender<Awaited>,
    cold_readying: &'a Sender<Awaited>,
    operations: &'a Sender<Operation>,
    responses: &'a Sender<FromPeer>,
    wake: &'a service::Wake,
    turnstile_watches: &'a Sender<u64>,
}

/// A peer's side of its connection: hands each job the scheduler node sends to this process's
/// ranks and each data plane's operation to the operations thread, in the order they arrived,
/// and sends each response the responder and the operations thread queued. Returns the
/// connection when the scheduler node closed it in order, which the process keeps until the end
/// of its orderly close ([`Upstream::close`]); `None` when it closed here.
fn upstream_link(
    mut channel: Connection,
    route: &Route,
    lanes: DispatchLanes<'_>,
    responded: &Receiver<FromPeer>,
    (liveness, closing): (&Liveness, &AtomicBool),
    (turnstiles, engine_id): (Option<&TurnstileHub>, Option<u64>),
) -> Option<Connection> {
    let DispatchLanes {
        waiting,
        tables,
        readying,
        cold_readying,
        operations,
        responses,
        wake,
        turnstile_watches,
    } = lanes;
    let failure = loop {
        if closing.load(Ordering::Acquire) {
            let _ = channel.send(&FromPeer {
                id: 0,
                response: MainProcessResponse::Closing,
            });
            let _ = channel.flush();
            channel.shutdown();
            return None;
        }

        let mut failed = None;
        while let Ok(response) = responded.try_recv() {
            if let Err(error) = channel.send(&response) {
                failed = Some(format!("responding to the scheduler node: {error}"));
                break;
            }
        }
        if let Some(failed) = failed {
            break failed;
        }

        loop {
            let ToPeer { id, request } = match channel.try_recv::<ToPeer>() {
                Ok(Some(frame)) => frame,
                Ok(None) => break,
                Err(error) => {
                    failed = Some(format!("the scheduler node's engine process: {error}"));
                    break;
                }
            };

            let (group, submitted) = match request {
                MainProcessRequest::Submit {
                    sequence,
                    pass,
                    batch,
                    yield_step,
                } => {
                    if yield_step
                        && let Some(hub) = turnstiles
                        && let Some(engine) = engine_id
                    {
                        hub.schedule_coordinated_yield(
                            GroupKey {
                                engine,
                                group: u32::from(batch.group.0),
                            },
                            sequence,
                        );
                    }
                    (Some(batch.group), route.run(sequence, *batch, pass))
                }
                MainProcessRequest::Map {
                    group,
                    slot,
                    request,
                    completion,
                } => {
                    // Workers apply maps immediately while an overlapping batch computes on the
                    // device (`Runner::start`); returning them on `tables` avoids trapping map
                    // acknowledgements behind an active GPU batch in `waiting`.
                    match mapped(route, group, slot, request.as_deref(), &completion) {
                        Ok(submission) => {
                            if tables.send((id, Some(group), submission, false)).is_err() {
                                failed = Some("the peer's table responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Err(error) => (Some(group), Err(error)),
                    }
                }
                MainProcessRequest::Stamp { group, requests } => {
                    // Workers apply stamps immediately while an overlapping batch computes on the
                    // device (`Runner::start`), matching `WorkerExecutor`'s dedicated stamp waiter
                    // so `Commit`/`Release` stamps and subsequent `Grow`s never stall behind an
                    // active GPU batch in `waiting`.
                    match messages::decode_requests(&requests)
                        .map_err(|error| {
                            Error::transport_source("reading the requests of a stamp", error)
                        })
                        .and_then(|requests| route.stamp(group, requests))
                    {
                        Ok(submission) => {
                            if tables.send((id, Some(group), submission, false)).is_err() {
                                failed = Some("the peer's table responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Err(error) => (Some(group), Err(error)),
                    }
                }
                MainProcessRequest::Switch { generation } => (None, route.switch(generation)),
                MainProcessRequest::SwitchBuckets {
                    generation,
                    buckets,
                } => (None, route.switch_buckets(generation, buckets)),
                MainProcessRequest::Ready {
                    generation,
                    buckets,
                } => {
                    // Its response waits on the capture threads, never in the jobs' order.
                    match route.ready(generation, buckets) {
                        Ok(submission) => {
                            if readying.send((id, None, submission, false)).is_err() {
                                failed = Some("the peer's readiness responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Err(error) => (None, Err(error)),
                    }
                }
                MainProcessRequest::Commit { generation } => (None, route.commit(generation)),
                MainProcessRequest::Rollback { generation } => (None, route.rollback(generation)),
                MainProcessRequest::StageColdInstall { group } => {
                    let responses = responses.clone();
                    let wake = wake.clone();
                    let relay: crate::worker::capture::ColdNotify =
                        Arc::new(move |generation: u64, key: crate::worker::capture::Key| {
                            let response = MainProcessResponse::ColdAdmitted {
                                group,
                                generation,
                                key,
                            };
                            if responses.send(FromPeer { id: 0, response }).is_ok() {
                                wake.wake();
                            }
                        });
                    let response = match route.set_staged_cold_install(group, true, Some(relay)) {
                        Ok(()) => MainProcessResponse::result(
                            crate::batch::BatchOutput::default(),
                            &[],
                            0,
                        ),
                        Err(error) => MainProcessResponse::failed(error.to_string(), &[], 0),
                    };
                    if let Err(error) = channel.send(&FromPeer { id, response }) {
                        failed = Some(format!("responding to the scheduler node: {error}"));
                        break;
                    }
                    continue;
                }
                MainProcessRequest::ColdReady {
                    group,
                    generation,
                    key,
                } => {
                    // Cold-bucket readiness waits on its own dedicated responder thread so a slow
                    // cold capture never head-of-line blocks generation-switch `Ready` or queued
                    // batches.
                    match route.cold_ready(group, generation, key) {
                        Ok(submission) => {
                            if cold_readying.send((id, None, submission, false)).is_err() {
                                failed = Some("the peer's cold-readiness responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Err(error) => (None, Err(error)),
                    }
                }
                MainProcessRequest::InstallCold {
                    group,
                    generation,
                    key,
                    install,
                } => (None, route.install_cold(group, generation, key, install)),
                MainProcessRequest::Data { operation } => {
                    if operations.send((id, operation)).is_err() {
                        failed = Some("the peer's operations thread ended".into());
                        break;
                    }
                    continue;
                }
                // The session was read before this thread owned the connection.
                MainProcessRequest::Session { .. } => (
                    None,
                    Err(Error::Invalid(
                        "the session was relayed once, at this process's start".to_owned(),
                    )),
                ),
                MainProcessRequest::QuiesceTurnstile { wait_peer_turn } => {
                    match route.quiesce_turnstile(false) {
                        Ok(Some(submission)) => {
                            if waiting
                                .send((id, None, submission, wait_peer_turn))
                                .is_err()
                            {
                                failed = Some("the peer responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Ok(None) if wait_peer_turn => {
                            // Never block the socket loop waiting on a peer sanitizer turn even on
                            // a route with zero local groups: hand an already-completed submission
                            // off to `peer-responder` so `wait_pending_upstream_turn()` runs there.
                            let (submission, state) = Submission::pending(SubmissionId(0));
                            state.finish(Status::Success((BatchOutput::default(), Vec::new())));
                            if waiting.send((id, None, submission, true)).is_err() {
                                failed = Some("the peer responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Ok(None) => {
                            let response =
                                MainProcessResponse::result(BatchOutput::default(), &[], 0);
                            if let Err(error) = channel.send(&FromPeer { id, response }) {
                                failed = Some(format!("responding to the scheduler node: {error}"));
                                break;
                            }
                            continue;
                        }
                        Err(error) => (None, Err(error)),
                    }
                }
                MainProcessRequest::WatchTurnstile => {
                    let _ = turnstile_watches.send(id);
                    continue;
                }
                MainProcessRequest::Close => {
                    // The scheduler node's orderly end: this process ends in order with it, and
                    // closes the connection last, which the scheduler node waits for. Nothing
                    // is read from it any more, so the scheduler node's own end is no loss.
                    let _ = channel.flush();
                    liveness.close();
                    return Some(channel);
                }
            };

            match submitted {
                Ok(submission) => {
                    if waiting.send((id, group, submission, false)).is_err() {
                        failed = Some("the peer responder ended".into());
                        break;
                    }
                }
                Err(error) => {
                    let ended = group.map_or(Ok(0), |group| route.completed(group));
                    let response = MainProcessResponse::failed(
                        error.to_string(),
                        error.finished(),
                        ended.unwrap_or(0),
                    );
                    if let Err(error) = channel.send(&FromPeer { id, response }) {
                        failed = Some(format!("responding to the scheduler node: {error}"));
                        break;
                    }
                }
            }
        }
        if let Some(failed) = failed {
            break failed;
        }

        // The responder and the operations thread fire the connection's wake for what they
        // queue, so the link sleeps until a frame arrives, a response is written or one is queued.
        if let Err(error) = channel.wait(Duration::MAX) {
            break format!("the scheduler node's engine process: {error}");
        }
    };

    if !closing.load(Ordering::Acquire) {
        liveness.lose(failure);
    }
    None
}

/// Maps the completion of a `Map` frame, with the request it responds, into this process's
/// ranks of `group` under `slot`.
fn mapped(
    route: &Route,
    group: GroupId,
    slot: u32,
    request: Option<&[u8]>,
    completion: &[u8],
) -> Result<Submission> {
    let read = |error| Error::transport_source("reading the records of a map", error);
    let (responded, completion) = Completion::decode(completion).map_err(read)?;
    let request = match request {
        Some(request) => {
            let (id, request) = Request::decode(request).map_err(read)?;
            if responded != id {
                return Err(Error::transport(format!(
                    "a map carries request {} with the completion of request {}",
                    id.0, responded.0
                )));
            }
            Some(request)
        }
        None => None,
    };

    route.map(group, slot, responded, request, completion)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::super::messages::*;
    use super::super::peers::*;
    use super::*;
    use crate::batch::{BatchId, BatchOutput, Capacity, Columns, ScheduleOutput, Shape};
    use crate::executor::tests::host_batch;
    use crate::worker::Watermark;
    use crate::worker::completion::Waker;
    use service::Listener;
    use storage::protocol::{Location, Segment, UnitRun};
    use storage::runtime::{Medium, Open, Opened, Region, RequestId, VERSIONS};

    use testkit::LONG;

    /// The worker group of the tests' batches.
    const GROUP: GroupId = GroupId(0);

    /// Liveness of a test process, with what its callback receives once a link is lost or
    /// closed.
    fn liveness() -> (Arc<Liveness>, Receiver<()>) {
        let (lost, called) = crossbeam_channel::unbounded();
        let callback: Waker = Arc::new(move || {
            let _ = lost.send(());
        });
        (Liveness::new(callback), called)
    }

    /// A peer listener on a port of the loopback, as the daemon reserves one, with its address.
    fn listener() -> (Listener, String) {
        let listener = Listener::bind(&"127.0.0.1:0".parse().unwrap()).expect("a listener");
        let address = listener.endpoint().to_string();
        (listener, address)
    }

    /// ScheduleOutput `id` of [`GROUP`]: a greedy decode of no row.
    fn batch(id: u64) -> ScheduleOutput {
        ScheduleOutput {
            id: BatchId(id),
            group: GROUP,
            function: std::borrow::Cow::Borrowed("decode"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::decode(1, true),
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    /// The next request the scheduler node sends on `channel`, with the number of its frame.
    fn next_request(channel: &mut Connection) -> (u64, MainProcessRequest) {
        let frame = channel
            .recv::<ToPeer>(LONG)
            .expect("a request")
            .expect("the request arrives");
        (frame.id, frame.request)
    }

    /// Sends `response` as the response to the request of frame `id`.
    fn respond(channel: &mut Connection, id: u64, response: MainProcessResponse) {
        channel
            .deliver(&FromPeer { id, response })
            .expect("the response is sent");
    }

    /// The scheduler node's link to one peer that registers as rank `rank` of engine `engine`
    /// and then runs `peer` over its channel, with the peer's thread.
    fn linked(
        rank: u32,
        engine: u64,
        liveness: Arc<Liveness>,
        peer: impl FnOnce(Connection) + Send + 'static,
    ) -> (Arc<Remote>, JoinHandle<()>) {
        let (listener, address) = listener();
        let peer = std::thread::spawn(move || {
            peer(register(&address, rank, engine, LONG).expect("the peer registers"));
        });

        let (accepted, channel) = accept(&listener, 1, engine, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        assert_eq!(accepted, rank);

        let remote = Remote::spawn(rank, channel, liveness).expect("the link");
        (remote, peer)
    }

    /// The route of a node that holds no rank of [`GROUP`], whose one rank `remote` holds.
    fn routed(remote: &Arc<Remote>) -> (Route, Arc<Watermark>) {
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let route = Route::new(
            vec![Arc::clone(&watermark)],
            Vec::new(),
            vec![(vec![GROUP], Arc::clone(remote))],
        )
        .expect("the route");
        (route, watermark)
    }

    /// A text group's capacity: decode on two slots.
    fn capacity() -> Capacity {
        Capacity {
            functions: std::collections::BTreeMap::from([("decode".to_owned(), 2)]),
            slots: 2,
            kv_cache: None,
            cache_groups: Vec::new(),
            seeds: vec![storage::Key([4; 32])],
            buckets: vec![Shape::decode(2, true)].into(),
            max_model_len: 4096,
            bos_token_id: 1,
            eos_token_ids: vec![2],
            token_history: 0,
            feature_bytes: 0,
            encoder_identity: String::new(),
            call_window: 2,
            ..Capacity::default()
        }
    }

    #[test]
    fn a_peer_registers_with_the_scheduler_node_of_its_epoch() {
        let (listener, address) = listener();

        let dialling = {
            let address = address.clone();
            std::thread::spawn(move || register(&address, 4, 7, LONG).map(|_| ()))
        };
        let accepted = accept(&listener, 1, 7, LONG).expect("the peer registers");
        assert_eq!(
            accepted.iter().map(|(rank, _)| *rank).collect::<Vec<_>>(),
            vec![4]
        );
        dialling
            .join()
            .expect("the dial")
            .expect("the registration is accepted");

        // A registration of another epoch is refused, and the peer learns it from the close.
        let stranger = std::thread::spawn(move || {
            register(&address, 4, 8, Duration::from_secs(2)).map(|_| ())
        });
        assert!(accept(&listener, 1, 7, LONG).is_err());
        assert!(stranger.join().expect("the stranger's dial").is_err());
    }

    /// A connection that stays silent, or sends what no peer sends, holds up no registration.
    #[test]
    fn a_stranger_on_the_peer_listener_holds_up_no_registration() {
        use std::io::Write as _;

        let (listener, address) = listener();
        let _silent = std::net::TcpStream::connect(&address).unwrap();
        let mut stranger = std::net::TcpStream::connect(&address).unwrap();
        stranger.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();

        let dialling = std::thread::spawn(move || register(&address, 2, 7, LONG).map(|_| ()));
        let accepted = accept(&listener, 1, 7, LONG).expect("the peer registers");
        assert_eq!(accepted[0].0, 2);
        dialling
            .join()
            .expect("the dial")
            .expect("the registration is accepted");
    }

    #[test]
    fn peers_that_do_not_arrive_fail_the_start_by_count() {
        let (listener, _) = listener();

        let refused = accept(&listener, 2, 7, Duration::from_millis(50))
            .err()
            .expect("no peer dials");
        assert!(
            refused.to_string().contains("0 of the epoch's 2"),
            "{refused}"
        );
    }

    #[test]
    fn a_relayed_session_is_responded_to_with_what_the_peer_s_ranks_hold() {
        let open = Open {
            oldest: VERSIONS.newest(),
            newest: Some(VERSIONS.newest()),
            epoch: 3,
            trial: false,
            regions: vec![Region {
                name: "kv 0 ab".to_owned(),
                tier: Medium::Device,
                space: "kv 0 ab".to_owned(),
                unit_bytes: 128,
                part_bytes: 64,
                reserved: 1,
                units: 0,
                limit: 65,
                segments: Vec::new(),
                memory: String::new(),
            }],
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: Vec::new(),
        };
        let opened = Opened {
            regions: vec![(4, 0)],
            segments: vec![vec![(
                Segment {
                    epoch: 2,
                    ordinal: 0,
                },
                0,
                32,
            )]],
            limits: vec![65],
            registers: Vec::new(),
            session: 0,
            version: None,
            transports: Vec::new(),
        };
        let created = vec![(
            "kv 0 ab".to_owned(),
            vec![(
                Segment {
                    epoch: 3,
                    ordinal: 1,
                },
                32,
                33,
            )],
        )];
        let places = vec![messages::Place {
            region: "kv 0 ab".to_owned(),
            memory: "a/0,b/0".to_owned(),
            part: 1,
            runs: vec![UnitRun {
                field: "prefix_cache.key.values/0".to_owned(),
                key: storage::Key([9; 32]),
                location: Location::Device { gpu: [7; 16] },
                first: 0,
                count: 65,
                offset: 0,
                bytes: 32,
            }],
            layout: Some(storage::protocol::UnitLayout { paged: Vec::new() }),
        }];
        let capacities = vec![(GROUP, capacity())];

        let (liveness, _called) = liveness();
        let relayed = (open.clone(), opened.clone());
        let held = (created.clone(), places.clone(), capacities.clone());
        let (remote, peer) = linked(1, 5, liveness, move |mut channel| {
            // The session is the first request after the registration, read before any thread
            // owns the connection.
            let (id, open, opened) = session(&mut channel).expect("the relayed session");
            assert_eq!((open, opened), relayed);

            let (created, places, capacities) = held;
            let placed = MainProcessResponse::Placed {
                endpoint: "10.0.0.2:7000".to_owned(),
                created,
                places,
                capacities,
            };
            respond(&mut channel, id, placed);

            assert!(matches!(
                next_request(&mut channel).1,
                MainProcessRequest::Close
            ));
        });

        let responded = remote
            .session(&open, &opened)
            .expect("the session is relayed")
            .recv_timeout(LONG)
            .expect("the peer responds")
            .expect("the peer placed its ranks");
        let MainProcessResponse::Placed {
            endpoint,
            created: created_read,
            places: places_read,
            capacities: capacities_read,
            ..
        } = responded
        else {
            panic!("the peer responded to the session with {responded:?}");
        };
        assert_eq!(endpoint, "10.0.0.2:7000");
        assert_eq!(created_read, created);
        assert_eq!(places_read, places);
        assert_eq!(capacities_read, capacities);

        remote.close();
        peer.join().expect("the peer");
    }

    #[test]
    fn a_batch_that_failed_on_a_peer_gives_up_the_copies_it_started() {
        let finish = Request::Finish {
            copy: RequestId(31),
            ok: false,
            after: vec![(GROUP, 1)],
        };
        let (liveness, _called) = liveness();

        let returned = finish.clone();
        let (remote, peer) = linked(1, 3, liveness, move |mut channel| {
            let (id, MainProcessRequest::Submit { sequence, .. }) = next_request(&mut channel)
            else {
                panic!("the scheduler node sent no batch");
            };
            assert_eq!(sequence, 1);

            // The peer's ranks failed the batch after its copy started, and ended it.
            let failed = MainProcessResponse::failed("a device fault".into(), &[returned], 1);
            respond(&mut channel, id, failed);

            assert!(matches!(
                next_request(&mut channel).1,
                MainProcessRequest::Close
            ));
        });
        let (route, watermark) = routed(&remote);

        let submission = route.submit(batch(1)).expect("the batch is passed");
        let Status::Failed(fault) = submission.wait() else {
            panic!("a batch the peer failed succeeded");
        };
        assert!(fault.to_string().contains("a device fault"), "{fault}");
        // The copy is given up as a local rank's would be, stamped with the batch.
        let error = fault
            .downcast_ref::<Error>()
            .expect("the worker's own error");
        assert_eq!(error.finished(), [finish]);
        // What the peer's ranks ended counts towards the group's `completed`.
        assert_eq!(watermark.completed(), 1);

        remote.close();
        peer.join().expect("the peer");
    }

    /// A video encode round is the work of every process that holds ranks of its group, each
    /// encoding the units its ranks decoded: a node that holds none of the group's ranks hands
    /// it to both peers to run, its rows naming no rank, and a row one peer failed fails. Any
    /// other host batch runs once, on the first peer, and the second passes it.
    #[test]
    fn a_video_encode_runs_in_every_process_and_another_host_batch_in_the_first_alone() {
        let (liveness, _called) = liveness();

        // Each peer runs or passes each batch as the node hands it; the second fails its part of
        // every row it runs.
        let peer = |failing: bool, expected: [(u64, bool); 2]| {
            move |mut channel: Connection| {
                // Multi-peer routes enable cross-node staged cold-graph installation before any
                // batch is submitted.
                let (stage_id, stage_req) = next_request(&mut channel);
                assert!(matches!(
                    stage_req,
                    MainProcessRequest::StageColdInstall { group } if group == GROUP
                ));
                respond(
                    &mut channel,
                    stage_id,
                    MainProcessResponse::result(BatchOutput::default(), &[], 0),
                );
                for (sequence, pass) in expected {
                    let (
                        id,
                        MainProcessRequest::Submit {
                            sequence: given,
                            pass: passed,
                            batch,
                            ..
                        },
                    ) = next_request(&mut channel)
                    else {
                        panic!("the scheduler node sent no batch");
                    };
                    assert_eq!((given, passed), (sequence, pass));
                    assert!(batch.media.iter().all(|row| row.rank.is_none()));

                    let mut call = crate::runner::performed();
                    if failing {
                        call.status = crate::batch::CallStatus::Error;
                        call.error_code = Some(crate::batch::ErrorCode::ComputeError);
                    }
                    let calls = if pass { Vec::new() } else { vec![call] };
                    let output = BatchOutput {
                        calls,
                        ..BatchOutput::default()
                    };
                    let ended = MainProcessResponse::result(output, &[], sequence);
                    respond(&mut channel, id, ended);
                }
                assert!(matches!(
                    next_request(&mut channel).1,
                    MainProcessRequest::Close
                ));
            }
        };
        let (first, first_peer) = linked(
            1,
            3,
            Arc::clone(&liveness),
            peer(false, [(1, false), (2, false)]),
        );
        let (second, second_peer) = linked(2, 3, liveness, peer(true, [(1, false), (2, true)]));
        let watermark = Watermark::new(GROUP, 2, Vec::new());
        let links = vec![
            (vec![GROUP], Arc::clone(&first)),
            (vec![GROUP], Arc::clone(&second)),
        ];
        let route = Route::new(vec![Arc::clone(&watermark)], Vec::new(), links).expect("the route");

        let encode = host_batch(1, GROUP, "video_encode", true);
        let Status::Success((encoded, _)) = route.submit(encode).expect("passed").wait() else {
            panic!("the encode failed");
        };
        assert_eq!(encoded.calls.len(), 1);
        assert_eq!(encoded.calls[0].status, crate::batch::CallStatus::Error);

        let track = host_batch(2, GROUP, "audio_encode", false);
        let Status::Success((muxed, _)) = route.submit(track).expect("passed").wait() else {
            panic!("the audio encode failed");
        };
        assert_eq!(muxed.calls.len(), 1);
        assert_eq!(muxed.calls[0].status, crate::batch::CallStatus::Ok);
        assert_eq!(watermark.completed(), 2);

        first.close();
        second.close();
        first_peer.join().expect("the first peer");
        second_peer.join().expect("the second peer");
    }

    #[test]
    fn route_new_propagates_stage_cold_install_refusal_from_peer() {
        let (liveness, _called) = liveness();
        let rejecting_peer = |mut channel: Connection| {
            let (id, req) = next_request(&mut channel);
            assert!(matches!(
                req,
                MainProcessRequest::StageColdInstall { group } if group == GROUP
            ));
            respond(
                &mut channel,
                id,
                MainProcessResponse::failed("peer refused staged cold install".into(), &[], 0),
            );
            let _ = next_request(&mut channel);
        };
        let (first, first_peer) = linked(1, 5, Arc::clone(&liveness), rejecting_peer);
        let (second, second_peer) = linked(2, 5, liveness, |mut channel| {
            let (id, req) = next_request(&mut channel);
            assert!(matches!(
                req,
                MainProcessRequest::StageColdInstall { group } if group == GROUP
            ));
            respond(
                &mut channel,
                id,
                MainProcessResponse::result(BatchOutput::default(), &[], 0),
            );
            let _ = next_request(&mut channel);
        });
        let watermark = Watermark::new(GROUP, 2, Vec::new());
        let links = vec![
            (vec![GROUP], Arc::clone(&first)),
            (vec![GROUP], Arc::clone(&second)),
        ];
        let err = Route::new(vec![watermark], Vec::new(), links)
            .err()
            .expect("Route::new must fail when a peer refuses StageColdInstall");
        assert!(
            err.to_string().contains("peer refused staged cold install"),
            "unexpected error: {err}"
        );
        first.close();
        second.close();
        first_peer.join().expect("first peer");
        second_peer.join().expect("second peer");
    }

    #[test]
    fn a_switch_reaches_a_peer_between_the_batches_submitted_before_and_after_it() {
        let (liveness, _called) = liveness();

        let (remote, peer) = linked(1, 3, liveness, |mut channel| {
            let mut seen = Vec::new();
            for _ in 0..3 {
                let (id, request) = next_request(&mut channel);
                let response = match request {
                    MainProcessRequest::Submit { sequence, .. } => {
                        seen.push(format!("batch {sequence}"));
                        MainProcessResponse::result(BatchOutput::default(), &[], sequence)
                    }
                    MainProcessRequest::Switch { generation } => {
                        seen.push(format!("switch {generation}"));
                        MainProcessResponse::result(BatchOutput::default(), &[], 0)
                    }
                    other => panic!("the scheduler node sent {other:?}"),
                };
                respond(&mut channel, id, response);
            }
            assert_eq!(seen, ["batch 1", "switch 2", "batch 2"]);

            assert!(matches!(
                next_request(&mut channel).1,
                MainProcessRequest::Close
            ));
        });
        let (route, watermark) = routed(&remote);

        let before = route.submit(batch(1)).expect("the first batch is passed");
        let switch = route.switch(2).expect("the switch is passed");
        let after = route.submit(batch(2)).expect("the second batch is passed");
        for submission in [before, switch, after] {
            assert!(matches!(submission.wait(), Status::Success(_)));
        }
        // The switch takes no number: the batch after it is the group's second.
        assert_eq!(watermark.completed(), 2);

        remote.close();
        peer.join().expect("the peer");
    }

    #[test]
    fn a_peer_runs_the_data_plane_s_operations_in_the_order_they_arrived() {
        let (liveness, _called) = liveness();
        let (peer_liveness, peer_called) = self::liveness();
        let operated_log: Arc<Mutex<Vec<DataOperation>>> = Arc::default();

        let log = Arc::clone(&operated_log);
        let (remote, peer) = linked(1, 3, liveness, move |channel| {
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            let operate: Operate = Box::new(move |operation| {
                lock(&log).push(operation.clone());
                match operation {
                    DataOperation::AwaitModules { generation } => {
                        Ok(OperatedReply::Bool(generation % 2 == 1))
                    }
                    _ => Err("this peer refuses the operation".to_owned()),
                }
            });
            let upstream = Upstream::serve(
                channel,
                Arc::new(route),
                Arc::clone(&peer_liveness),
                operate,
            )
            .expect("the peer serves");

            // The scheduler node's orderly close ends the epoch here too: it is no loss.
            peer_called.recv_timeout(LONG).expect("the close is told");
            assert!(peer_liveness.closed());
            assert_eq!(peer_liveness.lost(), None);
            upstream.close();
        });

        let sent = [
            DataOperation::AwaitModules { generation: 3 },
            DataOperation::Sleep,
            DataOperation::AwaitModules { generation: 1 },
            DataOperation::AwaitModules { generation: 2 },
        ];
        let responses: Vec<PendingResponse> = sent
            .iter()
            .map(|operation| {
                remote
                    .operate(operation.clone())
                    .expect("the operation is sent")
            })
            .collect();

        // Each reply comes back under its own request, a refusal as the operation's error.
        let replies: Vec<std::result::Result<OperatedReply, String>> = responses
            .iter()
            .map(|response| operated(1, response).map_err(|error| error.to_string()))
            .collect();
        assert_eq!(replies[0], Ok(OperatedReply::Bool(true)));
        assert!(
            replies[1]
                .as_ref()
                .is_err_and(|error| error.contains("refuses")),
            "{:?}",
            replies[1]
        );
        assert_eq!(replies[2], Ok(OperatedReply::Bool(true)));
        assert_eq!(replies[3], Ok(OperatedReply::Bool(false)));
        assert_eq!(*lock(&operated_log), sent);

        remote.close();
        peer.join().expect("the peer");
    }

    #[test]
    fn a_closed_peer_fails_its_submissions_and_is_lost() {
        let (liveness, called) = liveness();

        let (remote, peer) = linked(1, 3, Arc::clone(&liveness), |mut channel| {
            // Read the one submission, then go away without responding.
            next_request(&mut channel);
            channel.shutdown();
        });

        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let submit = || MainProcessRequest::submit(1, false, batch(1));
        let submission = remote
            .send(submit(), Some((&watermark, 0)))
            .expect("the batch is sent");
        assert!(matches!(submission.wait(), Status::Failed(_)));
        peer.join().expect("the peer");

        // The close is the peer's death signal: the link calls the control thread's callback,
        // once, with the reason recorded.
        assert!(
            called.recv_timeout(LONG).is_ok(),
            "the lost link did not call the control thread's callback"
        );
        assert!(liveness.lost().is_some());
        assert!(!liveness.closed());
        assert!(remote.send(submit(), Some((&watermark, 0))).is_err());

        // Nothing the peer ran is counted as ended.
        assert_eq!(watermark.completed(), 0);
    }

    /// The scheduler node's orderly end returns only once the peer closed its connection: the
    /// scheduler node's exit, which ends the epoch's processes on every host, comes after every
    /// peer's close.
    #[test]
    fn the_scheduler_node_ends_after_the_peer_closed_its_connection() {
        let (liveness, _called) = liveness();
        let closed = Arc::new(AtomicBool::new(false));
        let (got_close_tx, got_close_rx) = crossbeam_channel::bounded::<()>(1);
        let (release_peer_tx, release_peer_rx) = crossbeam_channel::bounded::<()>(1);

        let peer_closed = Arc::clone(&closed);
        let (remote, peer) = linked(1, 3, liveness, move |mut channel| {
            let (_, request) = next_request(&mut channel);
            assert!(matches!(request, MainProcessRequest::Close));

            // Signal that `Close` arrived and wait for the test harness to verify `end_epoch`
            // blocks until this peer shuts down its connection.
            let _ = got_close_tx.send(());
            let _ = release_peer_rx.recv_timeout(LONG);
            peer_closed.store(true, Ordering::Release);
            channel.shutdown();
        });

        let (done_tx, done_rx) = crossbeam_channel::bounded::<()>(1);
        let closing = std::thread::spawn(move || {
            remote.end_epoch(LONG);
            remote.close();
            let _ = done_tx.send(());
        });

        got_close_rx
            .recv_timeout(LONG)
            .expect("peer received Close");
        assert!(
            done_rx.try_recv().is_err(),
            "end_epoch must not return before the peer closes its connection"
        );
        let _ = release_peer_tx.send(());
        done_rx
            .recv_timeout(LONG)
            .expect("end_epoch returns once peer closes");
        closing.join().expect("closing thread");
        assert!(
            closed.load(Ordering::Acquire),
            "the scheduler node's close returned before the peer closed its connection"
        );
        peer.join().expect("the peer");
    }

    /// A peer that does not close its connection holds the scheduler node's end up only for the
    /// bound its close was given.
    #[test]
    fn the_scheduler_node_waits_for_a_peer_that_does_not_close_within_its_bound() {
        let (liveness, _called) = liveness();
        let (release, released) = crossbeam_channel::bounded::<()>(1);
        let bound = Duration::from_millis(50);

        let (remote, peer) = linked(1, 3, Arc::clone(&liveness), move |mut channel| {
            let (_, request) = next_request(&mut channel);
            assert!(matches!(request, MainProcessRequest::Close));
            let _ = released.recv_timeout(LONG);
        });

        let started = Instant::now();
        remote.end_epoch(bound);
        remote.close();
        let waited = started.elapsed();
        assert!(waited >= bound, "the close waited {waited:?}");
        assert!(waited < LONG, "the close waited {waited:?}");
        // The bound passing is the scheduler node's own end, no loss of the peer.
        assert_eq!(liveness.lost(), None);

        let _ = release.send(());
        peer.join().expect("the peer");
    }

    /// A peer keeps the connection the scheduler node closed in order once its link's threads
    /// ended, and closes it when it drops its side, the last step of its close.
    #[test]
    fn a_peer_closes_the_connection_the_scheduler_node_closed_at_the_end_of_its_close() {
        let (listener, address) = listener();
        let (peer_liveness, peer_called) = self::liveness();

        let peer = std::thread::spawn(move || {
            let channel = register(&address, 1, 3, LONG).expect("the peer registers");
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            Upstream::serve_jobs(channel, Arc::new(route), Arc::clone(&peer_liveness))
                .expect("the peer serves")
        });
        let (_, mut channel) = accept(&listener, 1, 3, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        let upstream = peer.join().expect("the peer");

        channel
            .deliver(&ToPeer {
                id: 1,
                request: MainProcessRequest::close(),
            })
            .expect("the close is sent");
        peer_called.recv_timeout(LONG).expect("the close is told");
        upstream.close();

        // The link's threads ended, and the connection stays open until `upstream` drops.
        let read = channel.recv::<FromPeer>(Duration::from_millis(50));
        assert!(
            matches!(read, Ok(None)),
            "the peer closed its connection before its close ended: {:?}",
            read.map(|frame| frame.map(|frame| frame.id))
        );

        drop(upstream);
        assert!(
            channel.recv::<FromPeer>(LONG).is_err(),
            "the peer's connection stayed open after its close"
        );
    }

    /// Unsolicited peer reclaim notifications travel from `Upstream::reclaim_notifier` to
    /// `Remote::on_reclaim` — buffering signals that arrive before attachment and delivering
    /// subsequent signals live without interfering with solicited `DataOperation` RPCs.
    #[test]
    fn peer_reclaim_signals_buffer_before_attach_and_deliver_live_beside_operations() {
        let (listener, address) = listener();
        let (head_liveness, _) = self::liveness();
        let (peer_liveness, _) = self::liveness();

        let peer = std::thread::spawn(move || {
            let channel = register(&address, 4, 7, LONG).expect("the peer registers");
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            let operate: Operate = Box::new(|op| match op {
                DataOperation::ReportReclaimed { .. } => Ok(OperatedReply::Unit),
                other => Err(format!("unexpected op {other:?}")),
            });
            Upstream::serve(channel, Arc::new(route), peer_liveness, operate)
                .expect("the peer serves")
        });

        let (accepted, channel) = accept(&listener, 1, 7, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        assert_eq!(accepted, 4);
        let remote = Remote::spawn(accepted, channel, head_liveness).expect("the remote");
        let upstream = peer.join().expect("the peer");

        let gpu = [0xA4_u8; 16];
        let notify = upstream.reclaim_notifier();

        // Emit one signal BEFORE `on_reclaim` is attached; it must be buffered, not dropped.
        notify(PeerReclaim::Reclaim {
            gpu,
            bytes: 4 << 30,
        });
        // Run a solicited operation over the same link so we know the peer frame has been processed.
        let reply = remote
            .operate(DataOperation::ReportReclaimed {
                gpu,
                exhausted: false,
            })
            .expect("operate");
        assert!(matches!(
            super::super::peers::operated(accepted, &reply).expect("operated"),
            OperatedReply::Unit
        ));

        let (tx, rx) = crossbeam_channel::unbounded();
        remote.on_reclaim(move |sig| {
            let _ = tx.send(sig);
        });
        assert_eq!(
            rx.recv_timeout(LONG).expect("buffered reclaim"),
            PeerReclaim::Reclaim {
                gpu,
                bytes: 4 << 30,
            }
        );

        // Subsequent signals deliver live once attached.
        notify(PeerReclaim::LiftReclaim { gpu });
        assert_eq!(
            rx.recv_timeout(LONG).expect("live lift"),
            PeerReclaim::LiftReclaim { gpu }
        );

        remote.close();
        upstream.close();
    }

    #[test]
    fn upstream_orderly_close_notifies_remote_before_socket_shutdown() {
        let (listener, address) = listener();
        let (peer_liveness, _) = self::liveness();
        let (head_liveness, head_woke) = self::liveness();

        let peer = std::thread::spawn(move || {
            let channel = register(&address, 4, 8, LONG).expect("the peer registers");
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            Upstream::serve_jobs(channel, Arc::new(route), peer_liveness).expect("the peer serves")
        });

        let (accepted, channel) = accept(&listener, 1, 8, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        let remote = Remote::spawn(accepted, channel, Arc::clone(&head_liveness)).expect("remote");
        let upstream = peer.join().expect("the peer");

        // Peer closes in order BEFORE scheduler node calls `Remote::close()` (cross-host
        // `StopEpoch` skew): `Upstream::close()` sends `MainProcessResponse::Closing` first, so
        // the scheduler node classifies the disconnect as orderly peer close rather than a crash.
        upstream.close();

        head_woke
            .recv_timeout(LONG)
            .expect("remote wakes on peer Closing");
        assert!(head_liveness.lost().is_some());
        assert!(head_liveness.peer_closed_in_order());

        remote.close();
    }

    /// Regression test for Defect 2a (`TP8` host-independent `yield_step: bool` coordination):
    /// With 1 local worker on Leader (engine 77) and 1 peer worker on Peer (engine 78), when
    /// Node 0's `TurnstileHub` has a pending `Sanitizer` request (`gen = 0`), `Route` stamps
    /// `yield_step = true` onto the next `Submit` so BOTH Leader and Peer (`Upstream`) schedule
    /// `seq = 1` under their own local `engine_id`; a pipelined second batch (`queue_depth >= 2`)
    /// for the same `gen = 0` does NOT double-schedule; once `gen = 0` finishes and `gen = 1` is
    /// posted, both hosts schedule `seq = 3`.
    #[test]
    fn route_stamps_host_independent_yield_step_across_leader_and_upstream_peer() {
        use std::collections::BTreeSet;

        use crate::executor::tests::{GROUP as TEST_GROUP, decode as test_decode};
        use crate::process::control::host::EpochContext;
        use crate::process::sanitizer::turnstile::{TurnstileClient, TurnstileHub};

        let (listener, address) = listener();
        let (peer_liveness, _) = self::liveness();
        let (head_liveness, _) = self::liveness();

        let hub_leader = Arc::new(TurnstileHub::default());
        let hub_peer = Arc::new(TurnstileHub::default());

        let hub_peer_bg = Arc::clone(&hub_peer);
        let peer = std::thread::spawn(move || {
            let mut ctx = EpochContext::default();
            ctx.turnstiles = Some(hub_peer_bg);
            ctx.epoch_key = Some(("tp8-dep".to_owned(), 1, 78));
            ctx.all_local_groups = false;
            let _guard = ctx.enter();

            let channel = register(&address, 4, 19, LONG).expect("the peer registers");
            let (peer_route, peer_workers) = super::super::tests::node(1);
            let upstream =
                Upstream::serve_jobs(channel, peer_route, peer_liveness).expect("the peer serves");
            (upstream, peer_workers)
        });

        let (accepted, channel) = accept(&listener, 1, 19, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        let remote = Remote::spawn(accepted, channel, head_liveness).expect("remote");
        let (upstream, _peer_workers) = peer.join().expect("the peer");

        let mut head_ctx = EpochContext::default();
        head_ctx.turnstiles = Some(Arc::clone(&hub_leader));
        head_ctx.epoch_key = Some(("tp8-dep".to_owned(), 1, 77));
        head_ctx.all_local_groups = false;
        let _head_guard = head_ctx.enter();

        // Build a 2-rank group spanning 1 local worker on Leader + 1 remote peer.
        let (_, local_workers) = super::super::tests::node(1);
        let watermark = Watermark::new(TEST_GROUP, 2, Vec::new());
        let route = Route::new(
            vec![watermark],
            local_workers,
            vec![(vec![TEST_GROUP], Arc::clone(&remote))],
        )
        .expect("multi-host TP route");

        let key_leader = GroupKey {
            engine: 77,
            group: u32::from(TEST_GROUP.0),
        };
        let key_peer = GroupKey {
            engine: 78,
            group: u32::from(TEST_GROUP.0),
        };

        // Register a sanitizer leader session on Leader and member session on Peer.
        let reg_leader = hub_leader
            .register_session(BTreeSet::from([[0x10_u8; 16]]), Duration::from_secs(5))
            .expect("register leader");
        let reg_peer = hub_peer
            .register_member_session(BTreeSet::from([[0x11_u8; 16]]), Duration::from_secs(5))
            .expect("register peer member");
        let cli_leader =
            TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
        let cli_peer = TurnstileClient::from_dup_fds(reg_peer.raw_fd(), None).unwrap();
        let _pending_peer0 = cli_peer.post_request().expect("post peer gen 0");
        let pending0 = cli_leader.post_request().expect("post leader gen 0");

        // Batch 1: BOTH Leader and Peer `TurnstileHub` must receive `seq = 1`.
        let sub1 = route.submit(test_decode(1, 1)).expect("submit 1");
        let status1 = sub1.wait();
        assert!(
            matches!(status1, Status::Success(_)),
            "batch 1: {status1:?}"
        );
        assert!(hub_leader.has_coordinated_yield(key_leader, 1));
        assert!(hub_peer.has_coordinated_yield(key_peer, 1));

        // Batch 2 while `gen = 0` is STILL pending (models `queue_depth = 2`): must NOT
        // double-schedule a second yield for the same `(session, gen = 0)`.
        let sub2 = route.submit(test_decode(2, 1)).expect("submit 2");
        let status2 = sub2.wait();
        assert!(
            matches!(status2, Status::Success(_)),
            "batch 2: {status2:?}"
        );
        assert!(!hub_leader.has_coordinated_yield(key_leader, 2));
        assert!(!hub_peer.has_coordinated_yield(key_peer, 2));

        // Complete `gen = 0` (`gen` advances `0 -> 1`) and post `gen = 1`.
        let guard0 = pending0.acquire(Duration::from_secs(5)).expect("acquire 0");
        drop(guard0);
        let _pending1 = cli_leader.post_request().expect("post gen 1");

        // Batch 3: BOTH hosts must schedule `seq = 3`.
        let sub3 = route.submit(test_decode(3, 1)).expect("submit 3");
        let status3 = sub3.wait();
        assert!(
            matches!(status3, Status::Success(_)),
            "batch 3: {status3:?}"
        );
        assert!(hub_leader.has_coordinated_yield(key_leader, 3));
        assert!(hub_peer.has_coordinated_yield(key_peer, 3));

        remote.close();
        upstream.close();
    }

    /// Regression test for Defect 2a (peer-only solo `Sanitizer` + `WatchTurnstile` clean close +
    /// `SanitizerMember` non-wakeup):
    /// 1. A `SanitizerMember` session (`register_member_session`) on Peer does NOT prematurely
    ///    wake `WatchTurnstile` (preventing a 3-way deadlock before Leader posts Phase 2).
    /// 2. A peer-only solo `Sanitizer` session (`register_session`) on Peer wakes `WatchTurnstile`
    ///    event-driven via `eventfd`, notifies Leader's `Route`, and `Route` stamps `yield_step =
    ///    true` on the next `Submit` so Peer schedules its local yield while Leader does NOT.
    /// 3. `upstream.close()` cancels the re-armed `WatchTurnstile` immediately without hanging.
    #[test]
    fn upstream_watch_turnstile_notifies_route_on_peer_only_sanitizer_and_exits_cleanly_on_close() {
        use std::collections::BTreeSet;

        use crate::executor::tests::{GROUP as TEST_GROUP, decode as test_decode};
        use crate::process::control::host::EpochContext;
        use crate::process::sanitizer::turnstile::{TurnstileClient, TurnstileHub};

        let (listener, address) = listener();
        let (peer_liveness, _) = self::liveness();
        let (head_liveness, _) = self::liveness();

        let hub_leader = Arc::new(TurnstileHub::default());
        let hub_peer = Arc::new(TurnstileHub::default());

        let hub_peer_bg = Arc::clone(&hub_peer);
        let peer = std::thread::spawn(move || {
            let mut ctx = EpochContext::default();
            ctx.turnstiles = Some(hub_peer_bg);
            ctx.epoch_key = Some(("tp8-solo-peer".to_owned(), 1, 89));
            ctx.all_local_groups = false;
            let _guard = ctx.enter();

            let channel = register(&address, 4, 21, LONG).expect("the peer registers");
            let (peer_route, peer_workers) = super::super::tests::node(1);
            let upstream =
                Upstream::serve_jobs(channel, peer_route, peer_liveness).expect("the peer serves");
            (upstream, peer_workers)
        });

        let (accepted, channel) = accept(&listener, 1, 21, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        let remote = Remote::spawn(accepted, channel, head_liveness).expect("remote");
        let (upstream, _peer_workers) = peer.join().expect("the peer");

        let mut head_ctx = EpochContext::default();
        head_ctx.turnstiles = Some(Arc::clone(&hub_leader));
        head_ctx.epoch_key = Some(("tp8-solo-peer".to_owned(), 1, 88));
        head_ctx.all_local_groups = false;
        let _head_guard = head_ctx.enter();

        let watermark = Watermark::new(TEST_GROUP, 1, Vec::new());
        let route = Route::new(
            vec![watermark],
            Vec::new(),
            vec![(vec![TEST_GROUP], Arc::clone(&remote))],
        )
        .expect("peer route");
        let key_leader = GroupKey {
            engine: 88,
            group: u32::from(TEST_GROUP.0),
        };
        let key_peer = GroupKey {
            engine: 89,
            group: u32::from(TEST_GROUP.0),
        };

        // First verify a multi-host `SanitizerMember` session does NOT wake `WatchTurnstile`.
        {
            let reg_member = hub_peer
                .register_member_session(BTreeSet::from([[0x19_u8; 16]]), Duration::from_secs(5))
                .expect("register member");
            let cli_member = TurnstileClient::from_dup_fds(reg_member.raw_fd(), None).unwrap();
            let _pending_member = cli_member.post_request().expect("post member gen 0");
            for seq in 1_u64..=3 {
                let sub = route
                    .submit(test_decode(seq, 1))
                    .expect("submit member check");
                assert!(matches!(sub.wait(), Status::Success(_)));
                assert!(
                    !hub_peer.has_coordinated_yield(key_peer, seq),
                    "SanitizerMember Phase 1 must not trigger WatchTurnstile"
                );
            }
        }

        // Now register a solo `Sanitizer` ONLY on Peer and post `PHASE_REQUESTED (gen = 0)`.
        let reg_peer = hub_peer
            .register_session(BTreeSet::from([[0x20_u8; 16]]), Duration::from_secs(5))
            .expect("register peer");
        let cli_peer =
            TurnstileClient::from_dup_fds(reg_peer.raw_fd(), reg_peer.event_fd()).unwrap();
        let _pending_peer = cli_peer.post_request().expect("post peer gen 0");

        // Submit batches until the event-driven `WatchTurnstile` reply has landed at Leader's
        // `Remote` (bounded loopback RTTs, zero sleep).
        let mut scheduled_seq = None;
        for seq in 4_u64..=20 {
            let sub = route.submit(test_decode(seq, 1)).expect("submit follow-up");
            let status = sub.wait();
            assert!(
                matches!(status, Status::Success(_)),
                "seq {seq}: {status:?}"
            );
            if hub_peer.has_coordinated_yield(key_peer, seq) {
                scheduled_seq = Some(seq);
                break;
            }
        }
        let seq =
            scheduled_seq.expect("Peer WatchTurnstile must notify Leader Route to schedule yield");
        assert!(
            !hub_leader.has_coordinated_yield(key_leader, seq),
            "Leader without local workers must not schedule a local yield"
        );

        // `upstream.close()` must cancel the re-armed `WatchTurnstile` immediately without hanging.
        let began = std::time::Instant::now();
        upstream.close();
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "upstream.close() must wake parked WatchTurnstile immediately"
        );
        remote.close();
    }

    /// Regression test for Defect 3 (`TEP8` cluster-wide drain fence via `QuiesceTurnstile` +
    /// remote-only head + peer-only solo sanitizer) AND Defect 2b (`DP2×TP4` simultaneous
    /// Leader + Peer standalone sanitizers without mutual starvation):
    /// 1. In `TEP8` (`expert_union = true`, remote-only head with zero local workers), when
    ///    Leader holds `PHASE_GRANTED`, a concurrent union `Route::submit` drains all in-flight
    ///    peer work via `QuiesceTurnstile` and parks on `wait_turn_complete` without dispatching
    ///    the next batch until Leader releases `TurnGuard`. Subsequently, a peer-only solo
    ///    sanitizer triggers `QuiesceTurnstile` drain and stamps `yield_step = true` on the
    ///    post-drain batch.
    /// 2. In `DP2×TP4` (local-only group on Leader + remote-only group on Peer) with BOTH hosts
    ///    running independent solo sanitizers simultaneously, `decide_group_yield` polls
    ///    `WatchTurnstile` without short-circuiting behind Leader's hub so Peer never starves.
    #[test]
    fn tep8_union_drain_fence_and_dp2_dual_host_non_starvation() {
        use std::collections::BTreeSet;

        use crate::executor::tests::{GROUP as PEER_GROUP, decode as test_decode};
        use crate::process::control::host::EpochContext;
        use crate::process::sanitizer::turnstile::{TurnstileClient, TurnstileHub};

        // Part 1: `TEP8` (`expert_union = true`) remote-only head with drain fence + peer-only.
        {
            let (listener, address) = listener();
            let (peer_liveness, _) = self::liveness();
            let (head_liveness, _) = self::liveness();
            let hub_leader = Arc::new(TurnstileHub::default());
            let hub_peer = Arc::new(TurnstileHub::default());

            let hub_peer_bg = Arc::clone(&hub_peer);
            let peer = std::thread::spawn(move || {
                let mut ctx = EpochContext::default();
                ctx.turnstiles = Some(hub_peer_bg);
                ctx.epoch_key = Some(("tep8-dep".to_owned(), 1, 92));
                ctx.all_local_groups = false;
                ctx.expert_union = true;
                let _guard = ctx.enter();

                let channel = register(&address, 4, 25, LONG).expect("peer registers");
                let (peer_route, peer_workers) = super::super::tests::node(1);
                let upstream =
                    Upstream::serve_jobs(channel, peer_route, peer_liveness).expect("peer serves");
                (upstream, peer_workers)
            });

            let (accepted, channel) = accept(&listener, 1, 25, LONG)
                .expect("accept")
                .pop()
                .expect("one peer");
            let remote = Remote::spawn(accepted, channel, head_liveness).expect("remote");
            let (upstream, _peer_workers) = peer.join().expect("peer");

            let mut head_ctx = EpochContext::default();
            head_ctx.turnstiles = Some(Arc::clone(&hub_leader));
            head_ctx.epoch_key = Some(("tep8-dep".to_owned(), 1, 91));
            head_ctx.all_local_groups = false;
            head_ctx.expert_union = true;
            let _head_guard = head_ctx.enter();

            let watermark = Watermark::new(PEER_GROUP, 1, Vec::new());
            let route = Arc::new(
                Route::new(
                    vec![Arc::clone(&watermark)],
                    Vec::new(),
                    vec![(vec![PEER_GROUP], Arc::clone(&remote))],
                )
                .expect("tep8 route"),
            );

            // Batch 1 runs normally before any sanitizer turn.
            let sub1 = route.submit(test_decode(1, 1)).expect("submit batch 1");
            assert!(matches!(sub1.wait(), Status::Success(_)));
            assert_eq!(watermark.completed(), 1);

            // Leader sanitizer holds `PHASE_GRANTED (gen = 0)`.
            let reg_leader = hub_leader
                .register_session(BTreeSet::from([[0x30_u8; 16]]), Duration::from_secs(5))
                .expect("register leader");
            let cli_leader =
                TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
            let guard0 = cli_leader
                .acquire(Duration::from_secs(5))
                .expect("acquire gen 0");

            // Submitting Batch 2 on a worker thread must drain via `QuiesceTurnstile` and block
            // behind `union_fence` until `guard0` drops (never dispatching Batch 2 early).
            let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
            let route_bg = Arc::clone(&route);
            let submitter = std::thread::spawn(move || {
                let _ = entered_tx.send(());
                let sub2 = route_bg.submit(test_decode(2, 1)).expect("submit batch 2");
                sub2.wait()
            });
            entered_rx.recv_timeout(LONG).expect("submitter started");
            // While `guard0` is held, Batch 2 cannot advance `watermark` past 1; release `guard0`
            // so `wait_turn_complete` wakes event-driven and dispatches Batch 2.
            drop(guard0);
            let status2 = submitter.join().expect("submitter join");
            assert!(
                matches!(status2, Status::Success(_)),
                "batch 2 after TEP8 turn release: {status2:?}"
            );
            assert_eq!(watermark.completed(), 2);
            drop(reg_leader);

            // Verify `wait_pending_upstream_turn()` strictly ignores `SanitizerMember`
            // (`notify_upstream = false`) and returns immediately.
            {
                let reg_member = hub_peer
                    .register_member_session(
                        BTreeSet::from([[0x33_u8; 16]]),
                        Duration::from_secs(5),
                    )
                    .expect("register peer member");
                let cli_member = TurnstileClient::from_dup_fds(reg_member.raw_fd(), None).unwrap();
                let _guard_member = cli_member
                    .acquire(Duration::from_secs(5))
                    .expect("member acquire");
                hub_peer.wait_pending_upstream_turn();
            }

            // Now test peer-only standalone `Sanitizer` on `TEP8`: `WatchTurnstile` triggers
            // `QuiesceTurnstile { wait_peer_turn: true }` so Peer's `peer-responder` awaits
            // `hub_peer.wait_pending_upstream_turn()` under `union_fence.write()`, and `TEP8`
            // NEVER stamps per-group `yield_step = true` on `Submit`.
            let reg_peer = hub_peer
                .register_session(BTreeSet::from([[0x31_u8; 16]]), Duration::from_secs(5))
                .expect("register peer solo");
            let cli_peer =
                TurnstileClient::from_dup_fds(reg_peer.raw_fd(), reg_peer.event_fd()).unwrap();
            let guard_peer0 = cli_peer
                .acquire(Duration::from_secs(5))
                .expect("peer solo acquire gen 0");
            let key_peer = GroupKey {
                engine: 92,
                group: u32::from(PEER_GROUP.0),
            };
            let route_peer_bg = Arc::clone(&route);
            let peer_submitter = std::thread::spawn(move || {
                for seq in 3_u64..=8 {
                    let sub = route_peer_bg
                        .submit(test_decode(seq, 1))
                        .expect("submit tep8 peer solo");
                    assert!(matches!(sub.wait(), Status::Success(_)));
                }
            });
            drop(guard_peer0);
            peer_submitter.join().expect("peer submitter join");
            for seq in 3_u64..=8 {
                assert!(
                    !hub_peer.has_coordinated_yield(key_peer, seq),
                    "TEP8 must never stamp per-group yield_step on seq {seq}"
                );
            }

            remote.close();
            upstream.close();
        }

        // Part 1b: Deterministic wire-level `TEP8` queued-peer-batch drain proof AND local-only
        // group triggering `QuiesceTurnstile { wait_peer_turn: true }` (Round-3 Defect 3A & 3B):
        // 1. Batch 1 is held IN-FLIGHT on Peer when Leader's `Sanitizer` posts `PHASE_REQUESTED`
        //    and Batch 2 is submitted -> `Route` MUST issue `QuiesceTurnstile { wait_peer_turn: false }`
        //    BEFORE `Submit(2, yield_step: false)`!
        // 2. When Peer's `WatchTurnstile` completes (peer-only solo sanitizer) and Leader's
        //    LOCAL-ONLY group (`remotes = []`) enters `enter_union_step` first, `Route` MUST
        //    send `QuiesceTurnstile { wait_peer_turn: true }` to Peer under `union_fence.write()`
        //    (preventing silent drop of `peer_yield` AND blocking concurrent peer-group submits
        //    until Peer's standalone sanitizer finishes!).
        {
            let (head_liveness, _) = self::liveness();
            let hub_leader = Arc::new(TurnstileHub::default());
            let (batch1_arrived_tx, batch1_arrived_rx) = crossbeam_channel::bounded::<()>(1);
            let (quiesce_arrived_tx, quiesce_arrived_rx) = crossbeam_channel::bounded::<()>(1);
            let (finish_batch1_tx, finish_batch1_rx) = crossbeam_channel::bounded::<()>(1);
            let (peer_wait_quiesce_tx, peer_wait_quiesce_rx) = crossbeam_channel::bounded::<()>(1);
            let (release_peer_turn_tx, release_peer_turn_rx) = crossbeam_channel::bounded::<()>(1);

            let (remote, peer_thread) = linked(4, 27, head_liveness, move |mut channel| {
                // Step 1: Receive `Submit(seq = 1)` (capture lazy `WatchTurnstile` id) and hold
                // Batch 1 IN-FLIGHT without replying.
                let mut watch_id = None;
                let id1 = loop {
                    let (id, req) = next_request(&mut channel);
                    match req {
                        MainProcessRequest::WatchTurnstile => {
                            watch_id = Some(id);
                            continue;
                        }
                        MainProcessRequest::Submit {
                            sequence: 1,
                            yield_step: false,
                            ..
                        } => break id,
                        other => panic!("expected Submit(1), got {other:?}"),
                    }
                };
                let _ = batch1_arrived_tx.send(());

                // Step 2: While Batch 1 is STILL in flight, the next frame MUST be
                // `QuiesceTurnstile { wait_peer_turn: false }`, NOT `Submit(2)`!
                let id_quiesce = loop {
                    let (id, req) = next_request(&mut channel);
                    match req {
                        MainProcessRequest::WatchTurnstile => {
                            watch_id = Some(id);
                            continue;
                        }
                        MainProcessRequest::QuiesceTurnstile {
                            wait_peer_turn: false,
                        } => break id,
                        other => {
                            panic!("expected QuiesceTurnstile(false) behind batch 1, got {other:?}")
                        }
                    }
                };
                let _ = quiesce_arrived_tx.send(());

                // Step 3: Release Batch 1 and `QuiesceTurnstile` in FIFO order.
                finish_batch1_rx
                    .recv_timeout(LONG)
                    .expect("release queued batch 1");
                respond(
                    &mut channel,
                    id1,
                    MainProcessResponse::result(BatchOutput::default(), &[], 1),
                );
                respond(
                    &mut channel,
                    id_quiesce,
                    MainProcessResponse::result(BatchOutput::default(), &[], 0),
                );

                // Step 4: ONLY after `Sanitizer` completes its turn does `Submit(seq = 2)` arrive
                // (strictly with `yield_step: false`).
                let id2 = loop {
                    let (id, req) = next_request(&mut channel);
                    match req {
                        MainProcessRequest::WatchTurnstile => {
                            watch_id = Some(id);
                            continue;
                        }
                        MainProcessRequest::Submit {
                            sequence: 2,
                            yield_step: false,
                            ..
                        } => break id,
                        other => panic!("expected Submit(2, false) after turn, got {other:?}"),
                    }
                };
                respond(
                    &mut channel,
                    id2,
                    MainProcessResponse::result(BatchOutput::default(), &[], 2),
                );

                // Step 5 (Scenario 3B): Reply to `WatchTurnstile` (peer-only solo sanitizer);
                // Leader's LOCAL-ONLY group entering `enter_union_step` MUST still emit
                // `QuiesceTurnstile { wait_peer_turn: true }` on Peer!
                let wid = watch_id.expect("Route must have armed WatchTurnstile");
                respond(
                    &mut channel,
                    wid,
                    MainProcessResponse::result(BatchOutput::default(), &[], 0),
                );
                let id_peer_quiesce = loop {
                    let (id, req) = next_request(&mut channel);
                    match req {
                        MainProcessRequest::WatchTurnstile => continue,
                        MainProcessRequest::QuiesceTurnstile {
                            wait_peer_turn: true,
                        } => break id,
                        other => panic!(
                            "expected QuiesceTurnstile(wait_peer_turn=true) from local-only group \
                             entry, got {other:?}"
                        ),
                    }
                };
                let _ = peer_wait_quiesce_tx.send(());
                release_peer_turn_rx
                    .recv_timeout(LONG)
                    .expect("release peer turn");
                respond(
                    &mut channel,
                    id_peer_quiesce,
                    MainProcessResponse::result(BatchOutput::default(), &[], 0),
                );

                // Step 6 (Scenario 3A): Follow-up peer-group `Submit(3)` MUST arrive ONLY after
                // `QuiesceTurnstile(true)` completed, with `yield_step: false`.
                let id3 = loop {
                    let (id, req) = next_request(&mut channel);
                    match req {
                        MainProcessRequest::WatchTurnstile => continue,
                        MainProcessRequest::Submit {
                            sequence: 3,
                            yield_step: false,
                            ..
                        } => break id,
                        other => panic!("expected Submit(3, false) after peer turn, got {other:?}"),
                    }
                };
                respond(
                    &mut channel,
                    id3,
                    MainProcessResponse::result(BatchOutput::default(), &[], 3),
                );

                loop {
                    let (_, req) = next_request(&mut channel);
                    if matches!(req, MainProcessRequest::Close) {
                        break;
                    }
                }
            });

            let mut head_ctx = EpochContext::default();
            head_ctx.turnstiles = Some(Arc::clone(&hub_leader));
            head_ctx.epoch_key = Some(("tep8-queued-dep".to_owned(), 1, 93));
            head_ctx.all_local_groups = false;
            head_ctx.expert_union = true;
            let _head_guard = head_ctx.enter();

            // 2-group `TEP8` route:
            // - `PEER_GROUP` (`GroupId(3)`) is LOCAL-ONLY on Leader (`remotes = []`)
            // - `GROUP` (`GroupId(0)`) is REMOTE-ONLY on Peer (`workers = []`, `remotes = [remote]`)
            let (_, local_workers) = super::super::tests::node(1);
            let wm_local = Watermark::new(PEER_GROUP, 1, Vec::new());
            let wm_remote = Watermark::new(GROUP, 1, Vec::new());
            let route = Arc::new(
                Route::new(
                    vec![wm_local, wm_remote],
                    local_workers,
                    vec![(vec![GROUP], Arc::clone(&remote))],
                )
                .expect("tep8 2-group route"),
            );
            let remote_decode = |seq: u64| ScheduleOutput {
                group: GROUP,
                ..test_decode(seq, 1)
            };

            // Dispatch Batch 1 on remote group and wait until Peer holds it in-flight.
            let sub1 = route.submit(remote_decode(1)).expect("submit 1");
            batch1_arrived_rx
                .recv_timeout(LONG)
                .expect("peer received batch 1");

            // Register Leader sanitizer and hold `PHASE_GRANTED (gen = 0)`.
            let reg_leader = hub_leader
                .register_session(BTreeSet::from([[0x32_u8; 16]]), Duration::from_secs(5))
                .expect("register leader");
            let cli_leader =
                TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
            let guard0 = cli_leader
                .acquire(Duration::from_secs(5))
                .expect("acquire gen 0");

            // Submit Batch 2 on remote group while Batch 1 is STILL in-flight on Peer.
            let route_bg = Arc::clone(&route);
            let submitter2 = std::thread::spawn(move || {
                let sub2 = route_bg.submit(remote_decode(2)).expect("submit 2");
                sub2.wait()
            });

            // Peer MUST observe `QuiesceTurnstile { wait_peer_turn: false }` while Batch 1 is queued.
            quiesce_arrived_rx
                .recv_timeout(LONG)
                .expect("Route must issue QuiesceTurnstile while batch 1 is queued");

            // Let Peer naturally drain queued Batch 1 and complete `QuiesceTurnstile`.
            let _ = finish_batch1_tx.send(());
            assert!(matches!(sub1.wait(), Status::Success(_)));

            // Release `guard0`: `enter_union_step` wakes and transmits `Submit(2)`.
            drop(guard0);
            assert!(matches!(
                submitter2.join().expect("submitter 2"),
                Status::Success(_)
            ));
            drop(reg_leader);

            // Now submit on Leader's LOCAL-ONLY group (`PEER_GROUP`, `remotes = []`) after Peer
            // completed `WatchTurnstile`: MUST NOT drop `peer_yield` — MUST issue
            // `QuiesceTurnstile { wait_peer_turn: true }` to Peer while holding `union_fence`!
            let local_done = Arc::new(AtomicBool::new(false));
            let local_done_bg = Arc::clone(&local_done);
            let route_local = Arc::clone(&route);
            let local_submitter = std::thread::spawn(move || {
                for seq in 10_u64..=30 {
                    let sub = route_local
                        .submit(test_decode(seq, 1))
                        .expect("submit local-only group");
                    assert!(matches!(sub.wait(), Status::Success(_)));
                    if local_done_bg.load(Ordering::Acquire) {
                        break;
                    }
                }
            });

            peer_wait_quiesce_rx.recv_timeout(LONG).expect(
                "local-only group must trigger QuiesceTurnstile(wait_peer_turn=true) on Peer",
            );

            // Concurrently submit Batch 3 on the remote group while `QuiesceTurnstile(true)` is
            // still blocked on Peer: `union_fence.write()` holds Batch 3 back until Peer finishes
            // its standalone sanitizer turn!
            let route_bg3 = Arc::clone(&route);
            let submitter3 = std::thread::spawn(move || {
                let sub3 = route_bg3.submit(remote_decode(3)).expect("submit 3");
                sub3.wait()
            });

            local_done.store(true, Ordering::Release);
            let _ = release_peer_turn_tx.send(());
            local_submitter.join().expect("local submitter join");
            assert!(matches!(
                submitter3.join().expect("submitter 3"),
                Status::Success(_)
            ));

            remote.close();
            peer_thread.join().expect("peer thread");
        }

        // Part 2: `DP2×TP4` with simultaneous Leader solo sanitizer + Peer solo sanitizer.
        {
            let (listener, address) = listener();
            let (peer_liveness, _) = self::liveness();
            let (head_liveness, _) = self::liveness();
            let hub_leader = Arc::new(TurnstileHub::default());
            let hub_peer = Arc::new(TurnstileHub::default());

            let hub_peer_bg = Arc::clone(&hub_peer);
            let peer = std::thread::spawn(move || {
                let mut ctx = EpochContext::default();
                ctx.turnstiles = Some(hub_peer_bg);
                ctx.epoch_key = Some(("dp2-dep".to_owned(), 1, 96));
                ctx.all_local_groups = false;
                let _guard = ctx.enter();

                let channel = register(&address, 4, 26, LONG).expect("peer registers");
                let (peer_route, peer_workers) = super::super::tests::node(1);
                let upstream =
                    Upstream::serve_jobs(channel, peer_route, peer_liveness).expect("peer serves");
                (upstream, peer_workers)
            });

            let (accepted, channel) = accept(&listener, 1, 26, LONG)
                .expect("accept")
                .pop()
                .expect("one peer");
            let remote = Remote::spawn(accepted, channel, head_liveness).expect("remote");
            let (upstream, _peer_workers) = peer.join().expect("peer");

            let mut head_ctx = EpochContext::default();
            head_ctx.turnstiles = Some(Arc::clone(&hub_leader));
            head_ctx.epoch_key = Some(("dp2-dep".to_owned(), 1, 95));
            head_ctx.all_local_groups = false;
            let _head_guard = head_ctx.enter();

            // Model `DP2×TP4`: `PEER_GROUP` lives exclusively on Leader (`remotes = []`), while
            // `GROUP` lives exclusively on Peer (`workers = []`, `remotes = [remote]`).
            let (_, local_workers) = super::super::tests::node(1);
            let wm_local = Watermark::new(PEER_GROUP, 1, Vec::new());
            let wm_remote = Watermark::new(GROUP, 1, Vec::new());
            let route = Route::new(
                vec![wm_local, wm_remote],
                local_workers,
                vec![(vec![GROUP], Arc::clone(&remote))],
            )
            .expect("dp2 route");

            // Register independent solo sanitizers simultaneously on BOTH Leader AND Peer.
            let reg_leader = hub_leader
                .register_session(BTreeSet::from([[0x40_u8; 16]]), Duration::from_secs(5))
                .expect("register leader");
            let cli_leader =
                TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
            let pending_leader0 = cli_leader.post_request().expect("post leader gen 0");

            let reg_peer = hub_peer
                .register_session(BTreeSet::from([[0x41_u8; 16]]), Duration::from_secs(5))
                .expect("register peer");
            let cli_peer =
                TurnstileClient::from_dup_fds(reg_peer.raw_fd(), reg_peer.event_fd()).unwrap();
            let pending_peer0 = cli_peer.post_request().expect("post peer gen 0");

            let key_local = GroupKey {
                engine: 95,
                group: u32::from(PEER_GROUP.0),
            };
            let key_remote = GroupKey {
                engine: 96,
                group: u32::from(GROUP.0),
            };

            // Local-only group schedules yield for Leader's sanitizer.
            let sub_local = route.submit(test_decode(1, 1)).expect("submit local group");
            assert!(matches!(sub_local.wait(), Status::Success(_)));
            assert!(
                hub_leader.has_coordinated_yield(key_local, 1),
                "local-only DP group must schedule yield on Leader"
            );

            // Remote-only group arms `WatchTurnstile` even on the very same turn where Leader's
            // hub ALSO has a pending request (no short-circuit behind `hub_leader`).
            let sub_remote1 = route.submit(batch(1)).expect("submit remote 1");
            let _ = sub_remote1.wait();
            assert!(
                hub_peer.has_coordinated_yield(key_remote, 1),
                "remote-only DP group must receive yield_step on seq 1"
            );

            // Wait for `WatchTurnstile` #1 (Peer `gen = 0`) to land while `pending_leader0` is
            // STILL active — must advance `peer_epoch` (`0 -> 1`) and stamp another `yield_step`.
            let mut peer_gen0_seq = None;
            for seq in 2_u64..=20 {
                let sub = route.submit(batch(seq)).expect("submit remote gen 0");
                let _ = sub.wait();
                if hub_peer.has_coordinated_yield(key_remote, seq) {
                    peer_gen0_seq = Some(seq);
                    break;
                }
            }
            let after_gen0 = peer_gen0_seq
                .expect("Peer solo sanitizer gen 0 WatchTurnstile must not be starved by Leader");

            // Now advance Peer's solo sanitizer (`0 -> 1`) while Leader's `pending_leader0` is
            // STILL pending — `WatchTurnstile` #2 must deliver `gen = 1` as well!
            let guard_peer0 = pending_peer0
                .acquire(Duration::from_secs(5))
                .expect("peer acquire 0");
            drop(guard_peer0);
            let _pending_peer1 = cli_peer.post_request().expect("post peer gen 1");

            let mut saw_peer_gen1 = false;
            for seq in (after_gen0 + 1)..=(after_gen0 + 20) {
                let sub = route.submit(batch(seq)).expect("submit remote gen 1");
                let _ = sub.wait();
                if hub_peer.has_coordinated_yield(key_remote, seq) {
                    saw_peer_gen1 = true;
                    break;
                }
            }
            assert!(
                saw_peer_gen1,
                "Peer solo sanitizer gen 1 must not be starved while Leader sanitizer gen 0 is pending"
            );
            drop(pending_leader0);

            remote.close();
            upstream.close();
        }
    }
}
