//! A member's lease while its service thread waits for work of its own.
//!
//! A member's service thread serves the node's part of the deployment ([`super::Local`]) itself,
//! and some of the work of an exec takes as long as the node's state and load make it, which no
//! lease term bounds: reading the image the member's successor runs, and passing the storage
//! server on to that successor. The member's lease ([`crate::supervision::lease`]) runs on
//! meanwhile: a member whose heartbeats go unrenewed for a third of the term ends every process
//! it runs. So while the service thread waits for such work, it runs the work on a thread of its
//! own and goes on with the lease alone: it sends the heartbeats its lease asks for and takes the
//! leader's renewals and its statement of an exec ([`beating`]). Every other frame stays received
//! on its connection, in order, for the service loop of this process or its successor
//! ([`service::Connection::try_take`]); nothing else is served until the work ends.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use proto::process::{
    FromMember, Heartbeat, LeaderExec, Renewal, ToMember, from_member, to_member,
};
use service::{Connection, Wake, Waker};

use crate::supervision::lease::{Lease, monotonic_ns};

/// Performs one non-blocking lease renewal turn on `(leader, lease)`: ingests any `Renewal` and
/// `LeaderExec` frames (leaving all other leader frames queued in order on `leader`), sends a
/// heartbeat if due, and returns the poll descriptors and next wait duration.
fn tend_once(
    leader: &mut Connection,
    lease: &mut Lease,
    failed: &mut bool,
) -> (Vec<libc::pollfd>, Option<Duration>) {
    if *failed {
        return (Vec::new(), None);
    }
    let renewals = leader.try_take::<ToMember>(|message| {
        matches!(
            message.kind,
            Some(to_member::Kind::Renewal(_) | to_member::Kind::LeaderExec(_))
        )
    });
    match renewals {
        Ok(renewals) => {
            for renewal in renewals {
                match renewal.kind {
                    Some(to_member::Kind::Renewal(Renewal { sequence })) => {
                        lease.renewed(sequence);
                    }
                    Some(to_member::Kind::LeaderExec(LeaderExec { deadline_ms })) => {
                        lease.hold(monotonic_ns(), Duration::from_millis(deadline_ms));
                    }
                    _ => {}
                }
            }
        }
        Err(error) => {
            tracing::warn!(
                %error,
                "the leader's connection failed while this member's lease renewal ran"
            );
            *failed = true;
            return (Vec::new(), None);
        }
    }
    if let Err(error) = leader.try_flush() {
        tracing::warn!(
            %error,
            "flushing heartbeat on leader connection failed during lease renewal"
        );
        *failed = true;
        return (Vec::new(), None);
    }
    let now = monotonic_ns();
    if let Some(sequence) = lease.beat(now) {
        // Queue and flush non-blockingly so a stalled/full leader socket can never hang
        // `LeaseRenewer::stop()` or `Drop::drop()`; `leader.poll_fds()` sets `POLLOUT` while
        // queued bytes remain, waking alongside `stop_waker`.
        let heartbeat = FromMember {
            kind: Some(from_member::Kind::Heartbeat(Heartbeat { sequence })),
        };
        if let Err(error) = leader
            .send(&heartbeat)
            .and_then(|()| leader.try_flush().map(|_| ()))
        {
            tracing::warn!(
                %error,
                "sending heartbeat on leader connection failed during lease renewal"
            );
            *failed = true;
            return (Vec::new(), None);
        }
    }
    // A lease that ran out is ended by the service loop once control returns; until then only
    // the leader's bytes wake this thread, as a lease's end would wake it at once.
    let timeout = (!lease.expired(now)).then(|| lease.wait(now));
    (leader.poll_fds().to_vec(), timeout)
}

/// Independent background lease-renewal thread that holds the member's leader [`Connection`] and
/// [`Lease`] across blocking restart, proposal, storage switchover, checkpoint, and restoration
/// phases where the member's service loop is not running.
///
/// Continuously sends heartbeats on schedule and ingests `ToMember::Renewal` /
/// `ToMember::LeaderExec` frames while preserving every other leader frame in order on
/// `Connection`. Stopping via [`Self::stop`] or [`Self::refresh_and_stop`] joins the thread and
/// hands `(Connection, Lease)` back cleanly; dropping the guard stops and joins the thread
/// automatically so no background thread can leak.
pub(crate) struct LeaseRenewer {
    inner: RenewerInner,
}

enum RenewerInner {
    Running {
        stop: Arc<AtomicBool>,
        refresh: Arc<AtomicBool>,
        wake: Wake,
        handle: std::thread::JoinHandle<(Connection, Lease)>,
    },
    Inline(Option<Box<(Connection, Lease)>>),
    Stopped,
}

impl LeaseRenewer {
    /// Starts an independent renewal thread for `(leader, lease)`.
    pub(crate) fn start(leader: Connection, lease: Lease) -> Self {
        let mut stop_waker = match Waker::new() {
            Ok(waker) => waker,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "could not create wake descriptor for independent lease renewal thread"
                );
                return Self {
                    inner: RenewerInner::Inline(Some(Box::new((leader, lease)))),
                };
            }
        };
        let wake = stop_waker.wake();
        let stop = Arc::new(AtomicBool::new(false));
        let refresh = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let refresh_bg = Arc::clone(&refresh);
        let handoff = Arc::new(std::sync::Mutex::new(Some((leader, lease))));
        let bg_handoff = Arc::clone(&handoff);
        let spawned = std::thread::Builder::new()
            .name("hlse-lease-renewer".to_owned())
            .spawn(move || {
                let (mut leader, mut lease) = match ::service::lock(&bg_handoff).take() {
                    Some(pair) => pair,
                    None => unreachable!("lease renewer handoff slot populated before spawn"),
                };
                let mut failed = false;
                loop {
                    let (mut descriptors, timeout) =
                        tend_once(&mut leader, &mut lease, &mut failed);
                    if stop_bg.load(Ordering::Acquire) {
                        if refresh_bg.load(Ordering::Acquire) && !failed {
                            refresh_before_boundary(&mut leader, &mut lease, &mut failed);
                        }
                        break;
                    }
                    descriptors.push(stop_waker.poll_fd());
                    if let Err(error) = ::service::wait_ready(&mut descriptors, timeout) {
                        tracing::warn!(%error, "independent lease renewal wait failed");
                    }
                    stop_waker.drain();
                }
                (leader, lease)
            });
        match spawned {
            Ok(handle) => Self {
                inner: RenewerInner::Running {
                    stop,
                    refresh,
                    wake,
                    handle,
                },
            },
            Err(error) => {
                tracing::error!(
                    %error,
                    "failed to spawn independent lease renewal thread; keeping lease inline"
                );
                let (leader, lease) = match ::service::lock(&handoff).take() {
                    Some(pair) => pair,
                    None => unreachable!("lease renewer handoff slot intact after failed spawn"),
                };
                Self {
                    inner: RenewerInner::Inline(Some(Box::new((leader, lease)))),
                }
            }
        }
    }

    /// Stops the independent renewal thread and returns `(leader, lease)`.
    pub(crate) fn stop(mut self) -> (Connection, Lease) {
        self.take_inner(false)
    }

    /// Requests one final fresh heartbeat + renewal round-trip before stopping (bounded by one
    /// heartbeat interval) so a subsequent `Connection::checkpoint` crosses the exec boundary
    /// with a full fresh `L / 3` lease margin, then returns `(leader, lease)`.
    pub(crate) fn refresh_and_stop(mut self) -> (Connection, Lease) {
        self.take_inner(true)
    }

    fn take_inner(&mut self, refresh_first: bool) -> (Connection, Lease) {
        match std::mem::replace(&mut self.inner, RenewerInner::Stopped) {
            RenewerInner::Running {
                stop,
                refresh,
                wake,
                handle,
            } => {
                if refresh_first {
                    refresh.store(true, Ordering::Release);
                }
                stop.store(true, Ordering::Release);
                wake.wake();
                match handle.join() {
                    Ok(pair) => pair,
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            RenewerInner::Inline(Some(mut pair)) => {
                if refresh_first {
                    let mut failed = false;
                    refresh_before_boundary(&mut pair.0, &mut pair.1, &mut failed);
                }
                *pair
            }
            RenewerInner::Inline(None) | RenewerInner::Stopped => {
                unreachable!("LeaseRenewer::take_inner called more than once")
            }
        }
    }
}

impl Drop for LeaseRenewer {
    fn drop(&mut self) {
        if let RenewerInner::Running {
            stop, wake, handle, ..
        } = std::mem::replace(&mut self.inner, RenewerInner::Stopped)
        {
            stop.store(true, Ordering::Release);
            wake.wake();
            let _ = handle.join();
        }
    }
}

/// Issues one immediate heartbeat and waits briefly (bounded by one heartbeat interval, capped at
/// 500 ms) for both flushing and the leader's `Renewal` so an exec boundary starts with a fresh
/// `L / 3` margin without ever blocking indefinitely on a stalled leader socket.
fn refresh_before_boundary(leader: &mut Connection, lease: &mut Lease, failed: &mut bool) {
    let now = monotonic_ns();
    if *failed || lease.expired(now) {
        return;
    }
    let sequence = lease.force_beat(now);
    let heartbeat = FromMember {
        kind: Some(from_member::Kind::Heartbeat(Heartbeat { sequence })),
    };
    if leader
        .send(&heartbeat)
        .and_then(|()| leader.try_flush().map(|_| ()))
        .is_err()
    {
        *failed = true;
        return;
    }
    let bound = lease
        .config()
        .heartbeat_interval()
        .clamp(Duration::from_millis(20), Duration::from_millis(500));
    let deadline = Instant::now() + bound;
    while !*failed && !lease.is_renewed_through(sequence) {
        let now_instant = Instant::now();
        if now_instant >= deadline {
            break;
        }
        let mut descriptors = leader.poll_fds().to_vec();
        let remaining = deadline.saturating_duration_since(now_instant);
        if ::service::wait_ready(&mut descriptors, Some(remaining)).is_err() {
            break;
        }
        let _ = tend_once(leader, lease, failed);
    }
    if !*failed && leader.try_flush().is_err() {
        *failed = true;
    }
}

/// Runs `work` on a thread of its own while this thread holds the member's `lease` on the
/// leader's connection `leader`, as the member's service loop does: it sends each heartbeat that
/// falls due and takes the leader's renewals. Returns what `work` returned.
///
/// The lease is not ended here when it runs out: the service loop that follows ends the node's
/// processes at its first round, as it does for a lease that ran out while it waited.
pub(super) fn beating<T: Send>(
    leader: &mut Connection,
    lease: &mut Lease,
    work: impl FnOnce() -> T + Send,
) -> T {
    let mut failed = false;
    alongside(work, || tend_once(leader, lease, &mut failed))
}

/// Runs `work` on a scoped thread and, until it returned, calls `tend` on this thread whenever
/// one of the descriptors `tend` last returned turned ready or its timeout passed; returns what
/// `work` returned. A `work` that panics panics here.
fn alongside<T: Send>(
    work: impl FnOnce() -> T + Send,
    mut tend: impl FnMut() -> (Vec<libc::pollfd>, Option<Duration>),
) -> T {
    let mut finished_wake = match Waker::new() {
        Ok(waker) => waker,
        Err(error) => {
            tracing::warn!(%error, "no wake for the end of the service's own work; it runs alone");
            return work();
        }
    };
    let wake = finished_wake.wake();
    // Set before the wake fires, so a round that sees it unset waits on a wake still pending.
    let finished = Arc::new(AtomicBool::new(false));
    let ended = Arc::clone(&finished);
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let returned = work();
            ended.store(true, Ordering::Release);
            wake.wake();
            returned
        });
        loop {
            let (mut descriptors, timeout) = tend();
            if finished.load(Ordering::Acquire) {
                break;
            }
            descriptors.push(finished_wake.poll_fd());
            if let Err(error) = ::service::wait_ready(&mut descriptors, timeout) {
                tracing::warn!(%error, "waiting beside the service's own work failed");
            }
            finished_wake.drain();
        }
        match worker.join() {
            Ok(returned) => returned,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;

    use proto::process::Released;

    use super::*;

    const WAIT: Duration = Duration::from_secs(10);

    /// The leader's end and the member's end of a member's connection.
    fn linked() -> (Connection, Connection) {
        let (leader, member) = UnixStream::pair().unwrap();
        (
            Connection::new(leader).unwrap(),
            Connection::new(member).unwrap(),
        )
    }

    /// The bytes of an executable streamed through a pipe whose writer stalls until `stall`
    /// returns, as a file system whose servers stall serves an image's pages: the read end to
    /// read the image from, and the image's bytes.
    fn stalled_image(stall: impl FnOnce() + Send + 'static) -> (std::io::PipeReader, Vec<u8>) {
        let image = std::fs::read("/bin/true").unwrap();
        let (reader, mut writer) = std::io::pipe().unwrap();
        let written = image.clone();
        std::thread::spawn(move || {
            stall();
            std::io::Write::write_all(&mut writer, &written).unwrap();
        });
        (reader, image)
    }

    /// Reads the image `source` streams to its end, as a copy of it into memory does.
    fn read_image(mut source: std::io::PipeReader) -> Vec<u8> {
        let mut copied = Vec::new();
        std::io::Read::read_to_end(&mut source, &mut copied).unwrap();
        copied
    }

    /// While a member's own work reads an image from a source that stalls longer than its lease
    /// would last unrenewed, the member sends the heartbeats its lease asks for and takes their
    /// renewals, so the lease holds when the read ends; a frame the leader sent stays received
    /// for the service loop.
    #[test]
    fn a_member_holds_its_lease_while_its_own_work_reads_a_stalled_image() {
        let (mut leader_end, member_end) = linked();
        let mut member_end = member_end;
        let term = Duration::from_millis(600);
        let mut lease = Lease::with_config(
            crate::supervision::lease::LeaseConfig::from_term(term),
            monotonic_ns(),
        );
        let (stop, stopped) = mpsc::channel::<()>();

        leader_end
            .deliver(&ToMember {
                kind: Some(to_member::Kind::Released(Released {
                    connection: 3,
                    engine: Some(9),
                })),
            })
            .unwrap();
        // The leader renews every heartbeat it hears until it is stopped.
        let leader = std::thread::spawn(move || {
            let mut renewed = 0;
            while stopped.try_recv().is_err() {
                let Some(message) = leader_end
                    .recv::<FromMember>(Duration::from_millis(10))
                    .unwrap()
                else {
                    continue;
                };
                if let Some(from_member::Kind::Heartbeat(Heartbeat { sequence })) = message.kind {
                    leader_end
                        .deliver(&ToMember {
                            kind: Some(to_member::Kind::Renewal(Renewal { sequence })),
                        })
                        .unwrap();
                    renewed += 1;
                }
            }
            renewed
        });

        // The source stalls three times the third of the term a lease lasts past its last
        // renewed heartbeat.
        let (source, image) = stalled_image(move || std::thread::sleep(term));
        let copied = beating(&mut member_end, &mut lease, move || read_image(source));
        assert!(copied == image, "the image was read whole");
        stop.send(()).unwrap();
        let renewed = leader.join().unwrap();

        assert!(renewed >= 3, "the member beat through the work: {renewed}");
        assert!(!lease.expired(monotonic_ns()), "the lease holds: {lease:?}");
        let first: ToMember = member_end.recv(WAIT).unwrap().unwrap();
        assert!(
            matches!(
                first.kind,
                Some(to_member::Kind::Released(Released {
                    connection: 3,
                    engine: Some(9)
                }))
            ),
            "{first:?}"
        );
    }

    /// An independent [`LeaseRenewer`] thread keeps renewing heartbeats continuously across
    /// multi-stage member restart/proposal/checkpoint/restoration work exceeding `3 * (L / 3)`,
    /// refreshes the lease window right before `refresh_and_stop` so the checkpointed boundary
    /// starts fresh, and preserves unrelated leader frames in order.
    #[test]
    fn independent_renewer_holds_lease_across_multi_stage_handover_longer_than_margin() {
        let (mut leader_end, member_end) = linked();
        let term = Duration::from_millis(450); // member margin L/3 = 150ms, cadence L/10 = 45ms
        let lease = Lease::with_config(
            crate::supervision::lease::LeaseConfig::from_term(term),
            monotonic_ns(),
        );
        let (stop, stopped) = mpsc::channel::<()>();

        leader_end
            .deliver(&ToMember {
                kind: Some(to_member::Kind::Released(Released {
                    connection: 11,
                    engine: Some(27),
                })),
            })
            .unwrap();

        let leader = std::thread::spawn(move || {
            let mut renewed = 0usize;
            while stopped.try_recv().is_err() {
                let Some(message) = leader_end
                    .recv::<FromMember>(Duration::from_millis(5))
                    .unwrap()
                else {
                    continue;
                };
                if let Some(from_member::Kind::Heartbeat(Heartbeat { sequence })) = message.kind {
                    leader_end
                        .deliver(&ToMember {
                            kind: Some(to_member::Kind::Renewal(Renewal { sequence })),
                        })
                        .unwrap();
                    renewed += 1;
                }
            }
            renewed
        });

        let renewer = LeaseRenewer::start(member_end, lease);
        // Simulate three slow sequential handover phases (proposal + storage switch + checkpoint)
        // totaling 500ms (> 3× the 150ms member lease margin).
        std::thread::sleep(Duration::from_millis(180));
        std::thread::sleep(Duration::from_millis(180));
        std::thread::sleep(Duration::from_millis(140));

        let (mut member_end, lease) = renewer.refresh_and_stop();
        stop.send(()).unwrap();
        let renewed = leader.join().unwrap();

        assert!(
            renewed >= 5,
            "independent renewer must beat continuously across all slow handover stages: {renewed}"
        );
        assert!(
            !lease.expired(monotonic_ns()),
            "lease must remain fresh after 500ms handover (> 3x 150ms margin): {lease:?}"
        );
        assert!(
            member_end.can_checkpoint(),
            "connection must stay checkpointable immediately after refresh_and_stop"
        );
        let preserved: ToMember = member_end.recv(WAIT).unwrap().unwrap();
        assert!(
            matches!(
                preserved.kind,
                Some(to_member::Kind::Released(Released {
                    connection: 11,
                    engine: Some(27)
                }))
            ),
            "non-renewal leader frames must remain queued in order: {preserved:?}"
        );
    }

    /// Dropping [`LeaseRenewer`] without calling `stop` terminates the background renewal thread
    /// cleanly without leaking or hanging.
    #[test]
    fn dropping_lease_renewer_stops_background_thread_cleanly() {
        let (_leader_end, member_end) = linked();
        let lease = Lease::with_config(
            crate::supervision::lease::LeaseConfig::from_term(Duration::from_secs(30)),
            monotonic_ns(),
        );
        let renewer = LeaseRenewer::start(member_end, lease);
        drop(renewer);
    }

    /// Regression for `#2208` Defect 5a: `RenewerInner::Inline` must still execute
    /// `refresh_before_boundary` when `refresh_and_stop()` is called.
    #[test]
    fn inline_renewer_refreshes_lease_before_boundary() {
        let (mut leader_end, member_end) = linked();
        let config = crate::supervision::lease::LeaseConfig::from_term(Duration::from_millis(600));
        let lease = Lease::with_config(config, monotonic_ns());
        let renewer = LeaseRenewer {
            inner: RenewerInner::Inline(Some(Box::new((member_end, lease)))),
        };
        let leader = std::thread::spawn(move || {
            let msg: FromMember = leader_end.recv(WAIT).unwrap().unwrap();
            let Some(from_member::Kind::Heartbeat(Heartbeat { sequence })) = msg.kind else {
                panic!("expected heartbeat from inline refresh, got {msg:?}");
            };
            leader_end
                .deliver(&ToMember {
                    kind: Some(to_member::Kind::Renewal(Renewal { sequence })),
                })
                .unwrap();
            sequence
        });

        let (_member_end, lease) = renewer.refresh_and_stop();
        let sequence = leader.join().unwrap();
        assert!(
            lease.is_renewed_through(sequence),
            "inline refresh_and_stop must send heartbeat and record leader renewal"
        );
    }

    /// Regression for `#2208` Defect 5b: a stalled/full leader Unix socket must never cause
    /// `LeaseRenewer::stop()` or `Drop` to block indefinitely on unbounded `Connection::deliver`.
    #[test]
    fn stalled_leader_socket_never_blocks_lease_renewer_stop_or_drop() {
        use std::io::Write as _;

        let (leader_raw, member_raw) = UnixStream::pair().unwrap();
        // Fill member_raw's kernel send buffer completely without reading on leader_raw.
        member_raw.set_nonblocking(true).unwrap();
        let chunk = vec![0u8; 4096];
        loop {
            match (&member_raw).write(&chunk) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) => panic!("unexpected write error while filling send buffer: {err}"),
            }
        }

        let member_end = Connection::new(member_raw).unwrap();
        let config = crate::supervision::lease::LeaseConfig::from_term(Duration::from_millis(100));
        let lease = Lease::with_config(config, monotonic_ns());
        let renewer = LeaseRenewer::start(member_end, lease);
        // Wait past two heartbeat intervals while leader_raw reads nothing.
        std::thread::sleep(Duration::from_millis(40));

        let start = Instant::now();
        let (_returned, _lease) = renewer.stop();
        drop(leader_raw);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "LeaseRenewer::stop() must not hang when leader socket send buffer is full"
        );
    }
}
