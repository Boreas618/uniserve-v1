//! The node's leases while the service thread waits for work of its own.
//!
//! The service thread serves the node's part of the deployment ([`super::Local`]) itself, and
//! some of that work takes as long as the node's state and load make it, which no lease term
//! bounds: reading the image an exec runs next, and an exec's handoff of the storage server,
//! where the image that executes waits until the server has nothing in flight and writes its
//! state ([`Local::hand_over`]) and the next image restores that state before its service goes
//! on ([`Local::adopt`]). The storage server's start is not among them: it runs on a thread of
//! its own while the service thread serves on ([`crate::supervision::claims::ClaimHolder`]). The leases of the deployment's members ([`crate::supervision::lease`])
//! run on meanwhile: a member whose heartbeats go unrenewed for a third of the term ends every
//! process it runs. So while the service thread waits for such work on a node that holds or
//! grants leases, it runs the work on a thread of its own and goes on with the leases alone: the
//! leader renews every heartbeat its members send ([`renewing`]), and a member sends the
//! heartbeats its lease asks for and takes the leader's renewals and its statement of an exec
//! ([`beating`]). The exec itself, from the leader's statement to its next image's service,
//! renews nothing: the members hold their leases through it instead
//! ([`crate::supervision::lease`]). Every other frame stays received on its connection, in
//! order, for the service loop of this image or the next ([`service::Connection::try_take`]);
//! nothing else is served until the work ends.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use proto::process::{
    FromMember, Heartbeat, LeaderExec, Renewal, ToMember, from_member, to_member,
};
use service::{Connection, Waker};

use super::Membership;
use crate::supervision::lease::{Lease, monotonic_ns};

/// Runs `work` on a thread of its own while this thread renews the heartbeat of every member in
/// `members`, as the leader's service loop does, and returns what `work` returned. With no
/// member, no lease waits on this node, and `work` runs on this thread.
///
/// A member whose connection fails is left alone: the service loop that follows finds the
/// failure and loses the member.
pub(super) fn renewing<T: Send>(members: &mut [Membership], work: impl FnOnce() -> T + Send) -> T {
    if members.is_empty() {
        return work();
    }
    let mut failed = vec![false; members.len()];
    alongside(work, || {
        let now = monotonic_ns();
        let mut descriptors = Vec::new();
        for (member, failed) in members.iter_mut().zip(&mut failed) {
            if *failed {
                continue;
            }
            let beats = member.connection.try_take::<FromMember>(|message| {
                matches!(message.kind, Some(from_member::Kind::Heartbeat(_)))
            });
            match beats {
                Ok(beats) => {
                    for beat in beats {
                        let Some(from_member::Kind::Heartbeat(Heartbeat { sequence })) = beat.kind
                        else {
                            continue;
                        };
                        member.heard = now;
                        // A renewal that cannot be written fails the connection, which the
                        // service loop finds.
                        let _ = member.connection.deliver(&ToMember {
                            kind: Some(to_member::Kind::Renewal(Renewal { sequence })),
                        });
                    }
                    descriptors.extend(member.connection.poll_fds());
                }
                Err(error) => {
                    tracing::warn!(
                        node_rank = member.node_rank,
                        host = %member.host,
                        %error,
                        "a member's connection failed while the leader's service waited for \
                         work of its own"
                    );
                    *failed = true;
                }
            }
        }
        (descriptors, None)
    })
}

/// Runs `work` on a thread of its own while this thread holds the member's `lease` on the
/// leader's connection `leader`, as the member's service loop does: it sends each heartbeat that
/// falls due and takes the leader's renewals. Returns what `work` returned.
///
/// The lease is not ended here when it runs out: the service loop that follows ends the node's
/// processes at its first round, as it does for a lease that ran out while it waited.
pub(super) fn beating<T: Send>(
    leader: &mut Connection,
    lease: &mut Option<Lease>,
    work: impl FnOnce() -> T + Send,
) -> T {
    let Some(lease) = lease else {
        return work();
    };
    let mut failed = false;
    alongside(work, || {
        if failed {
            return (Vec::new(), None);
        }
        // The leader's renewals, and its statement of an exec, which holds the lease as the
        // service loop holds it.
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
                    "the leader's connection failed while this member's service waited for \
                     work of its own"
                );
                failed = true;
                return (Vec::new(), None);
            }
        }
        let now = monotonic_ns();
        if let Some(sequence) = lease.beat(now) {
            // A heartbeat that cannot be written fails the connection, which the next take
            // reports.
            let _ = leader.deliver(&FromMember {
                kind: Some(from_member::Kind::Heartbeat(Heartbeat { sequence })),
            });
        }
        // A lease that ran out is ended by the service loop once the work returned; until then
        // only the leader's bytes wake this thread, as a lease's end would wake it at once.
        let timeout = (!lease.expired(now)).then(|| lease.wait(now));
        (leader.poll_fds().to_vec(), timeout)
    })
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

    use proto::process::{Exited, Released};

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

    /// A member as the leader holds it, on `connection`, heard last at `heard`.
    fn membership(connection: Connection, heard: u64) -> Membership {
        Membership {
            node_rank: 1,
            host: "member".to_owned(),
            address: String::new(),
            version: proto::ENGINE_INTERFACE.newest(),
            connection,
            forwarded: Vec::new(),
            started: Vec::new(),
            lease: Some(Duration::from_secs(30)),
            heard,
            held: 0,
            rejoin_handover: None,
            supports_exec: true,
        }
    }

    /// While the leader's own work reads an image from a source that stalls, a member's
    /// heartbeat is renewed and heard, and the frame the member sent before it stays received,
    /// first, for the service loop.
    #[test]
    fn a_leader_renews_heartbeats_while_its_own_work_reads_a_stalled_image() {
        let (leader_end, mut member_end) = linked();
        let mut members = [membership(leader_end, 0)];
        let (release, released) = mpsc::channel::<()>();
        // The image arrives only once the member's heartbeat was renewed: the renewal came while
        // the read stalled.
        let (source, image) = stalled_image(move || released.recv_timeout(WAIT).unwrap());

        let member = std::thread::spawn(move || {
            member_end
                .deliver(&FromMember {
                    kind: Some(from_member::Kind::Exited(Exited {
                        connection: Some(7),
                        exit: None,
                    })),
                })
                .unwrap();
            member_end
                .deliver(&FromMember {
                    kind: Some(from_member::Kind::Heartbeat(Heartbeat { sequence: 4 })),
                })
                .unwrap();
            let renewal: ToMember = member_end.recv(WAIT).unwrap().expect("a renewal");
            release.send(()).unwrap();
            renewal
        });

        let copied = renewing(&mut members, move || read_image(source));
        assert!(copied == image, "the image was read whole");
        assert_eq!(
            member.join().unwrap().kind,
            Some(to_member::Kind::Renewal(Renewal { sequence: 4 }))
        );
        assert!(members[0].heard > 0, "the heartbeat was heard");

        let first: FromMember = members[0].connection.recv(WAIT).unwrap().unwrap();
        assert!(
            matches!(
                first.kind,
                Some(from_member::Kind::Exited(Exited {
                    connection: Some(7),
                    ..
                }))
            ),
            "{first:?}"
        );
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
        let mut lease = Some(Lease::new(term, monotonic_ns()));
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
        let lease = lease.unwrap();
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
}
