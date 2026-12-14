//! A successor's demand for device memory answered by its leaving predecessor's release plan
//! (Storage Protocol version 63), and the reclaim coordination a predecessor whose head speaks
//! version 59 keeps while resident services roll over.

use std::time::{Duration, Instant};

use ::storage::client::Wait;
use ::storage::protocol::{Event, Holder, Location, ReleaseStep, RequestKey, Segment, StorageTag};
use ::storage::{Claim, Claimant, Client, Error, Role};
use service::Versions;

use crate::server::{GPU, epoch_worker, head, scope, with_stand_in};

/// A deployment whose published epoch 1 leaves for epoch 2: epoch 1's worker reserves 900 bytes
/// of private storage under a limit of 1000, so a segment of 300 bytes for epoch 2 is 200 bytes
/// short. Returns the claim, the daemon's head that holds it, and epoch 1's head (speaking
/// `versions`) and worker.
fn leaving_predecessor(
    server: &crate::server::Running,
    versions: Versions,
) -> (Claim, Client, Client, Client) {
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let pred_head = Client::connect_speaking(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
        versions,
    )
    .unwrap();
    let mut pred_worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    (claim, daemon, pred_head, pred_worker)
}

/// Epoch 2 allocates a segment of 300 bytes on a thread of its own, which waits for the answer.
fn successor_allocates(
    server: &crate::server::Running,
    claim: Claim,
) -> std::thread::JoinHandle<Result<u64, Error>> {
    let socket = server.socket.clone();
    std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        let answer = worker.allocate(
            Location::Device { gpu: GPU },
            300,
            Some(Segment {
                epoch: 2,
                ordinal: 0,
            }),
        );
        answer.map(|(_, record, _)| record.bytes)
    })
}

fn next_event(head: &mut Client) -> Event {
    let deadline = Instant::now() + Duration::from_secs(5);
    match head.wait_next_event(None, Some(deadline)).unwrap() {
        Wait::Done((event, _)) => event,
        other => panic!("expected an event, got {other:?}"),
    }
}

/// A tail segment of one KV region: the region's segments form one chain.
fn object(object: u64, bytes: u64, holders: &[u64]) -> ReleaseStep {
    ReleaseStep {
        object,
        bytes,
        chain: Some(1),
        holders: holders
            .iter()
            .map(|&request| Holder {
                request: RequestKey { origin: 1, request },
                import: false,
            })
            .collect(),
    }
}

/// A step-page chunk: it is mapped and unmapped on its own, so it is of no chain.
fn chunk(object: u64, bytes: u64) -> ReleaseStep {
    ReleaseStep {
        object,
        bytes,
        chain: None,
        holders: Vec::new(),
    }
}

#[test]
fn a_successor_is_granted_the_objects_its_leaving_predecessor_is_told_to_release() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    let successor = successor_allocates(&server, claim);

    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => {
            assert_eq!((gpu, need), (GPU, 200));
        }
        other => panic!("expected a question for the release plan, got {other:?}"),
    }
    pred_head
        .release_plan(
            GPU,
            vec![object(7, 200, &[]), object(8, 300, &[])],
            true,
            Vec::new(),
        )
        .unwrap();
    let command = match next_event(&mut pred_head) {
        Event::Release {
            gpu,
            command,
            objects,
        } => {
            assert_eq!((gpu, objects), (GPU, vec![7]));
            command
        }
        other => panic!("expected the release of the leading object, got {other:?}"),
    };

    // The predecessor releases the object's 200 bytes and reports the command done.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(successor.join().unwrap().unwrap(), 300);
}

#[test]
fn a_chunk_no_request_holds_is_released_while_a_request_holds_the_tail_before_it() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    let successor = successor_allocates(&server, claim);

    assert!(matches!(
        next_event(&mut pred_head),
        Event::DescribeRelease { .. }
    ));
    // Request 41 holds the region's tail segment, which comes first in the plan; the step-page
    // chunk behind it releases without waiting for the request to be handed over.
    pred_head
        .release_plan(
            GPU,
            vec![object(7, 200, &[41]), chunk(9, 200)],
            true,
            Vec::new(),
        )
        .unwrap();
    let command = match next_event(&mut pred_head) {
        Event::Release {
            command, objects, ..
        } => {
            assert_eq!(objects, vec![9]);
            command
        }
        other => panic!("expected the release of the chunk no request holds, got {other:?}"),
    };
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(successor.join().unwrap().unwrap(), 300);
}

#[test]
fn every_holder_of_the_next_object_is_handed_over_before_it_is_released() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    let successor = successor_allocates(&server, claim);

    assert!(matches!(
        next_event(&mut pred_head),
        Event::DescribeRelease { .. }
    ));
    pred_head
        .release_plan(GPU, vec![object(7, 200, &[41, 42])], true, Vec::new())
        .unwrap();
    for expected in [41, 42] {
        let command = match next_event(&mut pred_head) {
            Event::Hand {
                command,
                request,
                host_stage,
                ..
            } => {
                assert_eq!(
                    request,
                    RequestKey {
                        origin: 1,
                        request: expected
                    }
                );
                assert!(!host_stage);
                command
            }
            other => panic!("expected the hand over of request {expected}, got {other:?}"),
        };
        pred_head.command_done(GPU, command).unwrap();
    }
    let command = match next_event(&mut pred_head) {
        Event::Release {
            command, objects, ..
        } => {
            assert_eq!(objects, vec![7]);
            command
        }
        other => panic!("expected the release of the handed-over object, got {other:?}"),
    };
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(successor.join().unwrap().unwrap(), 300);
}

#[test]
fn a_demand_a_complete_plan_cannot_serve_is_refused_with_its_exact_shortfall() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, _pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    let successor = successor_allocates(&server, claim);

    assert!(matches!(
        next_event(&mut pred_head),
        Event::DescribeRelease { .. }
    ));
    pred_head
        .release_plan(GPU, vec![object(7, 50, &[])], true, Vec::new())
        .unwrap();
    match successor.join().unwrap() {
        Err(Error::Server { kind, message }) => {
            assert_eq!(kind, ::storage::protocol::ErrorKind::Quota);
            assert!(
                message.contains("200 bytes short") && message.contains("retirement"),
                "the refusal states the exact shortfall and that the leaving epoch's \
                 retirement gives it: {message}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_predecessor_whose_head_speaks_version_59_is_asked_to_reclaim() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) =
        leaving_predecessor(&server, Versions::new(59, 59));
    assert_eq!(pred_head.version(), 59);
    let successor = successor_allocates(&server, claim);

    match next_event(&mut pred_head) {
        Event::Reclaim { gpu, bytes } => assert_eq!((gpu, bytes), (GPU, 200)),
        other => panic!("expected the reclaim event of version 51, got {other:?}"),
    }
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.reclaimed(GPU, false).unwrap();
    assert_eq!(successor.join().unwrap().unwrap(), 300);
}

#[test]
fn each_lend_no_object_names_is_handed_over_through_the_host_before_a_refusal() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, _pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    let successor = successor_allocates(&server, claim);

    assert!(matches!(
        next_event(&mut pred_head),
        Event::DescribeRelease { .. }
    ));
    let lent = RequestKey {
        origin: 1,
        request: 51,
    };
    pred_head
        .release_plan(GPU, vec![object(7, 50, &[])], true, vec![lent])
        .unwrap();
    let command = match next_event(&mut pred_head) {
        Event::Hand {
            command,
            request,
            host_stage,
            ..
        } => {
            assert_eq!(request, lent);
            assert!(host_stage, "a lent request is handed over through the host");
            command
        }
        other => panic!("expected the hand over of the lent request, got {other:?}"),
    };
    pred_head.command_done(GPU, command).unwrap();
    match successor.join().unwrap() {
        Err(Error::Server { kind, message }) => {
            assert_eq!(kind, ::storage::protocol::ErrorKind::Quota);
            assert!(
                message.contains("200 bytes short") && message.contains("retirement"),
                "once no lend holds the leaving epoch back, the refusal waits for its \
                 retirement: {message}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_predecessor_leaves_until_it_retires_after_its_successor_is_published() {
    let server = with_stand_in();
    let (claim, mut daemon, mut pred_head, _pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    daemon.publish(vec![2]).unwrap();
    let successor = successor_allocates(&server, claim);

    // Epoch 1 still leaves once epoch 2 is published: the demand is answered from its plan.
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 200)),
        other => panic!("expected a question for the release plan, got {other:?}"),
    }
    pred_head
        .release_plan(GPU, vec![object(7, 50, &[])], true, Vec::new())
        .unwrap();
    assert!(successor.join().unwrap().is_err());
}

#[test]
fn in_flight_release_or_describe_does_not_emit_duplicate_describe_release() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);
    let mut worker1 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let mut worker2 = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    let mut worker3 = epoch_worker(&server.socket, scope("text", 0), 2, claim);

    // First allocation: 300 bytes (needs 200). Keep `worker1` alive so its segment stays held.
    let first = std::thread::spawn(move || {
        let bytes = worker1
            .allocate(
                Location::Device { gpu: GPU },
                300,
                Some(Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
            .map(|(_, record, _)| record.bytes);
        (worker1, bytes)
    });
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 200)),
        other => panic!("expected initial DescribeRelease, got {other:?}"),
    }

    // Answer with one unheld object of 200 bytes (incomplete): Release(object 7) is issued.
    pred_head
        .release_plan(GPU, vec![object(7, 200, &[])], false, Vec::new())
        .unwrap();
    let command1 = match next_event(&mut pred_head) {
        Event::Release {
            command, objects, ..
        } => {
            assert_eq!(objects, vec![7]);
            command
        }
        other => panic!("expected Release of object 7, got {other:?}"),
    };

    // While Release(command1) is in flight, a second allocation arrives: no DescribeRelease may
    // be emitted until CommandDone(command1) finishes, so the engine cannot race the release.
    let second = std::thread::spawn(move || {
        let bytes = worker2
            .allocate(
                Location::Device { gpu: GPU },
                250,
                Some(Segment {
                    epoch: 2,
                    ordinal: 1,
                }),
            )
            .map(|(_, record, _)| record.bytes);
        (worker2, bytes)
    });
    match pred_head
        .wait_next_event(None, Some(Instant::now() + Duration::from_millis(100)))
        .unwrap()
    {
        Wait::TimedOut => {}
        other => panic!(
            "no DescribeRelease may be sent while a Release command is still in flight, got {other:?}"
        ),
    }

    // Complete Release(command1): first succeeds, and now exactly one extension DescribeRelease
    // is emitted for the residual 250 bytes.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.command_done(GPU, command1).unwrap();
    let (_worker1, first_bytes) = first.join().unwrap();
    assert_eq!(first_bytes.unwrap(), 300);

    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 250)),
        other => {
            panic!("expected extension DescribeRelease after Release completed, got {other:?}")
        }
    }

    // While that extension DescribeRelease is in flight, a third allocation raises the demand:
    // still no duplicate DescribeRelease may be sent.
    let third = std::thread::spawn(move || {
        let bytes = worker3
            .allocate(
                Location::Device { gpu: GPU },
                100,
                Some(Segment {
                    epoch: 2,
                    ordinal: 2,
                }),
            )
            .map(|(_, record, _)| record.bytes);
        (worker3, bytes)
    });
    match pred_head
        .wait_next_event(None, Some(Instant::now() + Duration::from_millis(100)))
        .unwrap()
    {
        Wait::TimedOut => {}
        other => panic!(
            "no duplicate DescribeRelease may be sent while an extension DescribeRelease is in flight, got {other:?}"
        ),
    }

    // Declare the extension covering both remaining allocations (350 bytes): Release(object 6)
    // runs cleanly without any bogus extension rejection.
    pred_head
        .release_plan(GPU, vec![object(6, 350, &[])], true, Vec::new())
        .unwrap();
    let command2 = match next_event(&mut pred_head) {
        Event::Release {
            command, objects, ..
        } => {
            assert_eq!(objects, vec![6]);
            command
        }
        other => panic!("expected Release of object 6, got {other:?}"),
    };
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 350)])
        .unwrap();
    pred_head.command_done(GPU, command2).unwrap();
    let (_worker2, second_bytes) = second.join().unwrap();
    let (_worker3, third_bytes) = third.join().unwrap();
    assert_eq!(second_bytes.unwrap(), 250);
    assert_eq!(third_bytes.unwrap(), 100);
}

#[test]
fn a_stale_release_plan_from_a_lifted_demand_does_not_fail_the_next_plan() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);

    // First demand (300 bytes -> 200 bytes short) triggers DescribeRelease #1. Keep `worker1`
    // connected so its 300-byte segment stays allocated while the second demand arrives.
    let socket1 = server.socket.clone();
    let first = std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket1, scope("text", 0), 2, claim);
        let bytes = worker
            .allocate(
                Location::Device { gpu: GPU },
                300,
                Some(Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
            .map(|(_, record, _)| record.bytes);
        (worker, bytes)
    });
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => {
            assert_eq!((gpu, need), (GPU, 200));
        }
        other => panic!("expected first DescribeRelease, got {other:?}"),
    }

    // Before the head replies to DescribeRelease #1, the predecessor frees enough private space
    // for the first allocation to settle, lifting reclaim.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    let (_worker1, first_bytes) = first.join().unwrap();
    assert_eq!(first_bytes.unwrap(), 300);
    match next_event(&mut pred_head) {
        Event::LiftReclaim { gpu } => assert_eq!(gpu, GPU),
        other => panic!("expected LiftReclaim after first demand settled, got {other:?}"),
    }

    // A second demand (200 bytes -> 200 bytes short) triggers DescribeRelease #2 before the
    // stale ReleasePlan #1 reaches the Storage Server.
    let socket = server.socket.clone();
    let second = std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        worker
            .allocate(
                Location::Device { gpu: GPU },
                200,
                Some(Segment {
                    epoch: 2,
                    ordinal: 1,
                }),
            )
            .map(|(_, record, _)| record.bytes)
    });
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => {
            assert_eq!((gpu, need), (GPU, 200));
        }
        other => panic!("expected second DescribeRelease, got {other:?}"),
    }

    // Now the stale ReleasePlan #1 arrives first on the FIFO connection, followed immediately by
    // ReleasePlan #2. The stale plan must be dropped cleanly and ReleasePlan #2 must grant the
    // second demand without rejecting it as a non-extending plan.
    pred_head
        .release_plan(GPU, vec![object(10, 200, &[])], false, Vec::new())
        .unwrap();
    pred_head
        .release_plan(GPU, vec![object(11, 200, &[])], true, Vec::new())
        .unwrap();

    let command = match next_event(&mut pred_head) {
        Event::Release {
            command, objects, ..
        } => {
            assert_eq!(objects, vec![11]);
            command
        }
        other => panic!("expected Release of object 11 from second plan, got {other:?}"),
    };
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(second.join().unwrap().unwrap(), 200);
}

#[test]
fn a_plan_arriving_after_concurrent_free_judges_against_live_shortfall_without_handover() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);

    // Epoch 1 holds 900 bytes under limit 1000. Epoch 2 asks for 500 bytes -> initial shortfall is
    // 400 bytes, so the Storage Server asks for a release plan covering 400 bytes.
    let socket = server.socket.clone();
    let successor = std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket, scope("text", 0), 2, claim);
        worker
            .allocate(
                Location::Device { gpu: GPU },
                500,
                Some(Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
            .map(|(_, record, _)| record.bytes)
    });
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => {
            assert_eq!((gpu, need), (GPU, 400));
        }
        other => panic!("expected DescribeRelease for 400 bytes, got {other:?}"),
    }

    // While DescribeRelease is in flight (e.g. a sibling GPU releases a TP-shared KV tail across
    // all GPUs), 300 bytes are freed on this GPU, leaving only 100 bytes of actual shortfall.
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 600)])
        .unwrap();

    // The in-flight DescribeRelease finishes planning against its original 400-byte request: the
    // leading 150-byte object is unheld (sufficient for the 100-byte live shortfall, insufficient
    // for the stale 400-byte snapshot), followed by a 300-byte object held by active request 41.
    pred_head
        .release_plan(
            GPU,
            vec![object(7, 150, &[]), object(8, 300, &[41])],
            false,
            Vec::new(),
        )
        .unwrap();

    // The Storage Server must judge the plan against the 100-byte live shortfall and command
    // Release([7]) immediately, never Hand(request 41).
    let command = match next_event(&mut pred_head) {
        Event::Release {
            gpu,
            command,
            objects,
        } => {
            assert_eq!((gpu, objects), (GPU, vec![7]));
            command
        }
        other => {
            panic!("expected Release of leading unheld object 7 without handover, got {other:?}")
        }
    };

    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 450)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(successor.join().unwrap().unwrap(), 500);
}

#[test]
fn reclaim_failed_during_describe_does_not_leave_stale_describe_tombstone() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);

    // First demand triggers DescribeRelease #1.
    let first = successor_allocates(&server, claim);
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 200)),
        other => panic!("expected first DescribeRelease, got {other:?}"),
    }

    // The leaving head's describe_release fails and answers with ReclaimFailed instead of
    // ReleasePlan: the first allocation fails with that cause, and LiftReclaim ends the plan
    // without leaving a stale_describes tombstone on the surviving epoch.
    pred_head
        .reclaim_failed(GPU, "demote_unheld shortage")
        .unwrap();
    match first.join().unwrap() {
        Err(Error::Server { kind, message }) => {
            assert_eq!(kind, ::storage::protocol::ErrorKind::Quota);
            assert!(
                message.contains("demote_unheld shortage"),
                "unexpected error message: {message}"
            );
        }
        other => panic!("expected QuotaExceeded carrying reclaim failure cause, got {other:?}"),
    }
    match next_event(&mut pred_head) {
        Event::LiftReclaim { gpu } => assert_eq!(gpu, GPU),
        other => panic!("expected LiftReclaim after ReclaimFailed, got {other:?}"),
    }

    // A later demand on the same surviving epoch triggers DescribeRelease #2, and its ReleasePlan
    // must be accepted cleanly rather than dropped as a stale reply from the failed first describe.
    let second = successor_allocates(&server, claim);
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 200)),
        other => panic!("expected second DescribeRelease, got {other:?}"),
    }
    pred_head
        .release_plan(GPU, vec![object(12, 200, &[])], true, Vec::new())
        .unwrap();
    let command = match next_event(&mut pred_head) {
        Event::Release {
            gpu,
            command,
            objects,
        } => {
            assert_eq!((gpu, objects), (GPU, vec![12]));
            command
        }
        other => panic!("expected Release of object 12 after recovery, got {other:?}"),
    };
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(second.join().unwrap().unwrap(), 300);
}

#[test]
fn stale_reclaim_failed_from_lifted_demand_does_not_fail_the_next_plan() {
    let server = with_stand_in();
    let (claim, _daemon, mut pred_head, mut pred_worker) = leaving_predecessor(&server, THIS_BUILD);

    // First demand triggers DescribeRelease #1. Keep worker1 connected so its 300-byte segment
    // remains allocated when the second demand arrives.
    let socket1 = server.socket.clone();
    let first = std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket1, scope("text", 0), 2, claim);
        let bytes = worker
            .allocate(
                Location::Device { gpu: GPU },
                300,
                Some(Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
            .map(|(_, record, _)| record.bytes);
        (worker, bytes)
    });
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 200)),
        other => panic!("expected first DescribeRelease, got {other:?}"),
    }

    // Demand #1 settles before the head replies, lifting reclaim while Describe #1 is still in
    // flight (stale_describes = 1).
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 700)])
        .unwrap();
    let (_worker1, first_bytes) = first.join().unwrap();
    assert_eq!(first_bytes.unwrap(), 300);
    match next_event(&mut pred_head) {
        Event::LiftReclaim { gpu } => assert_eq!(gpu, GPU),
        other => panic!("expected LiftReclaim after first demand settled, got {other:?}"),
    }

    // Second demand triggers DescribeRelease #2 before the stale failure of Describe #1 arrives.
    let socket2 = server.socket.clone();
    let second = std::thread::spawn(move || {
        let mut worker = epoch_worker(&socket2, scope("text", 0), 2, claim);
        worker
            .allocate(
                Location::Device { gpu: GPU },
                200,
                Some(Segment {
                    epoch: 2,
                    ordinal: 1,
                }),
            )
            .map(|(_, record, _)| record.bytes)
    });
    match next_event(&mut pred_head) {
        Event::DescribeRelease { gpu, need } => assert_eq!((gpu, need), (GPU, 200)),
        other => panic!("expected second DescribeRelease, got {other:?}"),
    }

    // The stale ReclaimFailed for Describe #1 arrives first on the FIFO connection, followed by
    // ReleasePlan #2. The stale failure must be absorbed cleanly without failing Demand #2.
    pred_head
        .reclaim_failed(GPU, "stale describe failure")
        .unwrap();
    pred_head
        .release_plan(GPU, vec![object(13, 200, &[])], true, Vec::new())
        .unwrap();

    let command = match next_event(&mut pred_head) {
        Event::Release {
            gpu,
            command,
            objects,
        } => {
            assert_eq!((gpu, objects), (GPU, vec![13]));
            command
        }
        other => panic!("expected Release of object 13 from second plan, got {other:?}"),
    };
    pred_worker
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 500)])
        .unwrap();
    pred_head.command_done(GPU, command).unwrap();
    assert_eq!(second.join().unwrap().unwrap(), 200);
}

/// This build's window, which agrees on the release plans version.
const THIS_BUILD: Versions = ::storage::protocol::VERSIONS;
