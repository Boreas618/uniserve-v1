//! Multi-rank worker group, route, and buffer-pool queue-pair tests.

use super::*;
use platform::Background;

/// The buffer pool's end of a queue pair of `registers` registers, and the engine's mapping of
/// it that a group's sequences write the `completed` word into.
fn queue_pair(registers: usize) -> (QueuePair, QueuePair) {
    let pool = QueuePair::create(64, registers).unwrap();
    let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
    (pool, engine)
}

/// The runners of `ranks` ranks of a group, one each, serving `Decode` and named after their
/// rank, with the generation they serve.
fn ranks(ranks: usize, log: &Log) -> (Vec<LoggingRunner>, Arc<Generation>) {
    const NAMES: [&str; 3] = ["rank-0", "rank-1", "rank-2"];
    let kernels = serving();

    let runners = NAMES[..ranks]
        .iter()
        .map(|name| LoggingRunner::new(name, "decode", Arc::clone(&kernels), log))
        .collect();
    (runners, kernels)
}

/// A group of this node's workers of `GROUP`, one per runner given, each mapping the device
/// and host regions, whose `completed` word is held by `registers`. Returns the route, the
/// workers and the group's sequences.
fn group(
    background: &Background,
    ranks: (Vec<LoggingRunner>, Arc<Generation>),
    registers: Vec<(QueuePair, usize)>,
) -> (Route, Vec<Arc<Worker>>, Arc<Watermark>) {
    let regions = vec![vec![DEVICE, HOST]; ranks.0.len()];
    mapping(background, ranks, registers, &regions)
}

/// As [`group`], with rank `i` mapping `regions[i]`.
fn mapping(
    background: &Background,
    (runners, kernels): (Vec<LoggingRunner>, Arc<Generation>),
    registers: Vec<(QueuePair, usize)>,
    regions: &[Vec<u8>],
) -> (Route, Vec<Arc<Worker>>, Arc<Watermark>) {
    let watermark = Watermark::new(GROUP, runners.len(), registers);
    let workers: Vec<Arc<Worker>> = runners
        .into_iter()
        .zip(regions)
        .enumerate()
        .map(|(rank, (runner, regions))| {
            Arc::new(spawn(
                background,
                vec![Box::new(runner)],
                &kernels,
                &watermark,
                rank,
                regions,
            ))
        })
        .collect();

    let route = Route::new(vec![Arc::clone(&watermark)], workers.clone(), Vec::new()).unwrap();
    (route, workers, watermark)
}

/// Maps `completion`, the response to `request` numbered `id`, into every rank of `GROUP` under
/// `slot`, and waits for it.
fn map(route: &Route, slot: u32, id: u64, request: Request, completion: Completion) {
    returned_by(
        &route
            .map(
                GROUP,
                vec![crate::scheduler::Mapping {
                    slot,
                    id: runtime::RequestId(id),
                    request: Some(request),
                    completion,
                }],
            )
            .unwrap(),
    );
}

/// Attaches owner 1 in slot 2 and gives it blocks at positions 0 and 1 of class 0, on every
/// rank of `route`'s group.
fn attach_and_allocate(route: &Route) {
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GROUP,
    };
    map(route, 2, 1, attach, Completion::Attached { slot: 2 });

    let (grow, place) = placed(0, &[(DEVICE, 7, 1), (DEVICE, 9, 1)]);
    map(route, 2, 2, grow, place);
}

/// As [`attach_and_allocate`], with both completions handed in one call: the `Attached` that
/// gives slot 2, then the `Place` that enters the owner's blocks under it.
fn attach_and_allocate_in_one_call(route: &Route) {
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GROUP,
    };
    let (grow, place) = placed(0, &[(DEVICE, 7, 1), (DEVICE, 9, 1)]);
    returned_by(
        &route
            .map(
                GROUP,
                vec![
                    crate::scheduler::Mapping {
                        slot: 2,
                        id: runtime::RequestId(1),
                        request: Some(attach),
                        completion: Completion::Attached { slot: 2 },
                    },
                    crate::scheduler::Mapping {
                        slot: 2,
                        id: runtime::RequestId(2),
                        request: Some(grow),
                        completion: place,
                    },
                ],
            )
            .unwrap(),
    );
}

/// Completions mapped in one call are applied in the call's order, each as the group's next
/// table job: the `Attached` that gives the slot comes before the `Place` that enters blocks
/// under it, and a batch submitted after the call sees the blocks on every rank.
#[test]
fn completions_mapped_in_one_call_are_applied_in_order_and_seen_by_a_later_batch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(2, &log), Vec::new());

        attach_and_allocate_in_one_call(&route);
        output_of(&route.submit(reading(1, 2)).unwrap());

        let mut executed = entries(&log);
        executed.sort();
        let seen = "execute 1 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]";
        assert_eq!(
            executed,
            [format!("rank-0: {seen}"), format!("rank-1: {seen}")]
        );
    })
}

#[test]
fn a_completion_mapped_before_a_batch_is_seen_by_the_batch_on_every_rank() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(2, &log), Vec::new());

        // The map is a job: a batch submitted after it sees its entries, on each rank.
        attach_and_allocate(&route);
        output_of(&route.submit(reading(1, 2)).unwrap());

        let mut executed = entries(&log);
        executed.sort();
        let seen = "execute 1 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]";
        assert_eq!(
            executed,
            [format!("rank-0: {seen}"), format!("rank-1: {seen}")]
        );

        // A pair the tables refuse fails the map, and gives no rank anything: an owner given a
        // block at a position it holds.
        let (again, place) = placed(1, &[(DEVICE, 11, 1)]);
        let refused = route
            .map(
                GROUP,
                vec![crate::scheduler::Mapping {
                    slot: 2,
                    id: runtime::RequestId(3),
                    request: Some(again),
                    completion: place,
                }],
            )
            .unwrap();
        assert!(failure_of(&refused).contains("holds an entry"));

        output_of(&route.submit(reading(2, 2)).unwrap());
        assert!(
            entries(&log)
                .last()
                .unwrap()
                .ends_with("reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]")
        );

        // A group nothing here serves is refused by name.
        let stray = route.map(
            GroupId(9),
            vec![crate::scheduler::Mapping {
                slot: 2,
                id: runtime::RequestId(4),
                request: Some(Request::List),
                completion: Completion::Done,
            }],
        );
        assert!(stray.unwrap_err().to_string().contains("worker group 9"));
    })
}

/// A write of the tables that fails fails its batch and takes no change from the tables: the
/// next batch writes every change the failed one did not, before it reads the tables.
#[test]
fn changes_a_failed_write_did_not_write_are_written_by_the_next_batch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (mut runners, kernels) = ranks(1, &log);
        runners[0].writes = Some(1);
        let (route, _, _) = group(background, (runners, kernels), Vec::new());
        attach_and_allocate(&route);

        assert!(failure_of(&route.submit(reading(1, 2)).unwrap()).contains("refuses the write"));
        output_of(&route.submit(reading(2, 2)).unwrap());

        let positions = "[(2, 0, Some((0, 7, 1))), (2, 1, Some((0, 9, 1)))]";
        assert_eq!(
            entries(&log),
            [
                format!("rank-0: refuse writing {positions}"),
                format!("rank-0: write {positions}"),
                "rank-0: execute 2 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, \
                 1))]"
                    .to_owned(),
            ]
        );
    })
}

/// A quiescing control operation (such as releasing KV cache segments on sleep or shrink) must
/// flush pending table-clearing changes to the device tables before settling and running, so no
/// GPU table entry keeps naming a unit that is about to be unmapped.
#[test]
fn a_quiescing_control_operation_flushes_pending_table_clears_before_running() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (mut runners, kernels) = ranks(1, &log);
        runners[0].writes = Some(0);
        let (route, workers, _) = group(background, (runners, kernels), Vec::new());
        attach_and_allocate(&route);

        output_of(&route.submit(reading(1, 2)).unwrap());
        let detach = Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        };
        returned_by(&route.stamp(GROUP, vec![detach]).unwrap());

        let control_log = Arc::clone(&log);
        output_of(
            &workers[0]
                .fence(
                    "detaching the cache's segments",
                    Box::new(move |_, _| {
                        control_log
                            .lock()
                            .unwrap()
                            .push("control: detach_release".to_owned());
                        Ok(())
                    }),
                )
                .unwrap(),
        );

        let cleared = "rank-0: write [(2, 0, None), (2, 1, None)]";
        let recorded = entries(&log);
        let clear_pos = recorded.iter().position(|entry| entry == cleared);
        let control_pos = recorded
            .iter()
            .position(|entry| entry == "control: detach_release");
        assert!(
            clear_pos.is_some() && clear_pos < control_pos,
            "expected pending clearing table writes before quiescing control op; got {recorded:?}"
        );
    })
}

/// `Worker::host` runs between jobs with zero table flushes, while `Worker::fence` flushes
/// pending table clears ahead of the callback and hands the `Event<Pending>` fence out for
/// off-worker awaiting so subsequent online batches execute immediately before the fence is
/// awaited.
#[test]
fn host_control_skips_table_writes_and_fence_control_hands_pending_fence_off_worker() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (mut runners, kernels) = ranks(1, &log);
        runners[0].writes = Some(0);
        let (route, workers, _) = group(background, (runners, kernels), Vec::new());
        attach_and_allocate(&route);

        output_of(&route.submit(reading(1, 2)).unwrap());
        let detach = Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        };
        returned_by(&route.stamp(GROUP, vec![detach]).unwrap());

        // `Worker::host` must not flush the pending detach clears.
        let host_log = Arc::clone(&log);
        output_of(
            &workers[0]
                .host(
                    "host-only template read",
                    Box::new(move |_| {
                        host_log.lock().unwrap().push("control: host".to_owned());
                        Ok(())
                    }),
                )
                .unwrap(),
        );
        let cleared = "rank-0: write [(2, 0, None), (2, 1, None)]";
        let before_fence = entries(&log);
        assert!(before_fence.iter().any(|e| e == "control: host"));
        assert!(
            !before_fence.iter().any(|e| e == cleared),
            "host control must not flush pending device tables: {before_fence:?}"
        );

        // `Worker::fence` flushes pending clears, hands the fence out, and lets the next online
        // batch run immediately before the caller awaits `fence.wait()` off-worker.
        let (fence_tx, fence_rx) = crossbeam_channel::bounded(1);
        let fence_log = Arc::clone(&log);
        output_of(
            &workers[0]
                .fence(
                    "non-blocking segment detach fence",
                    Box::new(move |fence, _| {
                        fence_log.lock().unwrap().push("control: fence".to_owned());
                        let _ = fence_tx.send(fence);
                        Ok(())
                    }),
                )
                .unwrap(),
        );
        let fence = fence_rx
            .recv_timeout(LONG)
            .expect("fence callback must hand out pending fence");

        output_of(&route.submit(batch(2, "decode", 1)).unwrap());

        let recorded = entries(&log);
        let clear_pos = recorded
            .iter()
            .position(|e| e == cleared)
            .expect("fence control must flush pending table clears ahead of callback");
        let fence_pos = recorded
            .iter()
            .position(|e| e == "control: fence")
            .expect("fence callback must run");
        let exec_pos = recorded
            .iter()
            .position(|e| e.starts_with("rank-0: execute 2"))
            .expect("subsequent online batch must execute before off-worker fence wait");
        assert!(
            clear_pos < fence_pos && fence_pos < exec_pos,
            "expected clear < fence < execute, got {recorded:?}"
        );

        fence.wait().expect("off-worker fence wait succeeds");
    })
}

#[test]
fn a_stamped_release_removes_its_entries_and_carries_the_last_batch_launched_before_it() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, workers, _) = group(background, ranks(2, &log), Vec::new());
        attach_and_allocate(&route);

        let release = |at| Request::Release {
            owner: OwnerId(1),
            class: 0,
            at,
            count: 1,
            after: Vec::new(),
        };
        let stamped = |at, sequence| Request::Release {
            owner: OwnerId(1),
            class: 0,
            at,
            count: 1,
            after: vec![(GROUP, sequence)],
        };

        // Before any batch, nothing a batch addresses can hold the entry: the stamp is 0.
        let (_, requests) = returned_by(&route.stamp(GROUP, vec![release(0)]).unwrap());
        assert_eq!(requests, [stamped(0, 0)]);

        // A stamp is the number of the last batch each rank launched when it applied the request:
        // the batch queued ahead of it on every rank, which has not run yet when it is submitted.
        let (first, held) = hold(&workers[0]);
        let (second, also_held) = hold(&workers[1]);
        let ahead = route.submit(reading(1, 2)).unwrap();
        let stamping = route.stamp(GROUP, vec![release(1)]).unwrap();
        assert!(stamping.status().is_none());
        drop((first, second));
        output_of(&held);
        output_of(&also_held);

        output_of(&ahead);
        let (_, requests) = returned_by(&stamping);
        assert_eq!(requests, [stamped(1, 1)]);

        // The entries left every rank's tables before the stamp was returned: the next batch reads
        // none, and the batch before the stamp read both.
        output_of(&route.submit(reading(2, 2)).unwrap());
        let read: Vec<String> = entries(&log)
            .into_iter()
            .filter(|line| line.starts_with("rank-0"))
            .collect();
        assert_eq!(
            read,
            [
                "rank-0: execute 1 at generation 1 reading slot 2 at [(1, (0, 9, 1))]",
                "rank-0: execute 2 at generation 1 reading slot 2 at []",
            ]
        );

        // Only a request the workers stamp is taken, and none is applied when one is refused.
        let attach = Request::Attach {
            owner: OwnerId(2),
            group: GROUP,
        };
        assert!(route.stamp(GROUP, vec![release(5), attach]).is_err());
    })
}

#[test]
fn completed_is_the_smallest_ended_sequence_over_the_ranks_and_passes_no_batch_running() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (pool, engine) = queue_pair(4);
        let (entered, in_flight) = crossbeam_channel::bounded(1);
        let (release, released) = crossbeam_channel::bounded::<()>(1);
        let (mut runners, kernels) = ranks(2, &log);
        runners[1].held = Some((vec![2], entered, released));
        let (route, workers, sequences) = group(background, (runners, kernels), vec![(engine, 2)]);
        let word = || pool.register(2).load(Ordering::Acquire);
        assert_eq!(word(), 0);

        output_of(&route.submit(reading(1, 2)).unwrap());
        assert_eq!(word(), 1);

        // Rank 1 is inside batch 2, which rank 0 has ended: the group's word stays at 1 even after
        // rank 0 has finished both batch 2 and batch 3.
        let second = route.submit(reading(2, 2)).unwrap();
        assert_eq!(in_flight.recv_timeout(LONG), Ok(2));
        let third = route.submit(reading(3, 2)).unwrap();
        output_of(
            &workers[0]
                .control("fence", Box::new(|_, _, _| Ok(())))
                .unwrap(),
        );
        assert_eq!(word(), 1, "completed passed a batch that has not ended");
        assert_eq!(sequences.completed(), 1);

        // Once every rank ended the batches, the word covers them, before their outputs are read.
        drop(release);
        let (second, third) = (second.wait(), third.wait());
        assert!(matches!(second, Status::Success(_)) && matches!(third, Status::Success(_)));
        assert_eq!(word(), 3);
        assert_eq!(sequences.completed(), 3);
    })
}

#[test]
fn a_copy_runs_once_with_the_next_batch_and_its_finish_carries_that_batch_s_stamp() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(2, &log), Vec::new());
        attach_and_allocate(&route);
        output_of(&route.submit(reading(1, 2)).unwrap());

        // A store of the block at position 0 to the host, which every rank runs.
        let store = Request::Store {
            group: GROUP,
            keys: vec![storage::Key([4; 32])],
            tier: Medium::Host,
            reservation: None,
        };
        let copy = Completion::Copy {
            group: GROUP,
            keys: vec![storage::Key([4; 32])],
            from: vec![page((DEVICE, 7, 1))],
            to: vec![page((HOST, 3, 1))],
            encodings: None,
            parts: Vec::new(),
        };
        map(&route, 0, 10, store, copy);

        // The next batch, number 2, starts it on each rank and returns its start.
        let (_, starts) = returned_by(&route.submit(reading(2, 2)).unwrap());
        assert_eq!(starts, started(&[(10, true)]));

        // The batch after it runs no copy and returns no start.
        let (_, requests) = returned_by(&route.submit(reading(3, 2)).unwrap());
        assert!(requests.is_empty());

        // The copy's `Finish`, once it ended on every rank, carries the stamp of the batch it
        // started with, whatever batch ran since.
        let finish = Request::Finish {
            copy: runtime::RequestId(10),
            ok: true,
            after: vec![(GROUP, 2)],
        };
        assert_eq!(ended(&route, starts), [finish]);

        let copies: Vec<String> = entries(&log)
            .into_iter()
            .filter(|line| line.contains("copy"))
            .collect();
        assert_eq!(copies.len(), 2, "{copies:?}");
        for rank in ["rank-0", "rank-1"] {
            assert!(
                copies.contains(&format!("{rank}: copy [(10, [((0, 7, 1), (1, 3, 1))])]")),
                "{copies:?}"
            );
        }
    })
}

#[test]
fn a_copy_given_up_before_a_batch_started_it_never_runs_and_returns_no_finish() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(2, &log), Vec::new());
        attach_and_allocate(&route);

        // A load into position 2, given up before any batch took it.
        let load = Request::Load {
            owner: OwnerId(1),
            class: 0,
            at: 2,
            keys: vec![storage::Key([5; 32])],
        };
        let copy = Completion::Copy {
            group: GROUP,
            keys: vec![storage::Key([5; 32])],
            from: vec![page((HOST, 0, 1))],
            to: vec![page((DEVICE, 12, 1))],
            encodings: None,
            parts: Vec::new(),
        };
        map(&route, 2, 20, load, copy);

        let give_up = Request::Finish {
            copy: runtime::RequestId(20),
            ok: false,
            after: Vec::new(),
        };
        let (_, requests) = returned_by(&route.stamp(GROUP, vec![give_up]).unwrap());
        let stamped = Request::Finish {
            copy: runtime::RequestId(20),
            ok: false,
            after: vec![(GROUP, 0)],
        };
        assert_eq!(requests, [stamped]);

        // No batch runs it, none returns a `Finish` for it, and its position stays empty.
        for id in 1..=2 {
            let (_, requests) = returned_by(&route.submit(reading(id, 2)).unwrap());
            assert!(requests.is_empty());
        }
        let log = entries(&log);
        assert!(log.iter().all(|line| !line.contains("copy")), "{log:?}");
        assert!(
            log.last()
                .unwrap()
                .ends_with("reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]")
        );
    })
}

/// Maps, on every rank of `route`'s group, the `Copy` that responds to request `id`: a store to the
/// host of one block of `units` units in region `from`.
fn store(route: &Route, id: u64, from: u8, units: u32) {
    let key = storage::Key([id as u8; 32]);
    let first = 16 * id as u32;

    let store = Request::Store {
        group: GROUP,
        keys: vec![key],
        tier: Medium::Host,
        reservation: None,
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: vec![key],
        from: vec![page((from, first, units))],
        to: vec![page((HOST, first, units))],
        encodings: None,
        parts: Vec::new(),
    };
    map(route, 0, id, store, copy);
}

/// The starts of `copies` a batch returns: each copy's `Finish`, `ok` when its runner issued it,
/// neither applied nor stamped.
fn started(copies: &[(u64, bool)]) -> Vec<Request> {
    copies
        .iter()
        .map(|&(copy, ok)| Request::Finish {
            copy: runtime::RequestId(copy),
            ok,
            after: Vec::new(),
        })
        .collect()
}

/// What `route`'s group returns for `starts`, the starts of copies a batch returned, handed back
/// to it as a stamp as the executor hands them: each copy's `Finish`, once it ended on every rank.
fn ended(route: &Route, starts: Vec<Request>) -> Vec<Request> {
    returned_by(&route.stamp(GROUP, starts).unwrap()).1
}

/// The `Finish` that reports each of `copies` run, stamped with the batch numbered `sequence`.
fn finished(copies: &[u64], sequence: u64) -> Vec<Request> {
    copies
        .iter()
        .map(|&copy| Request::Finish {
            copy: runtime::RequestId(copy),
            ok: true,
            after: vec![(GROUP, sequence)],
        })
        .collect()
}

/// The copies `rank` was passed, call by call, with the runs it ran of each.
fn copied(log: &Log, rank: &str) -> Vec<String> {
    entries(log)
        .into_iter()
        .filter_map(|line| {
            line.strip_prefix(&format!("{rank}: copy "))
                .map(str::to_owned)
        })
        .collect()
}

#[test]
fn a_batch_starts_every_queued_copy_in_their_order_whatever_their_bytes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(1, &log), Vec::new());

        // Copies of 2, 2, 1, 5 and 1 units, more than the batches' copy budget of 3 units, which
        // bounds the moves a batch carries and no copy.
        for (id, units) in [(10, 2), (11, 2), (12, 1), (13, 5), (14, 1)] {
            store(&route, id, DEVICE, units);
        }

        // The next batch starts them all, in the order they were queued; the batch after it none.
        let (_, starts) = returned_by(&route.submit(reading(1, 2)).unwrap());
        let all = [10, 11, 12, 13, 14];
        assert_eq!(starts, started(&all.map(|copy| (copy, true))));
        let (_, requests) = returned_by(&route.submit(reading(2, 2)).unwrap());
        assert!(requests.is_empty());
        assert_eq!(ended(&route, starts), finished(&all, 1));

        assert_eq!(
            copied(&log, "rank-0"),
            [
                "[(10, [((0, 160, 2), (1, 160, 2))]), (11, [((0, 176, 2), (1, 176, 2))]), \
                 (12, [((0, 192, 1), (1, 192, 1))]), (13, [((0, 208, 5), (1, 208, 5))]), \
                 (14, [((0, 224, 1), (1, 224, 1))])]",
            ]
        );
    })
}

#[test]
fn a_batch_s_output_does_not_wait_for_its_copies_and_their_finish_does() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (mut runners, kernels) = ranks(1, &log);
        let gate = CopyGate::default();
        runners[0].copy_gate = Some(gate.clone());
        let (route, _, _) = group(background, (runners, kernels), Vec::new());
        let _opens = gate.opens_on_drop();

        // A store of a long request's blocks to the host, which the device runs until the test
        // opens the gate.
        store(&route, 10, DEVICE, 5);

        // The batch it starts with, and the batch after it, return their outputs while the copy
        // still runs: neither waits for it.
        let (output, starts) = returned_by(&route.submit(reading(1, 2)).unwrap());
        assert_eq!(output.calls.len(), 1);
        assert_eq!(starts, started(&[(10, true)]));

        // The copy's `Finish` waits for the copy: the stamp of its start is applied once the
        // batch behind it, which reads the tables behind that stamp, has run, and stays open.
        let finish = route.stamp(GROUP, starts).unwrap();
        let (output, requests) = returned_by(&route.submit(reading(2, 2)).unwrap());
        assert_eq!(output.calls.len(), 1);
        assert!(requests.is_empty());
        assert!(
            finish.status().is_none(),
            "the copy's `Finish` came before its end"
        );

        // Once the device ran the copy, its `Finish` returns, stamped with the batch it started
        // with.
        gate.open();
        assert_eq!(returned_by(&finish).1, finished(&[10], 1));
    })
}

#[test]
fn every_rank_starts_the_same_copies_with_a_batch_whatever_runs_it_maps() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let regions = [
            vec![DEVICE, HOST, PRODUCTS[0]],
            vec![DEVICE, HOST, PRODUCTS[1]],
        ];
        let (route, _, _) = mapping(background, ranks(2, &log), Vec::new(), &regions);

        // A store of two units from rank 0's product buffer, which rank 1 has no part in, then a
        // store of two units every rank runs.
        store(&route, 10, PRODUCTS[0], 2);
        store(&route, 11, DEVICE, 2);

        // The batch's starts and the copies' `Finish`es are joined over the ranks, which fails
        // unless both started the same copies with it.
        let (_, starts) = returned_by(&route.submit(reading(1, 2)).unwrap());
        assert_eq!(starts, started(&[(10, true), (11, true)]));
        assert_eq!(ended(&route, starts), finished(&[10, 11], 1));

        assert_eq!(
            copied(&log, "rank-0"),
            ["[(10, [((2, 160, 2), (1, 160, 2))]), (11, [((0, 176, 2), (1, 176, 2))])]"]
        );
        // Rank 1 holds no run of the first copy, which asks nothing of it.
        assert_eq!(
            copied(&log, "rank-1"),
            ["[(11, [((0, 176, 2), (1, 176, 2))])]"]
        );
    })
}

/// The one rank of `GROUP` as a text rank holds it: a causal runner serving `Decode` over the KV
/// units and their host pool, and a vision runner serving `VisionEncode` over the product buffer
/// alone, in that order, with tables that map all three regions.
fn text_rank(background: &Background, log: &Log) -> Route {
    let kernels = serving();
    let mut causal = LoggingRunner::new("causal", "decode", Arc::clone(&kernels), log);
    causal.regions = vec![DEVICE, HOST];
    let mut vision = LoggingRunner::new("vision", "encode_image", Arc::clone(&kernels), log);
    vision.regions = vec![PRODUCTS[0]];

    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let worker = spawn(
        background,
        vec![Box::new(causal), Box::new(vision)],
        &kernels,
        &watermark,
        0,
        &[DEVICE, HOST, PRODUCTS[0]],
    );
    Route::new(vec![watermark], vec![Arc::new(worker)], Vec::new()).unwrap()
}

/// The `Finish` of `copy`, `ok` as stated, stamped with the batch numbered `sequence`.
fn finish(copy: u64, ok: bool, sequence: u64) -> Request {
    Request::Finish {
        copy: runtime::RequestId(copy),
        ok,
        after: vec![(GROUP, sequence)],
    }
}

#[test]
fn a_kv_copy_that_starts_with_a_vision_encode_is_run_by_the_causal_runner() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let route = text_rank(background, &log);

        // A store of a KV block to the host, and the vision encode it starts with.
        store(&route, 10, DEVICE, 1);
        let (_, starts) = returned_by(&route.submit(batch(1, "encode_image", 1)).unwrap());
        assert_eq!(starts, started(&[(10, true)]));
        assert_eq!(ended(&route, starts), [finish(10, true, 1)]);

        // The causal runner issued the copy beside the vision encode.
        assert_eq!(
            entries(&log),
            [
                "causal: copy [(10, [((0, 160, 1), (1, 160, 1))])]",
                "vision: execute 1 at generation 1",
            ]
        );
    })
}

#[test]
fn a_copy_no_runner_maps_fails_and_the_copies_beside_it_run() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let route = text_rank(background, &log);

        // A store from the product buffer to the KV host pool, whose two regions no runner maps
        // together, queued ahead of a store of a KV block.
        store(&route, 10, PRODUCTS[0], 1);
        store(&route, 11, DEVICE, 1);
        let (_, starts) = returned_by(&route.submit(batch(1, "decode", 1)).unwrap());
        assert_eq!(starts, started(&[(10, false), (11, true)]));
        assert_eq!(
            ended(&route, starts),
            [finish(10, false, 1), finish(11, true, 1)]
        );

        // No runner was passed the first, and the batch's own runner ran the second.
        assert_eq!(
            entries(&log),
            [
                "causal: copy [(11, [((0, 176, 1), (1, 176, 1))])]",
                "causal: execute 1 at generation 1",
            ]
        );

        // The failed copy was started once: no later batch starts it.
        let (_, requests) = returned_by(&route.submit(batch(2, "encode_image", 1)).unwrap());
        assert!(requests.is_empty());
    })
}

#[test]
fn a_batch_a_rank_runs_alone_is_passed_by_the_others_and_ends_on_every_rank() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (pool, engine) = queue_pair(1);
        let (route, _, sequences) = group(background, ranks(3, &log), vec![(engine, 0)]);

        // A video decode round named for rank 1 of three.
        let mut alone = batch(1, "decode", 1);
        alone.media = vec![MediaRow {
            request: RequestId(1),
            slot: 1,
            conditioning: Vec::new(),
            media: Vec::new(),
            step: 0,
            steps: 1,
            seed: 0,
            width: 832,
            height: 480,
            frames: 25,
            rounds: 1,
            unit: 0,
            rank: Some(1),
            results: Vec::new(),
            reads: 0,
            record: None,
            call: 0,
            calls: 0,
        }];
        let output = output_of(&route.submit(alone.clone()).unwrap());
        assert_eq!(output.calls[0].tokens, [1]);
        assert_eq!(entries(&log), ["rank-1: execute 1 at generation 1"]);

        // Every rank took its number, so the group's word covers it.
        assert_eq!(sequences.completed(), 1);
        assert_eq!(pool.register(0).load(Ordering::Acquire), 1);

        // A rank that is not this node's is refused before any rank takes a number.
        alone.media[0].rank = Some(3);
        assert!(route.submit(alone).is_err());
        output_of(&route.submit(batch(2, "decode", 1)).unwrap());
        assert_eq!(sequences.completed(), 2);
    })
}

#[test]
fn a_joined_submission_fails_with_the_rank_that_failed() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(2, &log), Vec::new());

        // Both ranks refuse the batch; the group's submission is the failure.
        let submission = route.submit(batch(REFUSED, "decode", 2)).unwrap();
        let refused = failure_of(&submission);
        assert!(
            refused.contains("the runner refuses this batch"),
            "{refused}"
        );

        // A function no rank of the group serves is refused by name, and takes no number.
        let refused = route.submit(batch(4, UNSERVED, 2)).unwrap_err().to_string();
        assert!(
            refused.contains("denoise") && refused.contains("[\"decode\", \"decode\"]"),
            "{refused}"
        );
    })
}

#[test]
fn a_batch_that_fails_returns_the_starts_of_its_copies_which_run_on() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (pool, engine) = queue_pair(1);
        let (route, _, sequences) = group(background, ranks(2, &log), vec![(engine, 0)]);

        // A store every rank starts with the batch the runners refuse, the group's number 1.
        store(&route, 10, DEVICE, 1);
        let submission = route.submit(batch(REFUSED, "decode", 2)).unwrap();
        let Some(Status::Failed(fault)) = submission.wait_timeout(LONG) else {
            panic!("the refused batch fails");
        };
        assert!(
            fault.to_string().contains("the runner refuses this batch"),
            "{fault}"
        );

        // The failure carries the copy's start, and it was posted once every rank had ended the
        // batch: the group's word covers it.
        let starts = fault
            .downcast_ref::<Error>()
            .map(|error| error.finished().to_vec());
        assert_eq!(starts, Some(started(&[(10, true)])));
        assert_eq!(sequences.completed(), 1);
        assert_eq!(pool.register(0).load(Ordering::Acquire), 1);

        // The copy ran on: its `Finish` reports it run, stamped with the failed batch, and no later
        // batch starts it again.
        assert_eq!(ended(&route, starts.unwrap()), finished(&[10], 1));
        let (_, requests) = returned_by(&route.submit(reading(2, 2)).unwrap());
        assert!(requests.is_empty());
        assert_eq!(
            copied(&log, "rank-0"),
            ["[(10, [((0, 160, 1), (1, 160, 1))])]"]
        );

        // A failed batch that started no copy carries none.
        let submission = route.submit(batch(REFUSED, "decode", 2)).unwrap();
        let Some(Status::Failed(fault)) = submission.wait_timeout(LONG) else {
            panic!("the refused batch fails");
        };
        assert_eq!(
            fault.downcast_ref::<Error>().map(Error::finished),
            Some(&[][..])
        );
    })
}

/// A batch numbered `id` of group `GROUP` with no rows: what a step sends a group whose worker
/// holds copies no batch started when it formed no other batch for the group.
fn rowless(id: u64) -> ScheduleOutput {
    ScheduleOutput {
        requests: Vec::new(),
        ..batch(id, "decode", 0)
    }
}

#[test]
fn a_batch_with_no_rows_takes_its_number_runs_the_copies_and_no_forward() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (pool, engine) = queue_pair(1);
        let (route, workers, sequences) = group(background, ranks(2, &log), vec![(engine, 0)]);

        // A copy queued before each batch with no rows: each batch starts the one queued before it.
        for (sequence, copy) in [(1, 10), (2, 11)] {
            store(&route, copy, DEVICE, 2);
            let (output, starts) = returned_by(&route.submit(rowless(sequence)).unwrap());
            assert!(output.calls.is_empty(), "batch {sequence}");
            assert_eq!(starts, started(&[(copy, true)]), "batch {sequence}");
            assert_eq!(sequences.completed(), sequence);
            assert_eq!(ended(&route, starts), finished(&[copy], sequence));
        }
        assert_eq!(pool.register(0).load(Ordering::Acquire), 2);
        assert_eq!(
            copied(&log, "rank-1"),
            [
                "[(10, [((0, 160, 2), (1, 160, 2))])]",
                "[(11, [((0, 176, 2), (1, 176, 2))])]",
            ]
        );

        // No forward ran: the workers spent no time in one.
        for worker in &workers {
            assert_eq!(worker.counters().1, 0);
        }

        // With nothing queued, a batch with no rows still takes its number and returns no `Finish`.
        let (output, requests) = returned_by(&route.submit(rowless(3)).unwrap());
        assert!(output.calls.is_empty() && requests.is_empty());
        assert_eq!(sequences.completed(), 3);
    })
}

#[test]
fn a_group_s_ranks_on_another_host_take_its_jobs_and_state_what_they_ended() {
    let log = Log::default();
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();

    // The peer: an engine process holding the group's one rank, serving the scheduler node's
    // jobs until the test closes the link. Its rank's kernels are made here, before any bounded
    // wait: making them builds the tree's built-in packages on a process's first use
    // (`registry::tree_builtins`), a cargo build that may take longer than a wait's bound when
    // the build is cold or another process holds the build's lock.
    let (release, released) = crossbeam_channel::bounded::<()>(1);
    let peer = {
        let peer_ranks = ranks(1, &log);

        platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                let channel = register(&address, 0, 7, LONG).unwrap();
                let (ranks, _, _) = group(background, peer_ranks, Vec::new());
                let liveness = Liveness::new(Arc::new(|| {}));
                // This test's scheduler node runs no operation of the data plane.
                let upstream = Upstream::serve_jobs(channel, Arc::new(ranks), liveness).unwrap();

                let _ = released.recv();
                upstream.close();
            },
        )
        .unwrap()
    };

    // The scheduler node: it holds no rank of the group, only the link to the peer, whose
    // ended sequence its register holds.
    let (rank, channel) = accept(&listener, 1, 7, LONG).unwrap().pop().unwrap();
    let liveness = Liveness::new(Arc::new(|| {}));
    let remote = Remote::spawn(rank, channel, Arc::clone(&liveness)).unwrap();
    let (pool, engine) = queue_pair(1);
    let watermark = Watermark::new(GROUP, 1, vec![(engine, 0)]);
    let node = Route::new(
        vec![Arc::clone(&watermark)],
        Vec::new(),
        vec![(vec![GROUP], Arc::clone(&remote))],
    )
    .unwrap();

    // The completions, handed in one call and so in one frame, and the batch reach the peer's
    // rank in order, and the batch's output and the peer's ended sequence come back.
    attach_and_allocate_in_one_call(&node);
    let output = output_of(&node.submit(reading(1, 2)).unwrap());
    assert_eq!(output.calls[0].tokens, [1]);
    assert_eq!(
        entries(&log),
        ["rank-0: execute 1 at generation 1 reading slot 2 at [(0, (0, 7, 1)), (1, (0, 9, 1))]"]
    );
    assert_eq!(pool.register(0).load(Ordering::Acquire), 1);

    // A stamp is the peer's.
    let release_entry = Request::Release {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        count: 1,
        after: Vec::new(),
    };
    let (_, requests) = returned_by(&node.stamp(GROUP, vec![release_entry]).unwrap());
    assert_eq!(
        requests,
        [Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            count: 1,
            after: vec![(GROUP, 1)],
        }]
    );

    // A batch the peer's ranks refuse fails the scheduler's submission with the peer's reason.
    let refused = failure_of(&node.submit(batch(REFUSED, "decode", 2)).unwrap());
    assert!(
        refused.contains("the runner refuses this batch"),
        "{refused}"
    );

    // A batch of a phase the peer's ranks do not serve, which the group's ranks of another
    // process would, takes its number there and responds to no call.
    let passed = output_of(&node.submit(batch(3, UNSERVED, 2)).unwrap());
    assert!(passed.calls.is_empty());

    // A close the scheduler node asked for is not the loss of its peer.
    remote.close();
    drop(release);
    peer.join().unwrap();
    assert_eq!(liveness.lost(), None);
}

#[test]
fn passing_rank_waits_for_single_rank_batch_before_collective_but_not_for_another_alone_batch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let kernels = serving();

        let (entered_tx, entered_rx) = crossbeam_channel::unbounded();
        let (release_tx, release_rx) = crossbeam_channel::unbounded();

        let mut rank0 = LoggingRunner::new("rank-0", "decode", Arc::clone(&kernels), &log);
        rank0.held = Some((vec![1, 3], entered_tx, release_rx));
        let rank1 = LoggingRunner::new("rank-1", "decode", Arc::clone(&kernels), &log);

        let (route, workers, sequences) =
            group(background, (vec![rank0, rank1], kernels), Vec::new());

        let alone_on = |id: u64, rank: u32| {
            let mut b = batch(id, "decode", 1);
            b.media = vec![MediaRow {
                request: RequestId(id),
                slot: 1,
                conditioning: Vec::new(),
                media: Vec::new(),
                step: 0,
                steps: 1,
                seed: 0,
                width: 64,
                height: 64,
                frames: 1,
                rounds: 1,
                unit: 0,
                rank: Some(rank),
                results: Vec::new(),
                reads: 0,
                record: None,
                call: 0,
                calls: 0,
            }];
            b
        };

        // 1. Batch 1 runs alone on rank 0 (held); batch 2 is collective. Rank 1 must pass batch 1
        //    without launching collective batch 2 until rank 0 completes batch 1.
        let sub1 = route.submit(alone_on(1, 0)).unwrap();
        let sub2 = route.submit(batch(2, "decode", 1)).unwrap();

        assert_eq!(entered_rx.recv_timeout(LONG).unwrap(), 1);
        std::thread::sleep(Duration::from_millis(40));
        assert!(
            !entries(&log)
                .iter()
                .any(|line| line.starts_with("rank-1: execute 2")),
            "rank 1 entered collective batch 2 while rank 0 was still running single-rank batch 1: {:?}",
            entries(&log)
        );

        // 2. Release batch 1; both batch 1 and collective batch 2 now complete cleanly.
        release_tx.send(()).unwrap();
        let _ = output_of(&sub1);
        let _ = output_of(&sub2);
        assert_eq!(sequences.completed(), 2);

        // 3. Two consecutive single-rank batches on DIFFERENT ranks (`3` on rank 0, `4` on rank 1)
        //    do NOT serialize: rank 1 executes batch 4 while rank 0 is still holding batch 3.
        let sub3 = route.submit(alone_on(3, 0)).unwrap();
        let sub4 = route.submit(alone_on(4, 1)).unwrap();
        assert_eq!(entered_rx.recv_timeout(LONG).unwrap(), 3);
        output_of(
            &workers[1]
                .control("fence", Box::new(|_, _, _| Ok(())))
                .unwrap(),
        );
        assert!(
            entries(&log)
                .iter()
                .any(|line| line.starts_with("rank-1: execute 4")),
            "rank 1 should run its own single-rank batch 4 concurrently with rank 0's batch 3: {:?}",
            entries(&log)
        );
        drop(release_tx);
        let _ = output_of(&sub3);
        let _ = output_of(&sub4);
        assert_eq!(sequences.completed(), 4);
    })
}

/// The workers a failed start spawned all end, whatever order they are dropped in: dropped
/// through [`Closing`], every queue closes before any worker is joined, so workers whose ends
/// meet one another (the members of an expert union, whose transports' releases meet) end
/// together rather than the first waiting in its join for a member whose queue stays open.
#[test]
fn a_failed_starts_workers_end_together() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (mut runners, kernels) = ranks(2, &log);
        let meeting = Arc::new(Barrier::new(2));
        for runner in &mut runners {
            runner.meets = Some(Arc::clone(&meeting));
        }
        let (route, workers, _sequences) = group(background, (runners, kernels), Vec::new());
        let closing = Closing::new(&workers);

        // The start's error path drops what it holds in reverse order of its making.
        let (ended, ending) = crossbeam_channel::bounded(1);
        std::thread::spawn(move || {
            drop(closing);
            drop(route);
            drop(workers);
            let _ = ended.send(());
        });
        ending
            .recv_timeout(LONG)
            .expect("a worker's end waited for a worker whose queue stayed open");
    })
}

/// The bytes of a device test's page and the pages a held move copies: the source, which a
/// block's bytes fill, and its new place.
const PAGE_BYTES: u64 = 128 << 10;
const SOURCE: u64 = 1;
const TARGET: u64 = 5;

/// A rank's arena on GPU 0 whose stream the test holds: a runner over it issues its page work
/// through the page-work hook every step runner issues it through, on `stream`, which runs
/// nothing queued after [`HeldArena::hold`] until [`HeldArena::release`].
struct HeldArena {
    stream: platform::Stream,
    /// What the stream waits for: it runs on once the flag holds 1.
    flag: Arc<platform::DeviceAllocation>,
    /// The arena's memory, which the hooks it hands out share.
    cache: Arc<Mutex<crate::storage::pool::KvStorage>>,
    /// The lease of the arena's view, from its first byte.
    base: platform::Lease,
}

impl HeldArena {
    /// An arena of eight units of the device's allocation granularity on GPU 0, laid out for
    /// one appended context of one layer, in storage the process allocates for itself.
    fn open(background: &Background) -> Self {
        use crate::storage::context::{ContextLayout, StateField};
        use crate::storage::pool::{CacheLayout, KvCacheConfig, KvStorage};

        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let keys =
            ContextLayout::appended_planes("kv", (0, 0), 1, vec![field("keys"), field("values")]);
        let layout = Arc::new(CacheLayout::new(&[keys], 64, DType::BF16).unwrap());
        assert_eq!(layout.appended().next().unwrap().1.align, PAGE_BYTES);
        let granularity =
            platform::DeviceAllocation::granularity(background, device).unwrap() as u64;
        let config = KvCacheConfig {
            layout,
            units: 8,
            unit_bytes: granularity,
            slots: 2,
            width: 4,
            segments: None,
            step: Default::default(),
            queue_depth: 2,
            write_protection: proto::config::WriteProtection::Off,
        };
        let cache = KvStorage::open(
            background,
            config,
            (device, &[], 1),
            &crate::storage::exclusive::LocalStorage::default(),
            &stream,
        )
        .unwrap();
        let arena = cache.view().typed(DType::U8).unwrap();
        let operand = ops::operand(&arena).unwrap();
        let base = operand
            .lease()
            .unwrap()
            .narrow(operand.address(), operand.byte_len().unwrap())
            .unwrap();

        Self {
            stream,
            flag: Arc::new(platform::DeviceAllocation::linear(background, device, 4).unwrap()),
            cache: Arc::new(Mutex::new(cache)),
            base,
        }
    }

    /// The page of the arena at page index `index`, as a completion names it.
    fn page(index: u64) -> Page {
        Page {
            arena: u32::from(DEVICE),
            offset: index * PAGE_BYTES,
            bytes: PAGE_BYTES,
        }
    }

    /// Fills page `index` with `byte` on a stream of its own, and waits for it.
    fn fill(&self, index: u64, byte: u8) {
        let side = platform::Stream::with_least_priority(platform::DeviceId(0)).unwrap();
        let page = self.base.slice(index * PAGE_BYTES, PAGE_BYTES).unwrap();
        platform::fill_u8(&page, byte, &side)
            .unwrap()
            .wait()
            .unwrap();
    }

    /// The bytes of page `index`, once the arena's stream has run everything queued on it.
    fn read(&self, background: &Background, index: u64) -> Vec<u8> {
        let mut bytes = vec![0_u8; PAGE_BYTES as usize];
        self.stream.synchronize().unwrap();
        let page = self.base.slice(index * PAGE_BYTES, PAGE_BYTES).unwrap();
        platform::copy_to_host(background, &mut bytes, &page, &self.stream).unwrap();
        bytes
    }

    /// Holds the arena's stream: nothing queued on it from now on runs before the release.
    fn hold(&self) {
        // The fill ends before the wait is queued.
        platform::fill_u32(&self.flag.lease(), 0, &self.stream)
            .unwrap()
            .wait()
            .unwrap();
        // The wait holds the flag's lease until the stream passed it.
        drop(
            self.stream
                .wait_value32(&self.flag.lease(), 1, platform::WaitValue::Equal)
                .unwrap(),
        );
    }

    /// Releases the arena's stream from another stream, and waits until it ran what it held.
    fn release(&self) {
        let side = platform::Stream::with_least_priority(platform::DeviceId(0)).unwrap();
        side.write_value32(&self.flag.lease(), 1)
            .unwrap()
            .wait()
            .unwrap();
        self.stream.synchronize().unwrap();
    }
}

/// Carries a move of page [`SOURCE`] to page [`TARGET`] with `batch`, the first batch of a
/// worker on GPU 0 over a held arena, while the device runs nothing of the arena's stream.
/// Whenever the group's `completed` word reaches the batch before the release, the source is
/// refilled on a stream of its own, as the buffer pool may then return it and a host tier's load
/// write it. Returns the batch's submission, which has ended, whether `completed` reached the
/// batch while its move was held, and the moved page's bytes.
fn carry_a_held_move(
    background: &Background,
    batch: ScheduleOutput,
) -> (Submission, bool, Vec<u8>) {
    let arena = HeldArena::open(background);
    arena.fill(SOURCE, 0x11);
    arena.fill(TARGET, 0);

    let log = Log::default();
    let kernels = serving();
    let mut runner = LoggingRunner::new("a", "decode", Arc::clone(&kernels), &log);
    runner.page_work = Some(crate::runner::step::plan::page_work(
        Arc::clone(&arena.cache),
        Some(arena.stream.clone()),
    ));
    let watermark = Watermark::new(GROUP, 1, Vec::new());
    let tables = PageTable::new(GROUP, &[(DEVICE, PAGE_BYTES)], &[0; 4]);
    let worker = Worker::spawn(
        background,
        Some(platform::DeviceId(0)),
        vec![Box::new(runner)],
        Arc::clone(&kernels),
        tables,
        Arc::clone(&watermark),
        0,
        crate::worker::WorkerTelemetry::default(),
    )
    .unwrap();

    // The buffer pool asks for the move; the batch carries it out on the held stream.
    let moved = Completion::Move {
        id: 7,
        page: HeldArena::page(SOURCE),
        to: runtime::Location::Page(HeldArena::page(TARGET)),
        after: Vec::new(),
    };
    returned_by(
        &worker
            .map(
                1,
                Arc::from([crate::scheduler::Mapping {
                    slot: u32::MAX,
                    id: runtime::RequestId(0),
                    request: None,
                    completion: moved,
                }]),
            )
            .unwrap(),
    );
    arena.hold();
    // The batch reads the tables behind the move's job, the group's first table job.
    let submission = worker.submit_prepared((1, 1), batch, None, None).unwrap();

    // The device runs nothing of the move until the release: `completed` may not reach its batch
    // meanwhile. Once it does, the source is the buffer pool's to give out again.
    let deadline = Instant::now() + Duration::from_millis(500);
    let mut passed = false;
    while Instant::now() < deadline && !passed {
        passed = watermark.completed() >= 1;
        std::thread::sleep(Duration::from_millis(5));
    }
    if passed {
        arena.fill(SOURCE, 0x22);
    }

    arena.release();
    assert!(
        submission.wait_timeout(LONG).is_some(),
        "the batch did not end once its move ran"
    );
    let bytes = arena.read(background, TARGET);
    worker.close().unwrap();
    (submission, passed, bytes)
}

/// A batch with no rows that carries a move computes nothing on the device, and its end waits
/// for the move's copy all the same: its `Moved`, stamped with the batch, and the group's
/// `completed` word pass the batch only once the device has copied the page, so the moved page
/// holds the source's bytes whatever is written into the source after that.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_batch_with_no_rows_ends_only_once_the_move_it_carries_was_copied() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mut empty = batch(1, "decode", 0);
        empty.requests.clear();

        let (submission, passed, bytes) = carry_a_held_move(background, empty);
        assert!(
            bytes.iter().all(|byte| *byte == 0x11),
            "the moved page holds bytes written into its source after `completed` passed the \
             move's batch"
        );
        assert!(
            !passed,
            "`completed` passed the batch before the device ran its move"
        );

        let (_, requests) = returned_by(&submission);
        let moved = Request::Moved {
            id: 7,
            ok: true,
            after: vec![(GROUP, 1)],
        };
        assert_eq!(requests, [moved]);
    })
}

/// A batch that fails after it carried a move reports the move carried out, and its failure ends
/// the batch, only once the device has copied the page.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_failed_batch_ends_only_once_the_move_it_carries_was_copied() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (submission, passed, bytes) =
            carry_a_held_move(background, batch(REFUSED, "decode", 1));
        assert!(
            bytes.iter().all(|byte| *byte == 0x11),
            "the moved page holds bytes written into its source after `completed` passed the \
             move's batch"
        );
        assert!(
            !passed,
            "`completed` passed the batch before the device ran its move"
        );
        assert!(failure_of(&submission).contains("refuses"));
    })
}

/// Regression for P0-3 (`Thread::stamp` batched lend settle): stamping a single `Request::Lend`
/// settles that specific slot (`Some(slot)`), whereas stamping a full-concurrency cutover wave of
/// multiple `Request::Lend`s settles all slots in ONE launch (`None`) + ONE wait instead of `N`
/// sequential launches.
#[test]
fn stamped_lends_batch_settle_slot_into_one_all_slots_launch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let log = Log::default();
        let (route, _, _) = group(background, ranks(1, &log), Vec::new());

        // Attach three owners to slots 1, 2, 3.
        for (owner, slot) in [(OwnerId(10), 1u32), (OwnerId(11), 2), (OwnerId(12), 3)] {
            map(
                &route,
                slot,
                owner.0,
                Request::Attach {
                    owner,
                    group: GROUP,
                },
                Completion::Attached { slot },
            );
        }

        // 1. Single lend settles its specific slot once.
        let single = Request::Lend {
            owner: OwnerId(10),
            lease: 1_000,
            after: Vec::new(),
        };
        let (_, stamped_one) = returned_by(&route.stamp(GROUP, vec![single]).unwrap());
        assert_eq!(stamped_one.len(), 1);
        let settles_one: Vec<String> = entries(&log)
            .into_iter()
            .filter(|e| e.contains("settle "))
            .collect();
        assert_eq!(settles_one, vec!["rank-0: settle Some(1)"]);

        // 2. Multi-request lend wave settles all active slots in ONE `None` call (not 2 separate calls).
        lock(&log).clear();
        let multi = vec![
            Request::Lend {
                owner: OwnerId(11),
                lease: 1_000,
                after: Vec::new(),
            },
            Request::Lend {
                owner: OwnerId(12),
                lease: 1_000,
                after: Vec::new(),
            },
        ];
        let (_, stamped_multi) = returned_by(&route.stamp(GROUP, multi).unwrap());
        assert_eq!(stamped_multi.len(), 2);
        let settles_multi: Vec<String> = entries(&log)
            .into_iter()
            .filter(|e| e.contains("settle "))
            .collect();
        assert_eq!(settles_multi, vec!["rank-0: settle None"]);
    })
}
