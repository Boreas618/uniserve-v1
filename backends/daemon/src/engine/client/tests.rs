use proto::request::{FinishReason, GenerationRequest, SamplingParams};

use super::*;
use crate::test_support::{Arrival, ScriptedEngine, Supervision, engine_info, scripted_client};

/// A text request that generates `max_tokens` tokens.
fn request(max_tokens: usize) -> Request {
    GenerationRequest {
        trace: 0,
        request_id: Default::default(),
        prompt_token_ids: vec![1, 2, 3, 4],
        multimodal_inputs: Default::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: max_tokens,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }
    .into()
}

/// An engine that responds to each token request with as many tokens as it may generate and a
/// finish.
fn generating() -> (EngineClient, ScriptedEngine) {
    scripted_client(1, |arrival| match arrival {
        Arrival::Submitted(Request::Generation(request)) => {
            let tokens = request.max_und_tokens;
            (0..tokens)
                .map(|_| Event::TextToken {
                    id: u32::from(b'a'),
                    logprob: None,
                })
                .chain([Event::Finished {
                    reason: FinishReason::MaxTokens,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: tokens,
                }])
                .collect()
        }
        Arrival::Submitted(Request::Media(_)) | Arrival::TakenOver(_) => Vec::new(),
    })
}

/// The commands the engine received, in order, up to and including the first one `last`
/// accepts.
///
/// The client's writer delivers commands to the scripted engine's thread asynchronously, so
/// a command sent before the stream ended may still be in flight when the test reads; the
/// read waits for the command the test expects last instead of taking what has arrived.
/// It stops early when the engine's thread ends or nothing arrives for ten seconds, and the
/// caller's assertion then reports what did arrive.
fn commands_until(
    engine: &ScriptedEngine,
    last: impl Fn(&wire::command::Kind) -> bool,
) -> Vec<wire::command::Kind> {
    let mut commands = Vec::new();
    while let Ok(command) = engine
        .commands
        .recv_timeout(std::time::Duration::from_secs(10))
    {
        let Some(kind) = command.kind else {
            continue;
        };
        let done = last(&kind);
        commands.push(kind);
        if done {
            break;
        }
    }
    commands
}

/// The positions the engine was told, in order, up to the report of position `last`.
fn positions(engine: &ScriptedEngine, last: u64) -> Vec<u64> {
    commands_until(
        engine,
        |kind| matches!(kind, wire::command::Kind::Consumed(consumed) if consumed.events == last),
    )
    .into_iter()
    .filter_map(|kind| match kind {
        wire::command::Kind::Consumed(consumed) => Some(consumed.events),
        _ => None,
    })
    .collect()
}

/// A stream reports the position its consumer reached every half window and at its end,
/// the terminal event included, so the engine holds the request for no event nobody is
/// behind.
#[tokio::test]
async fn a_stream_reports_its_position_every_half_window_and_at_its_end() {
    let (client, engine) = generating();
    let tokens = EVENT_WINDOW as usize;
    let (mut stream, scheduler) = client.submit(request(tokens), None).await.unwrap();
    assert_eq!(scheduler, Some(0));
    while stream.recv().await.is_some() {}
    drop(stream);
    drop(client);
    // The window's two halves, then the terminal event.
    assert_eq!(
        positions(&engine, tokens as u64 + 1),
        [REPORT_EVERY, 2 * REPORT_EVERY, tokens as u64 + 1]
    );
}

/// A request whose frame is longer than a message of the request interface takes never
/// reaches the engine, so nothing would accept or end it: its submission returns at once,
/// its stream ending as `Rejected` (`Invalid`) with the refusal, which names the bound, while
/// the link goes on and the engine serves the next request whole.
#[tokio::test]
async fn a_request_longer_than_a_message_ends_at_its_submission_and_the_link_serves_the_next() {
    let (client, engine) = generating();
    let bound = <wire::ToEngine as service::Message>::MAX_BYTES;
    // Each token of `u32::MAX` takes five bytes of the frame's varints.
    let mut oversized = request(1);
    let Request::Generation(generation) = &mut oversized else {
        unreachable!("a token request")
    };
    generation.prompt_token_ids = vec![u32::MAX; bound / 5 + 1];
    let within = std::time::Duration::from_secs(10);

    let (mut refused, scheduler) = tokio::time::timeout(within, client.submit(oversized, None))
        .await
        .expect("a refused request ends at its submission")
        .expect("the engine serves requests");
    assert_eq!(scheduler, None);
    let events = until_end(&mut refused).await;
    assert!(
        matches!(
            events.as_slice(),
            [Event::Rejected { kind: RejectionKind::Invalid, message }]
                if message.contains(&bound.to_string())
        ),
        "{events:?}"
    );

    let (mut served, scheduler) = tokio::time::timeout(within, client.submit(request(2), None))
        .await
        .expect("the engine accepts the next request")
        .expect("the engine serves requests");
    assert_eq!(scheduler, Some(0));
    let events = until_end(&mut served).await;
    assert!(
        matches!(
            events.last(),
            Some(Event::Finished {
                completion_tokens: 2,
                ..
            })
        ),
        "{events:?}"
    );
    // The engine received the second request alone.
    let Request::Generation(received) = engine.submitted.recv_timeout(within).unwrap() else {
        panic!("the engine received a token request")
    };
    assert_eq!(received.prompt_token_ids, [1, 2, 3, 4]);
    assert!(engine.submitted.try_recv().is_err());
}

/// A cancelled request's stream goes on reporting the positions its consumer reaches: the
/// engine owns the request's retirement and ignores a position it no longer files.
#[tokio::test]
async fn a_cancelled_stream_still_reports_its_position() {
    let (client, engine) = generating();
    let tokens = EVENT_WINDOW as usize;
    let (mut stream, _) = client.submit(request(tokens), None).await.unwrap();
    assert!(stream.recv().await.is_some());
    stream.cancel();
    while stream.recv().await.is_some() {}
    drop(stream);
    // The link stays open until the engine has read every command: the engine answers the
    // cancellation with an event, and an engine whose link this client already closed fails
    // that write and reads nothing after it, however many commands the client sent first.
    let commands = commands_until(
        &engine,
        |kind| matches!(kind, wire::command::Kind::Consumed(consumed) if consumed.events == tokens as u64 + 1),
    );
    drop(client);
    let cancelled = commands
        .iter()
        .position(|kind| matches!(kind, wire::command::Kind::Cancel(_)))
        .expect("the request was cancelled");
    assert!(
        commands[cancelled..].iter().any(|kind| matches!(
            kind,
            wire::command::Kind::Consumed(consumed) if consumed.events == tokens as u64 + 1
        )),
        "{commands:?}"
    );
}

/// The next image takes a request's stream over by the engine's identity of the request, and
/// gives it an identity among this connection's own requests, which the replayed events
/// carry here; a submitted request learns the engine's identity from its acceptance.
#[tokio::test]
async fn a_takeover_names_the_engine_s_identity_and_numbers_the_request_here() {
    let (client, engine) = scripted_client(1, |arrival| match arrival {
        Arrival::TakenOver(RequestId(42)) => vec![Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 3,
        }],
        Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
    });
    let mut stream = client.take_over(RequestId(42), 3).unwrap();
    assert_eq!(stream.engine_id(), Some(RequestId(42)));
    assert!(matches!(stream.recv().await, Some(Event::Finished { .. })));
    let takeover = engine.commands.recv().unwrap();
    assert_eq!(takeover.request, stream.id().0);
    assert!(matches!(
        takeover.kind,
        Some(wire::command::Kind::Takeover(wire::Takeover {
            events: 3,
            engine_request: 42,
        }))
    ));

    // The scripted engine states the connection's own identity as its own.
    let (submitted, _) = client.submit(request(0), None).await.unwrap();
    assert_eq!(submitted.engine_id(), Some(submitted.id()));
    assert_ne!(submitted.id(), stream.id());
}

/// A client of serving engine process `process` over a socket pair, and the engine's end of
/// the request link.
fn linked(process: EngineProcess) -> (EngineClient, Connection) {
    let (daemon, engine) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let client = EngineClient::new(
        reader,
        writer,
        1,
        engine_info(),
        EngineState::Serving,
        Box::new(|_| {}),
        process,
    )
    .unwrap();
    (client, Connection::new(engine).unwrap())
}

/// Engine process `engine` under `supervision`.
fn supervised(engine: u64, supervision: &Supervision) -> EngineProcess {
    EngineProcess {
        engine,
        processes: supervision.processes.clone(),
        control: None,
    }
}

/// Plays an engine on `link` that accepts the first request submitted, sends one token of
/// it, then sends `refused`, a frame the request interface does not define, and goes on
/// running with its link open until its process is stopped (`stopped` fires). Returns the
/// engine's process: joining it reaps it.
fn faulting(
    mut link: Connection,
    refused: wire::from_engine::Kind,
    stopped: std::sync::mpsc::Receiver<()>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let (frame, _) = link.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(wire::to_engine::Kind::Submit(submit)) = frame.kind else {
            panic!("the daemon submits first");
        };
        let id = submit.requests[0].id;
        let token = Event::TextToken {
            id: u32::from(b'a'),
            logprob: None,
        };
        for kind in [
            wire::from_engine::Kind::Accepted(wire::Accepted {
                request: id,
                scheduler: 0,
                engine_request: id,
                session: None,
                owner: None,
                endpoint: None,
            }),
            wire::from_engine::Kind::Event(token.to_wire(RequestId(id)).0),
            refused,
        ] {
            link.deliver(&wire::FromEngine { kind: Some(kind) })
                .unwrap();
        }
        // The process runs until it is stopped, whatever its link does meanwhile.
        let _ = stopped.recv();
    })
}

/// A lifecycle state value the request interface does not define.
fn undefined_state() -> wire::from_engine::Kind {
    wire::from_engine::Kind::State(wire::State {
        state: 99,
        info: None,
        error: String::new(),
        stage: String::new(),
        fault: None,
    })
}

/// The events of `stream` up to and including the first that ends it here.
async fn until_end(stream: &mut EventStream) -> Vec<Event> {
    let mut events = Vec::new();
    while let Some(event) = stream.recv().await {
        let ends = event.is_terminal() || matches!(event, Event::Migratable { .. });
        events.push(event);
        if ends {
            break;
        }
    }
    events
}

/// A frame the client refuses is a fault of the engine that sent it, which may still run and
/// compute its requests: the client stops the engine's process through the daemon's
/// supervision, and the requests in flight migrate as lost only once the stop reported the
/// process gone.
#[tokio::test]
async fn a_refused_frame_stops_the_engine_before_its_requests_migrate() {
    let (stopping, stopped) = std::sync::mpsc::channel();
    let process: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::default();
    let reaped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stops = Arc::new(Mutex::new(Vec::new()));
    let supervision = {
        let (process, reaped, stops) = (
            Arc::clone(&process),
            Arc::clone(&reaped),
            Arc::clone(&stops),
        );
        Supervision::serve(move |engine| {
            lock(&stops).push(engine);
            // The daemon signals the process and responds once it reaped it.
            let _ = stopping.send(());
            if let Some(process) = lock(&process).take() {
                process.join().unwrap();
            }
            reaped.store(true, Ordering::SeqCst);
            Ok(())
        })
    };
    let (client, link) = linked(supervised(7, &supervision));
    *lock(&process) = Some(faulting(link, undefined_state(), stopped));

    let (mut stream, _) = client.submit(request(8), None).await.unwrap();
    let events = until_end(&mut stream).await;
    assert!(
        reaped.load(Ordering::SeqCst),
        "the requests migrated before the engine's process was reaped"
    );
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::TextToken { .. },
                Event::Migratable {
                    cause: proto::request::MigrationCause::Loss,
                    ..
                }
            ]
        ),
        "{events:?}"
    );
    assert_eq!(*lock(&stops), [7], "the engine's process was stopped once");
    assert!(
        matches!(client.state(), EngineState::Failed(reason) if reason.contains("99")),
        "{:?}",
        client.state()
    );
    assert_eq!(client.in_flight(), 0);
}

/// An engine whose stop fails is not proven gone, so its requests do not migrate, which
/// could compute them twice: each ends with an error.
#[tokio::test]
async fn the_requests_of_an_engine_whose_stop_failed_end_without_migrating() {
    let supervision = Supervision::serve(|_| Err("the node is unreachable".to_owned()));
    let (client, link) = linked(supervised(7, &supervision));
    let (_stopping, stopped) = std::sync::mpsc::channel();
    let _process = faulting(link, undefined_state(), stopped);

    let (mut stream, _) = client.submit(request(8), None).await.unwrap();
    let events = until_end(&mut stream).await;
    assert!(
        matches!(
            events.as_slice(),
            [Event::TextToken { .. }, Event::Error { message }]
                if message.contains("the node is unreachable")
        ),
        "{events:?}"
    );
    assert_eq!(client.in_flight(), 0);
}

/// An engine that states its failure while its link stays open may still run: it serves no
/// more, but its end is not established until it is terminated, and `terminate` returns only
/// once the daemon's supervision stopped and reaped its process, which it asks for once.
#[tokio::test]
async fn an_engine_that_states_its_failure_has_ended_only_once_its_process_was_reaped() {
    let (stopping, stopped) = std::sync::mpsc::channel::<()>();
    let reaped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stops = Arc::new(Mutex::new(Vec::new()));
    let process: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::default();
    let supervision = {
        let (reaped, stops, process) = (
            Arc::clone(&reaped),
            Arc::clone(&stops),
            Arc::clone(&process),
        );
        Supervision::serve(move |engine| {
            lock(&stops).push(engine);
            let _ = stopping.send(());
            if let Some(process) = lock(&process).take() {
                process.join().unwrap();
            }
            reaped.store(true, Ordering::SeqCst);
            Ok(())
        })
    };
    let (client, mut link) = linked(supervised(7, &supervision));
    *lock(&process) = Some(std::thread::spawn(move || {
        let failed = wire::State {
            state: wire::EngineState::Failed as i32,
            info: None,
            error: "a fatal worker error".to_owned(),
            stage: String::new(),
            fault: None,
        };
        link.deliver(&wire::FromEngine {
            kind: Some(wire::from_engine::Kind::State(failed)),
        })
        .unwrap();
        // The process runs, its link open, until it is stopped.
        let _ = stopped.recv();
        drop(link);
    }));

    let mut states = client.states();
    states
        .wait_for(|state| matches!(state, EngineState::Failed(_)))
        .await
        .unwrap();
    assert_eq!(
        *client.ends().borrow(),
        None,
        "the failure alone ends nothing"
    );

    assert_eq!(client.terminate().await, Ok(()));
    assert!(
        reaped.load(Ordering::SeqCst),
        "the end was established before the process was reaped"
    );
    assert_eq!(
        client.terminate().await,
        Ok(()),
        "a second terminate stops nothing"
    );
    assert_eq!(*lock(&stops), [7], "the engine's process was stopped once");
}

/// An engine whose process the daemon's supervision did not stop has no established end:
/// `terminate` says why.
#[tokio::test]
async fn an_engine_whose_stop_failed_has_no_established_end() {
    let supervision = Supervision::serve(|_| Err("the node is unreachable".to_owned()));
    let (client, link) = linked(supervised(7, &supervision));
    let ended = client.terminate().await;
    drop(link);
    assert!(
        matches!(&ended, Err(why) if why.contains("the node is unreachable")),
        "{ended:?}"
    );
}

/// The last report an engine's sink receives is that the engine ended, once its request link
/// ended and its requests were answered: what it reported before no longer stands.
#[tokio::test]
async fn an_engines_sink_is_told_last_that_the_engine_ended() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (reports, reported) = std::sync::mpsc::channel();
    let (daemon, engine) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let reports = Mutex::new(reports);
    let client = EngineClient::new(
        reader,
        writer,
        1,
        engine_info(),
        EngineState::Serving,
        Box::new(move |report| {
            let _ = lock(&reports).send(matches!(report, Stats::Ended { .. }));
        }),
        supervised(7, &supervision),
    )
    .unwrap();
    let mut link = Connection::new(engine).unwrap();
    link.deliver(&wire::FromEngine {
        kind: Some(wire::from_engine::Kind::Metrics(wire::Metrics::default())),
    })
    .unwrap();
    drop(link);

    // The metrics' reports (each of its statistics), then the end, which comes last.
    let within = std::time::Duration::from_secs(10);
    let mut ended = Vec::new();
    while ended.last() != Some(&true) {
        ended.push(reported.recv_timeout(within).unwrap());
    }
    assert!(
        ended.len() > 1,
        "the metrics reported nothing before the end"
    );
    assert!(
        reported
            .recv_timeout(std::time::Duration::from_millis(100))
            .is_err()
    );
    assert!(!client.is_serving());
}

/// A local engine's `State` announcement carrying scheduler `AtomicPage` descriptors over
/// `SCM_RIGHTS` hands mapped shared atomic pages to the stats sink so the daemon observes live
/// counter updates with zero IPC round trips.
#[tokio::test]
async fn state_announcement_transfers_live_atomic_pages_over_unix_socket() {
    use proto::report::live;
    use service::AtomicPage;
    use std::sync::atomic::Ordering;

    let supervision = Supervision::serve(|_| Ok(()));
    let (pages_tx, pages_rx) = std::sync::mpsc::channel();
    let pages_tx = Mutex::new(pages_tx);
    let (daemon, engine) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let _client = EngineClient::new(
        reader,
        writer,
        1,
        engine_info(),
        EngineState::Starting,
        Box::new(move |report| {
            if let Stats::LivePages { pages, .. } = report {
                let _ = lock(&pages_tx).send(pages);
            }
        }),
        supervised(7, &supervision),
    )
    .unwrap();

    let engine_page = AtomicPage::create(live::SLOTS).unwrap();
    let fd = engine_page.descriptor().unwrap();
    let mut link = Connection::new(engine).unwrap();
    let frame = wire::FromEngine {
        kind: Some(from_engine::Kind::State(wire::State {
            state: wire::EngineState::Serving as i32,
            info: Some(wire::EngineInfo {
                limits: Some(wire::GenerationLimits::default()),
                schedulers: 1,
                capacity: Some(wire::BatchCapacity::default()),
                segments: Vec::new(),
                prefix_seeds: Vec::new(),
                stats_period_ms: 1000,
                host_responses: Vec::new(),
                precopy: None,
            }),
            error: String::new(),
            stage: String::new(),
            fault: None,
        })),
    };
    link.send_with(&frame, &[fd]).unwrap();
    link.flush().unwrap();

    let received = pages_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("daemon stats sink must receive LivePages");
    assert_eq!(received.len(), 1);

    engine_page.fetch_add(live::GENERATION_TOKENS, 77, Ordering::Release);
    engine_page.store(live::NUM_RUNNING_REQS, 5, Ordering::Release);
    assert_eq!(
        received[0].load(live::GENERATION_TOKENS, Ordering::Acquire),
        77
    );
    assert_eq!(
        received[0].load(live::NUM_RUNNING_REQS, Ordering::Acquire),
        5
    );
}

/// Recording the engine's reports of itself never holds back a request's events: a step the
/// engine writes after a report reaches the request's stream while the statistics sink is
/// still recording that report.
#[tokio::test]
async fn a_request_s_events_pass_a_report_the_sink_is_still_recording() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (daemon, engine) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    // The sink records a scheduler's report only once the test releases it.
    let (release, released) = std::sync::mpsc::channel::<()>();
    let released = Mutex::new(released);
    let client = EngineClient::new(
        reader,
        writer,
        1,
        engine_info(),
        EngineState::Serving,
        Box::new(move |report| {
            if matches!(report, Stats::Scheduler { .. }) {
                let _ = lock(&released).recv();
            }
        }),
        supervised(7, &supervision),
    )
    .unwrap();
    let mut engine = Connection::new(engine).unwrap();
    let stepping = std::thread::spawn(move || {
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(to_engine::Kind::Submit(submit)) = frame.kind else {
            panic!("the daemon submits first, not {frame:?}");
        };
        let id = submit.requests[0].id;
        let token = Event::TextToken {
            id: 1,
            logprob: None,
        };
        for kind in [
            from_engine::Kind::Accepted(wire::Accepted {
                request: id,
                scheduler: 0,
                engine_request: id,
                session: None,
                owner: None,
                endpoint: None,
            }),
            from_engine::Kind::Stats(wire::Stats {
                scheduler: 0,
                snapshot: Some(wire::SchedulerStats::default()),
            }),
            from_engine::Kind::Events(wire::Events {
                events: vec![token.to_wire(RequestId(id)).0],
            }),
        ] {
            engine
                .deliver(&wire::FromEngine { kind: Some(kind) })
                .unwrap();
        }
        engine
    });

    let (mut stream, _) = client.submit(request(5), None).await.unwrap();
    let event = tokio::time::timeout(std::time::Duration::from_secs(10), stream.recv())
        .await
        .expect("the step reaches the stream while its report is being recorded");
    assert!(matches!(event, Some(Event::TextToken { id: 1, .. })));

    release.send(()).unwrap();
    drop(stepping.join().unwrap());
}

/// An engine states its page seeds again when a generation it switches to keys its pages by
/// other numerics: the client records what it last stated, so the requests leaving it keep
/// the state that generation computed, keyed by the seeds it computes now.
#[tokio::test]
async fn the_page_seeds_an_engine_states_again_replace_the_ones_it_started_with() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (previous, mut link) = linked(supervised(7, &supervision));
    let (next, _next_link) = linked(supervised(8, &supervision));
    assert_eq!(StateSeeds::between(&previous, &next), None);

    let info = engine_info();
    let switched = wire::State {
        state: wire::EngineState::Serving as i32,
        info: Some(wire::EngineInfo {
            limits: Some((&info.limits).into()),
            schedulers: info.schedulers,
            capacity: Some(info.capacity),
            prefix_seeds: vec![vec![3; 32]],
            ..wire::EngineInfo::default()
        }),
        error: String::new(),
        stage: String::new(),
        fault: None,
    };
    link.deliver(&wire::FromEngine {
        kind: Some(wire::from_engine::Kind::State(switched)),
    })
    .unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while previous.prefix_seeds().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the stated seeds were not recorded"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert_eq!(
        StateSeeds::between(&previous, &next),
        Some(StateSeeds {
            epoch: 1,
            prefix_seeds: Some(vec![[3; 32]]),
        })
    );
    assert!(previous.is_serving());
    drop(link);
}

/// Once the engine's link ended, the client takes no request: a submission and a takeover
/// are refused, and nothing is left in flight.
#[tokio::test]
async fn a_client_whose_link_ended_refuses_every_request() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, engine) = linked(supervised(7, &supervision));
    drop(engine);
    let mut states = client.states();
    states
        .wait_for(|state| !matches!(state, EngineState::Serving))
        .await
        .unwrap();

    assert!(matches!(
        client.submit(request(8), None).await,
        Err(SubmitError::Unavailable(_))
    ));
    assert!(matches!(
        client.take_over(RequestId(7), 0),
        Err(SubmitError::Unavailable(_))
    ));
    assert_eq!(client.in_flight(), 0);
    tokio::time::timeout(std::time::Duration::from_secs(1), client.drained())
        .await
        .expect("the client drains");
}

/// A command longer than a message of the request interface takes never reaches the engine,
/// so no response to it will come: it fails at once, naming the bound, while the link goes
/// on and carries the next command, which the engine answers.
#[tokio::test]
async fn a_command_longer_than_a_message_fails_and_the_link_answers_the_next() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut engine) = linked(supervised(7, &supervision));

    // The engine answers the first `HandleBytes` it receives with the bytes it was handed.
    let answering = std::thread::spawn(move || {
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
        })) = frame.kind
        else {
            panic!("the engine receives HandleBytes, not {frame:?}");
        };
        let handled = wire::HandledBytes {
            consumed: handle.input.len() as u64,
            response: handle.input,
            ..wire::HandledBytes::default()
        };
        engine
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Operated(wire::Operated {
                    id: handle.id,
                    error: String::new(),
                    reports: Some(wire::operated::Reports::HandledBytes(handled)),
                })),
            })
            .unwrap();
        engine
    });

    let query = b"GET /admin/query?q=SELECT%201 HTTP/1.1\r\nhost: admin\r\n\r\n".to_vec();
    let handle = |stats_json: Vec<u8>| EngineOp::HandleBytes {
        connection: 1,
        input: query.clone(),
        models: Vec::new(),
        capabilities: Vec::new(),
        stats_json,
        slots: Vec::new(),
        is_admin: true,
        api_key: None,
        max_request_body: 0,
        max_request_head: 0,
        max_request_id: 0,
        request_id_headers: false,
        trace: 0,
        store: None,
        media: None,
    };
    let bound = <wire::ToEngine as service::Message>::MAX_BYTES;
    let within = std::time::Duration::from_secs(10);

    // A snapshot as long as the bound alone: with the rest of the command, the frame exceeds it.
    let refused = tokio::time::timeout(within, client.operate(handle(vec![b' '; bound])))
        .await
        .expect("a refused command fails instead of awaiting a response");
    let error = refused.expect_err("a command the link refused has no reply");
    assert!(error.contains(&bound.to_string()), "{error}");

    let answered = tokio::time::timeout(within, client.operate(handle(Vec::new())))
        .await
        .expect("the engine answers the next command")
        .expect("the next command is answered");
    assert!(
        matches!(
            &answered,
            EngineReply::HandledBytes { response, consumed, .. }
                if *response == query && *consumed == query.len()
        ),
        "{answered:?}"
    );
    answering.join().unwrap();
}

/// An admin request's handler reads the store's tables through its cursors: each fetch
/// answers the command whose response it was with the cursor's next rows, a cursor declared at
/// its first fetch over the table and the metrics or event kinds it names, and read on until
/// it answers none. The exchange
/// runs to the handler's response even when the caller stopped waiting for it, so the
/// engine's handler is never left waiting for a fetch.
#[tokio::test]
async fn a_handler_s_fetches_read_its_cursors_even_after_the_caller_left() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut engine) = linked(supervised(7, &supervision));
    let store = Store::new(
        Arc::new(crate::observation::System),
        crate::observation::Retention::default(),
    )
    .unwrap();
    for (name, series) in [("a_total", 3), ("b_total", 2)] {
        for index in 0..series {
            let labels = [("index".to_owned(), index.to_string())].into();
            store.add(name, &labels, 1, 1.0).unwrap();
        }
    }
    // Three log events, a revision event among them.
    for n in 0..3 {
        let fields = [("n".to_owned(), n.to_string().into())]
            .into_iter()
            .collect();
        store.append(crate::observation::Kind::Log, Default::default(), fields, 1);
        if n == 1 {
            let none = crate::observation::Fields::new();
            store.append(
                crate::observation::Kind::Revision,
                Default::default(),
                none,
                1,
            );
        }
    }

    /// The next engine command the engine receives.
    fn command(engine: &mut Connection) -> wire::engine_command::Kind {
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(to_engine::Kind::Engine(wire::EngineCommand { kind: Some(kind) })) = frame.kind
        else {
            panic!("the engine receives an engine command, not {frame:?}");
        };
        kind
    }
    /// Responds to command `id` with `reports`.
    fn respond(engine: &mut Connection, id: u64, reports: wire::operated::Reports) {
        engine
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Operated(wire::Operated {
                    id,
                    error: String::new(),
                    reports: Some(reports),
                })),
            })
            .unwrap();
    }
    /// Fetches every row of cursor `cursor` over `table` and `names`, its first fetch the
    /// response to command `asked`, which then names the command the next response answers.
    fn read(
        engine: &mut Connection,
        asked: &mut u64,
        cursor: u32,
        table: &str,
        names: &[&str],
    ) -> Vec<serde_json::Value> {
        let mut rows = Vec::new();
        loop {
            let fetch = wire::Fetch {
                cursor,
                names: names.iter().map(ToString::to_string).collect(),
                table: table.to_owned(),
            };
            respond(engine, *asked, wire::operated::Reports::Fetch(fetch));
            let wire::engine_command::Kind::FetchResponse(response) = command(engine) else {
                panic!("a fetch is answered with rows");
            };
            assert_eq!(response.correlation_id, *asked);
            assert_eq!(response.error, "");
            *asked = response.id;
            let batch: Vec<serde_json::Value> = serde_json::from_slice(&response.rows).unwrap();
            if batch.is_empty() {
                return rows;
            }
            rows.extend(batch);
        }
    }

    // The engine states that the request arrived and begins its fetches only once the caller
    // left, so the caller leaves before the handler responds whatever the threads' timing.
    let (arrived, request_arrived) = tokio::sync::oneshot::channel();
    let (caller_left, left) = std::sync::mpsc::channel::<()>();
    // The engine fetches every row of a cursor over `a_total`, then of one over every
    // metric, and responds to the request.
    let answering = std::thread::spawn(move || {
        let wire::engine_command::Kind::HandleBytes(handle) = command(&mut engine) else {
            panic!("the engine receives the request first");
        };
        arrived.send(()).unwrap();
        left.recv().unwrap();
        let mut asked = handle.id;
        let named = read(&mut engine, &mut asked, 0, "stats", &["a_total"]);
        let every = read(&mut engine, &mut asked, 1, "stats", &[]);
        let logs = read(&mut engine, &mut asked, 2, "events", &["log"]);
        let handled = wire::HandledBytes {
            response: b"read".to_vec(),
            ..wire::HandledBytes::default()
        };
        respond(
            &mut engine,
            asked,
            wire::operated::Reports::HandledBytes(handled),
        );
        (named, every, logs)
    });
    // The caller stops waiting as soon as the request went out.
    let request = client.operate(EngineOp::HandleBytes {
        connection: 1,
        input: b"GET /admin/query?q=SELECT%201 HTTP/1.1\r\n\r\n".to_vec(),
        models: Vec::new(),
        capabilities: Vec::new(),
        stats_json: Vec::new(),
        slots: Vec::new(),
        is_admin: true,
        api_key: None,
        max_request_body: 0,
        max_request_head: 0,
        max_request_id: 0,
        request_id_headers: false,
        trace: 0,
        store: Some(store),
        media: None,
    });
    // The request's future, dropped here, is the caller that leaves.
    tokio::select! {
        biased;
        arrived = request_arrived => arrived.unwrap(),
        responded = request => {
            panic!("the handler responded before the caller left: {responded:?}")
        }
    }
    caller_left.send(()).unwrap();

    let (named, every, logs) = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tokio::task::spawn_blocking(move || answering.join().unwrap()),
    )
    .await
    .expect("every fetch is answered")
    .unwrap();
    let names = |rows: &[serde_json::Value]| {
        let mut names: Vec<String> = rows
            .iter()
            .map(|row| row["name"].as_str().unwrap().to_owned())
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&named), ["a_total"; 3]);
    assert_eq!(
        names(&every),
        ["a_total", "a_total", "a_total", "b_total", "b_total"]
    );
    let sequence: Vec<&str> = logs
        .iter()
        .map(|row| {
            assert_eq!(row["kind"], "log");
            row["fields"]["n"].as_str().unwrap()
        })
        .collect();
    assert_eq!(sequence, ["0", "1", "2"]);
}

/// A request accepted on the client listener reads the series the deployment exports at
/// `/metrics` through a cursor over `metrics`, and no other table of the store: its fetch of
/// `stats` or `events` is answered with why it reads none.
#[tokio::test]
async fn a_client_request_s_handler_reads_the_exported_series_and_no_other_table() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut engine) = linked(supervised(7, &supervision));
    let store = Store::new(
        Arc::new(crate::observation::System),
        crate::observation::Retention::default(),
    )
    .unwrap();
    store
        .add("requests_total", &Default::default(), 1, 3.0)
        .unwrap();

    // Each fetch's response: the rows, and the error.
    let answering = std::thread::spawn(move || {
        let receive = |engine: &mut Connection| {
            let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
            let Some(to_engine::Kind::Engine(wire::EngineCommand { kind: Some(kind) })) =
                frame.kind
            else {
                panic!("the engine receives an engine command, not {frame:?}");
            };
            kind
        };
        let respond = |engine: &mut Connection, id: u64, reports| {
            engine
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Operated(wire::Operated {
                        id,
                        error: String::new(),
                        reports: Some(reports),
                    })),
                })
                .unwrap();
        };

        let wire::engine_command::Kind::HandleBytes(handle) = receive(&mut engine) else {
            panic!("the engine receives the request first");
        };
        let mut asked = handle.id;
        let mut answers = Vec::new();
        for (cursor, table) in [(0, "stats"), (1, "events"), (2, "metrics")] {
            let fetch = wire::Fetch {
                cursor,
                names: Vec::new(),
                table: table.to_owned(),
            };
            respond(&mut engine, asked, wire::operated::Reports::Fetch(fetch));
            let wire::engine_command::Kind::FetchResponse(response) = receive(&mut engine) else {
                panic!("a fetch is answered");
            };
            asked = response.id;
            answers.push((response.rows, response.error));
        }
        let handled = wire::HandledBytes::default();
        respond(
            &mut engine,
            asked,
            wire::operated::Reports::HandledBytes(handled),
        );
        answers
    });

    client
        .operate(EngineOp::HandleBytes {
            connection: 1,
            input: b"GET /metrics HTTP/1.1\r\n\r\n".to_vec(),
            models: Vec::new(),
            capabilities: Vec::new(),
            stats_json: Vec::new(),
            slots: Vec::new(),
            is_admin: false,
            api_key: None,
            max_request_body: 0,
            max_request_head: 0,
            max_request_id: 0,
            request_id_headers: false,
            trace: 0,
            store: Some(store),
            media: None,
        })
        .await
        .expect("the request is answered");
    let answers = tokio::task::spawn_blocking(move || answering.join().unwrap())
        .await
        .unwrap();

    for (rows, error) in &answers[..2] {
        assert!(rows.is_empty(), "{rows:?}");
        assert!(error.contains("reads no table"), "{error}");
    }
    let (rows, error) = &answers[2];
    assert_eq!(error, "");
    let rows: Vec<serde_json::Value> = serde_json::from_slice(rows).unwrap();
    assert!(
        rows.iter().any(|row| row["name"] == "requests_total"),
        "{rows:?}"
    );
}

/// A response longer than a message arrives as its parts, then the `Operated` holding the
/// rest: the command is answered with the whole response, its parts in order.
#[tokio::test]
async fn a_response_in_parts_answers_its_command_whole() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut engine) = linked(supervised(7, &supervision));
    let answering = std::thread::spawn(move || {
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
        })) = frame.kind
        else {
            panic!("the engine receives HandleBytes, not {frame:?}");
        };
        for data in [&b"first "[..], b"second "] {
            let part = wire::ResponsePart {
                id: handle.id,
                data: data.to_vec(),
            };
            engine
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::ResponsePart(part)),
                })
                .unwrap();
        }
        let handled = wire::HandledBytes {
            response: b"rest".to_vec(),
            consumed: 3,
            ..wire::HandledBytes::default()
        };
        engine
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Operated(wire::Operated {
                    id: handle.id,
                    error: String::new(),
                    reports: Some(wire::operated::Reports::HandledBytes(handled)),
                })),
            })
            .unwrap();
        engine
    });
    let answered = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        client.operate(EngineOp::HandleBytes {
            connection: 1,
            input: b"GET /health HTTP/1.1\r\n\r\n".to_vec(),
            models: Vec::new(),
            capabilities: Vec::new(),
            stats_json: Vec::new(),
            slots: Vec::new(),
            is_admin: false,
            api_key: None,
            max_request_body: 0,
            max_request_head: 0,
            max_request_id: 0,
            request_id_headers: false,
            trace: 0,
            store: None,
            media: None,
        }),
    )
    .await
    .expect("the engine answers")
    .expect("the command is answered");
    assert!(
        matches!(
            &answered,
            EngineReply::HandledBytes { response, consumed: 3, .. }
                if response.as_slice() == b"first second rest"
        ),
        "{answered:?}"
    );
    answering.join().unwrap();
}

/// An engine's report of what it serves leaves out none of what the request interface
/// requires, and states every page seed as a 32-byte key.
#[test]
fn an_engine_report_without_its_limits_capacity_or_whole_seeds_is_refused() {
    let info = engine_info();
    let reported = wire::EngineInfo {
        limits: Some((&info.limits).into()),
        capacity: Some(info.capacity),
        prefix_seeds: vec![vec![1; 32]],
        ..wire::EngineInfo::default()
    };
    let read = EngineInfo::try_from(reported.clone()).expect("a whole report");
    assert_eq!(read.prefix_seeds, [[1; 32]]);
    assert_eq!(
        EngineInfo::try_from(wire::EngineInfo {
            limits: None,
            ..reported.clone()
        }),
        Err(InfoError::Limits)
    );
    assert_eq!(
        EngineInfo::try_from(wire::EngineInfo {
            capacity: None,
            ..reported.clone()
        }),
        Err(InfoError::Capacity)
    );
    assert_eq!(
        EngineInfo::try_from(wire::EngineInfo {
            prefix_seeds: vec![vec![1; 31]],
            ..reported.clone()
        }),
        Err(InfoError::Seed(31))
    );
    let mut responses = hlse::handler::HostResponses::http_json_default();
    responses.add_unavailable_route(hlse::handler::UnavailableRoute {
        path: "/admin/query".to_owned(),
        message: "query package offline".to_owned(),
    });
    let encoded_responses = serde_json::to_vec(&responses).unwrap();
    let with_responses = EngineInfo::try_from(wire::EngineInfo {
        host_responses: encoded_responses,
        ..reported.clone()
    })
    .expect("valid host_responses JSON decodes");
    assert_eq!(with_responses.host_responses.as_deref(), Some(&responses));
    assert!(matches!(
        EngineInfo::try_from(wire::EngineInfo {
            host_responses: b"{not-json".to_vec(),
            ..reported
        }),
        Err(InfoError::HostResponses(_))
    ));
}

/// A media request of two image keyframes, which states no container of its own.
fn keyframed() -> Request {
    use hlse::request::{Condition, Decode, Media, Role};

    let condition = |role| Condition {
        role,
        frames: 1,
        height: 8,
        width: 8,
        audio_samples: 0,
        decode: Decode::Image {
            resized: (8, 8),
            crop: (0, 0, 8, 8),
        },
        vision: None,
    };
    proto::request::MediaRequest {
        request_id: RequestId(0),
        trace: 0,
        priority: 0,
        media: Media {
            conditions: vec![condition(Role::FirstFrame), condition(Role::LastFrame)],
            ..Media::default()
        },
        cache: Default::default(),
        containers: Vec::new(),
    }
    .into()
}

/// The containers a media request's handler lowered with it ride its submission, one memory
/// file per condition in condition order, as the engine's admission takes them; containers
/// that do not match its conditions in number are refused before it is submitted.
#[tokio::test]
async fn a_media_request_s_containers_ride_its_submission() {
    let (client, engine) = scripted_client(1, |_| Vec::new());
    let mut request = keyframed();
    assert!(
        crate::node::responses::hold_conditions(&mut request, vec![b"first".to_vec()]).is_err()
    );
    crate::node::responses::hold_conditions(
        &mut request,
        vec![b"first".to_vec(), b"last".to_vec()],
    )
    .unwrap();

    let (_stream, _) = client.submit(request, None).await.unwrap();
    let carried = engine
        .media
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    assert_eq!(carried, [b"first".to_vec(), b"last".to_vec()]);
}

/// A handler's ask for the media its request names by URL is answered with them, one memory
/// file per URL in order beside the answer, or with the refusal of the first URL at fault,
/// naming its position.
#[tokio::test]
async fn a_handler_s_media_ask_is_answered_with_the_media_beside_it() {
    let scratch = tempfile::tempdir().unwrap();
    let directory = std::fs::canonicalize(scratch.path()).unwrap();
    std::fs::write(directory.join("first.png"), b"first").unwrap();
    std::fs::write(directory.join("voice.mp3"), b"voice").unwrap();
    let media = Arc::new(
        crate::media::Connector::new(&proto::config::MediaConfig {
            directory: Some(directory.clone()),
            ..proto::config::MediaConfig::default()
        })
        .unwrap(),
    );
    let (client, _engine) = scripted_client(1, |_| Vec::new());
    let ask = |urls: [String; 2]| {
        let mut input = crate::test_support::MEDIA.to_vec();
        for url in urls {
            input.extend_from_slice(url.as_bytes());
            input.push(b'\n');
        }
        client.operate(EngineOp::HandleBytes {
            connection: 1,
            input,
            models: Vec::new(),
            capabilities: Vec::new(),
            stats_json: Vec::new(),
            slots: Vec::new(),
            is_admin: false,
            api_key: None,
            max_request_body: 0,
            max_request_head: 0,
            max_request_id: 0,
            request_id_headers: false,
            trace: 0,
            store: None,
            media: Some(Arc::clone(&media)),
        })
    };
    let response = |reply: Result<EngineReply, String>| match reply {
        Ok(EngineReply::HandledBytes { response, .. }) => response,
        other => panic!("the handler responds, not {other:?}"),
    };
    let shown = directory.display();

    let resolved = ask([
        format!("file://{shown}/first.png"),
        format!("file://{shown}/voice.mp3"),
    ])
    .await;
    assert_eq!(response(resolved), b"firstvoice");

    let refused = ask([
        format!("file://{shown}/first.png"),
        format!("file://{shown}/../secret"),
    ])
    .await;
    let refused = String::from_utf8(response(refused)).unwrap();
    assert!(
        refused.starts_with("REFUSED 1 ") && refused.ends_with("lies outside the media directory"),
        "{refused}"
    );
}

/// The events of one `Events` frame, one step of a request, reach its consumer as one unit:
/// after the first, `same_step` hands out the rest of that frame and nothing of the frame
/// after it, however soon that one arrived, so a response formats each step whole and never
/// joins two.
#[tokio::test]
async fn a_frame_of_events_is_one_step_of_its_stream() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut engine) = linked(supervised(7, &supervision));
    let token = |id: u32| Event::TextToken { id, logprob: None };
    let stepping = std::thread::spawn(move || {
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(to_engine::Kind::Submit(submit)) = frame.kind else {
            panic!("the daemon submits first, not {frame:?}");
        };
        let id = submit.requests[0].id;
        let unit = |events: Vec<Event>| {
            from_engine::Kind::Events(wire::Events {
                events: events
                    .into_iter()
                    .map(|event| event.to_wire(RequestId(id)).0)
                    .collect(),
            })
        };
        let finished = Event::Finished {
            reason: FinishReason::MaxTokens,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 5,
        };
        // Both steps are on the link before the consumer reads the first.
        for kind in [
            from_engine::Kind::Accepted(wire::Accepted {
                request: id,
                scheduler: 0,
                engine_request: id,
                session: None,
                owner: None,
                endpoint: None,
            }),
            unit(vec![token(1), token(2), token(3)]),
            unit(vec![token(4), token(5), finished]),
        ] {
            engine
                .deliver(&wire::FromEngine { kind: Some(kind) })
                .unwrap();
        }
        engine
    });

    let (mut stream, _) = client.submit(request(5), None).await.unwrap();
    let ids = |events: Vec<Event>| -> Vec<Option<u32>> {
        events
            .into_iter()
            .map(|event| match event {
                Event::TextToken { id, .. } => Some(id),
                _ => None,
            })
            .collect()
    };
    let step = |stream: &mut EventStream, first: Event| {
        let mut events = vec![first];
        events.extend(std::iter::from_fn(|| stream.same_step()));
        ids(events)
    };

    let first = stream.recv().await.unwrap();
    assert_eq!(step(&mut stream, first), [Some(1), Some(2), Some(3)]);
    let second = stream.recv().await.unwrap();
    assert_eq!(step(&mut stream, second), [Some(4), Some(5), None]);
    assert!(stream.recv().await.is_none());
    drop(stepping.join().unwrap());
}

/// The deployment fraction an engine receives for `LowerFractions`.
async fn stated_share(share: f64) -> f64 {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut engine) = linked(supervised(7, &supervision));
    let answering = std::thread::spawn(move || {
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        let Some(to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(wire::engine_command::Kind::ResizeCache(resize)),
        })) = frame.kind
        else {
            panic!("the engine receives ResizeCache, not {frame:?}");
        };
        engine
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Operated(wire::Operated {
                    id: resize.id,
                    error: String::new(),
                    reports: None,
                })),
            })
            .unwrap();
        resize.deployment_fraction
    });
    client
        .operate(EngineOp::LowerFractions {
            deployment: share,
            groups: std::collections::BTreeMap::new(),
        })
        .await
        .unwrap();
    answering.join().unwrap()
}

/// Every engine receives its stated GPU fraction directly without any update lend.
#[tokio::test]
async fn lower_fractions_states_the_deployment_share_directly() {
    assert!((stated_share(0.85).await - 0.85).abs() < 1e-12);
    assert!((stated_share(0.95).await - 0.95).abs() < 1e-12);
}

/// An engine that receives `Shutdown` and hangs without closing its link is force-terminated
/// through supervision once `shutdown_timeout` elapses, rather than blocking daemon exit forever.
#[tokio::test]
async fn shutdown_within_forces_termination_when_engine_ignores_shutdown() {
    let stopped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stopped_in_handler = Arc::clone(&stopped);
    let supervision = Supervision::serve(move |engine| {
        assert_eq!(engine, 11);
        stopped_in_handler.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    });
    let (client, mut engine) = linked(supervised(11, &supervision));
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (saw_shutdown, wait_shutdown) = std::sync::mpsc::channel();
    let (release_engine, wait_release) = std::sync::mpsc::channel();
    let hung_engine = std::thread::spawn(move || {
        ready_tx.send(()).unwrap();
        let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
        assert!(
            matches!(
                frame.kind,
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Shutdown(_)),
                }))
            ),
            "expected Shutdown command, got {frame:?}"
        );
        saw_shutdown.send(()).unwrap();
        // Hold the socket open past the shutdown timeout to simulate a deadlocked Engine::close.
        let _ = wait_release.recv();
        drop(engine);
    });
    ready_rx.recv().unwrap();

    let started = std::time::Instant::now();
    let outcome = client
        .shutdown_within(std::time::Duration::from_millis(500))
        .await;
    let elapsed = started.elapsed();

    wait_shutdown
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("engine received Shutdown");
    assert!(
        outcome.is_err(),
        "forced termination after shutdown timeout must report an unclean stop"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "shutdown_within must finish promptly after timeout, took {elapsed:?}"
    );
    assert_eq!(
        stopped.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "supervision must receive exactly one Stop for the hung engine"
    );

    // Dropping the client after forced termination must not re-block.
    drop(client);
    let _ = release_engine.send(());
    hung_engine.join().unwrap();
}

/// A `State::Failed` announcement carrying a structured `Fault` records the fault before
/// publishing `EngineState::Failed`, so waiters observing the failure read the exact fault kind,
/// reason, and device ordinal without racing.
#[tokio::test]
async fn state_announcement_records_structured_fault_before_publishing_failed_state() {
    let supervision = Supervision::serve(|_| Ok(()));
    let (client, mut link) = linked(supervised(7, &supervision));

    let failed = wire::State {
        state: wire::EngineState::Failed as i32,
        info: None,
        error: "CUDA_ERROR_ECC_UNCORRECTABLE on device 3".to_owned(),
        stage: String::new(),
        fault: Some(wire::Fault {
            kind: wire::FaultKind::Device as i32,
            reason: "CUDA_ERROR_ECC_UNCORRECTABLE".to_owned(),
            device: Some(3),
        }),
    };
    link.deliver(&wire::FromEngine {
        kind: Some(wire::from_engine::Kind::State(failed)),
    })
    .unwrap();

    let mut states = client.states();
    states
        .wait_for(|state| matches!(state, EngineState::Failed(_)))
        .await
        .unwrap();

    let fault = client
        .fault()
        .expect("structured fault must be recorded before Failed is published");
    assert_eq!(fault.kind(), proto::process::FaultKind::Device);
    assert_eq!(fault.reason, "CUDA_ERROR_ECC_UNCORRECTABLE");
    assert_eq!(fault.device, Some(3));
}

/// A multi-host replica monitors every peer engine in addition to the scheduler node: a peer
/// failure surfaces through `state_watches` and `observed_fault` even while the scheduler node
/// remains `Serving`, and `terminate` stops and reaps both the scheduler node and the peer.
#[tokio::test]
async fn multi_host_peer_fault_surfaces_through_state_watches_and_terminate_reaps_peer() {
    let stops = Arc::new(Mutex::new(Vec::new()));
    let supervision = {
        let stops = Arc::clone(&stops);
        Supervision::serve(move |engine| {
            lock(&stops).push(engine);
            Ok(())
        })
    };
    let (leader_raw, _leader_link) = linked(supervised(10, &supervision));
    let (peer_raw, mut peer_link) = linked(supervised(11, &supervision));
    let client = leader_raw
        .on_host("host-a")
        .with_peers(vec![peer_raw.on_host("host-b")]);

    let mut watches = client.state_watches();
    assert_eq!(watches.len(), 2);
    assert_eq!(watches[0].0.as_deref(), Some("host-a"));
    assert_eq!(watches[1].0.as_deref(), Some("host-b"));

    // Only the peer host fails with a structured device fault while the scheduler node stays Serving.
    peer_link
        .deliver(&wire::FromEngine {
            kind: Some(wire::from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "peer device fault".to_owned(),
                stage: String::new(),
                fault: Some(wire::Fault {
                    kind: wire::FaultKind::Device as i32,
                    reason: "peer device fault".to_owned(),
                    device: Some(1),
                }),
            })),
        })
        .unwrap();

    watches[1]
        .1
        .wait_for(|state| matches!(state, EngineState::Failed(_)))
        .await
        .unwrap();
    assert_eq!(client.state(), EngineState::Serving);

    let (fault_host, fault) = client
        .observed_fault(Some("host-b"))
        .expect("peer fault must be visible");
    assert_eq!(fault_host.as_deref(), Some("host-b"));
    assert_eq!(fault.kind(), proto::process::FaultKind::Device);
    assert_eq!(fault.device, Some(1));

    // `terminate` must stop and prove the end of BOTH the scheduler node and the peer.
    assert_eq!(client.terminate().await, Ok(()));
    let mut stopped = lock(&stops).clone();
    stopped.sort_unstable();
    assert_eq!(stopped, vec![10, 11]);
}

/// An engine that ends each token request as migratable for a drain: the first `lending` of them
/// with a lend of their positions, the rest without one.
fn draining(lending: usize) -> (EngineClient, ScriptedEngine) {
    let ended = std::sync::atomic::AtomicUsize::new(0);
    scripted_client(1, move |arrival| match arrival {
        Arrival::Submitted(Request::Generation(_)) => {
            let lent = ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst) < lending;
            vec![Event::Migratable {
                cause: proto::request::MigrationCause::Drain,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: lent.then_some(proto::request::Lend {
                    endpoint: None,
                    session: 1,
                    owner: 1,
                    tokens: 4,
                    root: None,
                }),
            }]
        }
        Arrival::Submitted(Request::Media(_)) | Arrival::TakenOver(_) => Vec::new(),
    })
}

/// An engine a request left with a lend stays of use to that request until its continuation
/// lands: `handed_back` resolves only once the request's `Landing` is dropped, a stream dropped
/// without handing its release on releases it itself, and a request that left without a lend
/// needs nothing more of the engine.
#[tokio::test]
async fn an_engine_is_handed_back_once_its_migrated_requests_land() {
    let (client, _engine) = draining(2);
    let (mut stream, _) = client.submit(request(4), None).await.unwrap();
    assert!(matches!(
        until_end(&mut stream).await.last(),
        Some(Event::Migratable { .. })
    ));
    assert_eq!(client.in_flight(), 0);
    // The request left; its continuation has not landed.
    let landing = stream.landing();
    drop(stream);
    let waiting = tokio::time::timeout(std::time::Duration::from_millis(50), client.handed_back());
    assert!(
        waiting.await.is_err(),
        "a request that left has not landed yet"
    );
    drop(landing);
    tokio::time::timeout(std::time::Duration::from_secs(1), client.handed_back())
        .await
        .expect("the engine is handed back once its request landed");

    // A stream dropped without a continuation releases its own request.
    let (mut stream, _) = client.submit(request(4), None).await.unwrap();
    let _ = until_end(&mut stream).await;
    drop(stream);
    tokio::time::timeout(std::time::Duration::from_secs(1), client.handed_back())
        .await
        .expect("a dropped stream's request leaves nothing to land");

    // A request that left without a lend leaves nothing to land, whatever holds its stream.
    let (mut stream, _) = client.submit(request(4), None).await.unwrap();
    let _ = until_end(&mut stream).await;
    let _landing = stream.landing();
    tokio::time::timeout(std::time::Duration::from_secs(1), client.handed_back())
        .await
        .expect("a request that left without a lend needs nothing more of its engine");
}

/// Regression for `#1663`: dropping an `EventStream` after observing `Event::Migratable { lend:
/// Some(_) }` WITHOUT handing it off via `landing()` (or detaching for daemon takeover) MUST send
/// `wire::Cancel` so the lender engine detaches the orphaned standing lend; whereas handing off via
/// `landing()` or `detach()` MUST NOT send a spurious `Cancel`.
#[tokio::test]
async fn abandoned_lent_stream_cancels_on_drop_while_handed_and_detached_streams_do_not() {
    // 1. Abandoned after observing `Event::Migratable { lend: Some(_) }`: dropping the stream
    //    must send `Cancel` after `Consumed(1)`.
    let (client, engine) = draining(1);
    let (mut stream, _) = client.submit(request(4), None).await.unwrap();
    let events = until_end(&mut stream).await;
    assert!(matches!(
        events.last(),
        Some(Event::Migratable { lend: Some(_), .. })
    ));
    drop(stream);
    let commands = commands_until(&engine, |kind| {
        matches!(kind, wire::command::Kind::Cancel(_))
    });
    assert!(
        commands
            .iter()
            .any(|kind| matches!(kind, wire::command::Kind::Cancel(_))),
        "abandoned lent stream must send Cancel on drop: {commands:?}"
    );
    drop(client);

    // 2. Handed off via `landing()` (normal migration) and detached via `detach()` (daemon
    //    takeover): dropping neither stream may send `Cancel`.
    let (client, engine) = draining(2);
    let (mut handed, _) = client.submit(request(4), None).await.unwrap();
    let _ = until_end(&mut handed).await;
    let landing = handed.landing();
    drop(handed);

    let (mut detached, _) = client.submit(request(4), None).await.unwrap();
    let _ = until_end(&mut detached).await;
    detached.detach();
    drop(detached);

    drop(landing);
    // Drop the client so the scripted engine reads every queued command before closing.
    drop(client);
    let commands: Vec<_> = engine
        .commands
        .iter()
        .filter_map(|command| command.kind)
        .collect();
    assert!(
        !commands
            .iter()
            .any(|kind| matches!(kind, wire::command::Kind::Cancel(_))),
        "handed or detached lent streams must never send spurious Cancel: {commands:?}"
    );
}

/// `WriteQueue` bounds async callers via `bulk_permits` and wakes waiting async writers with
/// `BrokenPipe` immediately on `abort()` instead of growing memory unboundedly or hanging.
#[tokio::test]
async fn bounded_write_queue_applies_async_backpressure_and_wakes_on_abort() {
    let queue = Arc::new(WriteQueue::new());
    let mut held = Vec::with_capacity(BULK_WRITE_CAPACITY);
    for _ in 0..BULK_WRITE_CAPACITY {
        held.push(queue.acquire_async(true).await.unwrap());
    }

    let waiter_queue = Arc::clone(&queue);
    let mut waiter = tokio::spawn(async move { waiter_queue.acquire_async(true).await });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(
        !waiter.is_finished(),
        "writer past BULK_WRITE_CAPACITY must suspend asynchronously"
    );

    queue.abort();
    let res = tokio::time::timeout(std::time::Duration::from_secs(2), &mut waiter)
        .await
        .expect("abort must wake backpressured async writer immediately")
        .unwrap();
    assert_eq!(
        res.unwrap_err().kind(),
        std::io::ErrorKind::BrokenPipe,
        "aborted write queue must return BrokenPipe"
    );
    drop(held);
}

/// A burst larger than `EVENT_CHANNEL_CAPACITY` applies bounded backpressure on `engine-reader`
/// without dropping frames or deadlocking when the consumer drains the stream.
#[tokio::test]
async fn bounded_event_channel_applies_backpressure_and_delivers_burst_in_order() {
    let burst = EVENT_CHANNEL_CAPACITY + 64;
    let (client, _engine) = scripted_client(1, move |_| {
        let mut events: Vec<Event> = (0..burst)
            .map(|i| Event::TextToken {
                id: i as u32,
                logprob: None,
            })
            .collect();
        events.push(Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: burst,
        });
        events
    });
    let (mut stream, scheduler) = client.submit(request(burst), None).await.unwrap();
    assert_eq!(scheduler, Some(0));

    let received = tokio::time::timeout(std::time::Duration::from_secs(5), until_end(&mut stream))
        .await
        .expect("backpressured burst must deliver every event without hanging");
    assert_eq!(received.len(), burst + 1);
    for (idx, event) in received.iter().take(burst).enumerate() {
        assert!(
            matches!(event, Event::TextToken { id, .. } if *id == idx as u32),
            "event {idx} out of order: {event:?}"
        );
    }
    assert!(matches!(received.last(), Some(Event::Finished { .. })));
}
