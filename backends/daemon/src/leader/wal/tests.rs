use std::time::Duration;

use proto::request::{PositionLogprobs, SamplingParams, TokenLogprob};

use super::*;
use crate::engine::client::EngineClient;
use crate::engine::hold::GateTarget;
use crate::test_support::{Arrival, scripted_client};

/// A text request of a four-token prompt that generates `max_tokens` tokens.
fn request(max_tokens: usize) -> GenerationRequest {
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
}

/// The migratable end an engine states for `cause`, storing `steps` trajectory steps laid out as
/// `layout`.
fn migratable(cause: MigrationCause, steps: u32, layout: &[u8]) -> Event {
    Event::Migratable {
        cause,
        denoised_steps: steps,
        stored_layout: layout.to_vec(),
        lend: None,
    }
}

/// A finish of `completion_tokens` tokens.
fn finished(completion_tokens: usize) -> Event {
    Event::Finished {
        reason: proto::request::FinishReason::MaxTokens,
        stop_reason: None,
        prompt_tokens: 4,
        completion_tokens,
    }
}

/// An engine of epoch `epoch` that ends every request it is given as migratable for `cause`,
/// storing nothing.
fn migrating(epoch: u64, cause: MigrationCause) -> Arc<EngineClient> {
    Arc::new(scripted_client(epoch, move |_| vec![migratable(cause, 0, &[])]).0)
}

/// A scripted client that generates remaining tokens up to `max_und_tokens` and finishes.
fn client() -> Arc<EngineClient> {
    Arc::new(
        scripted_client(2, |arrival| match arrival {
            Arrival::Submitted(Request::Generation(req)) => {
                let already = req.generated_token_ids.len();
                let remaining = req.max_und_tokens.saturating_sub(already);
                let mut out = Vec::with_capacity(remaining + 2);
                out.push(scheduling());
                for i in 0..remaining {
                    out.push(Event::TextToken {
                        id: u32::from(b'a') + ((already + i) as u32 % 26),
                        logprob: None,
                    });
                }
                out.push(finished(req.max_und_tokens));
                out
            }
            _ => Vec::new(),
        })
        .0,
    )
}

/// A deployment of one replica whose engine `client` is, and that replica's hold, whose target
/// a test changes as the replica's engine is lost and replaced.
fn deployment(client: Arc<EngineClient>) -> (crate::leader::Leader, Arc<AdmissionGate>) {
    let leader = crate::test_support::leader_over("sim-model".into(), vec![client]);
    let hold = Arc::clone(&leader.replicas()[0].hold);
    (leader, hold)
}

/// The scores an engine sends for the prompt positions `positions` (indices into `prompt`),
/// each led by the token it scores.
fn scores(prompt: &[u32], positions: std::ops::Range<usize>) -> Event {
    let scored = prompt[positions].iter().map(|&token_id| PositionLogprobs {
        entries: vec![TokenLogprob {
            token_id,
            logprob: -1.0,
            rank: 1,
        }],
    });
    Event::PromptLogprobs {
        positions: scored.collect(),
    }
}

/// The scheduling of a request that found nothing cached.
fn scheduling() -> Event {
    Event::Scheduled {
        queued_at: 1.0,
        scheduled_at: 2.0,
        cached_tokens: 0,
    }
}

/// The token request the scripted engine `engine` was submitted.
fn submitted(engine: &crate::test_support::ScriptedEngine) -> Box<GenerationRequest> {
    match engine.submitted.try_recv() {
        Ok(Request::Generation(request)) => request,
        other => panic!("the engine took no token request: {other:?}"),
    }
}

/// The lend a prefill replica's engine states at a handoff.
fn lend() -> Lend {
    Lend {
        endpoint: Some("10.0.0.2:7000".to_owned()),
        session: 3,
        owner: 9,
        tokens: 4,
        root: None,
    }
}

/// The events the next image of a daemon exec goes on with: `events` checkpointed as a
/// response's choice crosses the exec, on the replica of `leader` that serves it then
/// ([`RequestEvents::placement`]), encoded and decoded as the checkpoint carries it
/// (`node::choices::ChoiceSnapshot`), and taken over on that replica.
fn across_exec(leader: &crate::leader::Leader, events: &mut RequestEvents) -> RequestEvents {
    use crate::node::choices::ChoiceSnapshot;

    let replica = events
        .placement(&leader.replicas())
        .expect("a replica of the deployment serves the request")
        .expect("an open request is placed");
    let snapshot = events
        .checkpoint(replica)
        .expect("an open request checkpoints");
    let encoded = service::msgpack::encode(&snapshot).unwrap();
    let snapshot: ChoiceSnapshot = service::msgpack::decode_lenient(&encoded).unwrap();
    let record = snapshot
        .record
        .as_deref()
        .map(|bytes| Request::from_wire(prost::Message::decode(bytes).unwrap()).unwrap());
    leader
        .take_over(
            snapshot.replica,
            RequestId(snapshot.engine_request),
            snapshot.consumed,
            record,
            &snapshot.continuity,
        )
        .unwrap()
}

/// The tokens `events` delivers until its terminal event, which it returns, reading each step
/// as a response does (`node::responses`): its first event, then the rest of its unit. Fails
/// when the request ends without a terminal event or delivers nothing for five seconds.
async fn read_to_end(events: &mut RequestEvents, tokens: &mut Vec<u32>) -> Event {
    let mut take = |event: Event| match event {
        Event::TextToken { id, .. } => {
            tokens.push(id);
            None
        }
        event if event.is_terminal() => Some(event),
        _ => None,
    };
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("the request goes on")
            .expect("the request ends with a terminal event");
        if let Some(end) = take(event) {
            return end;
        }
        while let Some(event) = events.same_step() {
            if let Some(end) = take(event) {
                return end;
            }
        }
    }
}

/// Regression test (`HANDOFF.md:351`, misjudgment 1): during an epoch update that routes only
/// part of traffic to the target epoch, an untrusted rollback of the target epoch must terminate
/// ONLY streams that emitted untrusted tokens on the target epoch — never requests staying on
/// the previous epoch (whether pre-trial or post-trial arrivals) and never target-epoch streams
/// that emitted zero tokens before migrating back. A late buffered token arriving from the
/// rolled-back target epoch must also be intercepted as an error instead of escaping.
#[tokio::test]
async fn epoch_trial_rollback_preserves_streams_running_on_previous_epoch() {
    use std::sync::mpsc;

    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());

    struct InteractiveEngine {
        client: Arc<EngineClient>,
        tx: mpsc::Sender<(u64, Vec<Event>)>,
        accepted: tokio::sync::mpsc::UnboundedReceiver<u64>,
        reader_thread: std::thread::JoinHandle<()>,
        writer_thread: std::thread::JoinHandle<()>,
    }

    // Scripted interactive engine helper: delivers tokens on demand per submitted request using
    // separate blocking reader/writer threads over a Unix socket pair.
    fn interactive_engine(epoch: u64) -> InteractiveEngine {
        use std::os::unix::net::UnixStream;
        use std::path::Path;

        use proto::request::wire::{self, from_engine, to_engine};
        use service::Connection;

        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let reader = Connection::new(daemon_sock.try_clone().unwrap()).unwrap();
        let writer = Connection::new(daemon_sock).unwrap();
        let mut engine_reader = Connection::new(engine_sock.try_clone().unwrap()).unwrap();
        let engine_writer = Arc::new(Mutex::new(Connection::new(engine_sock).unwrap()));

        let (cmd_tx, cmd_rx) = mpsc::channel::<(u64, Vec<Event>)>();
        let (acc_tx, acc_rx) = tokio::sync::mpsc::unbounded_channel::<u64>();
        let writer_for_reader = Arc::clone(&engine_writer);
        let reader_thread = std::thread::spawn(move || {
            while let Ok(msg) = engine_reader.recv_next::<wire::ToEngine>() {
                if let Some(to_engine::Kind::Submit(sub)) = msg.kind {
                    for req in sub.requests {
                        let id = req.id;
                        let delivered = writer_for_reader
                            .lock()
                            .unwrap()
                            .deliver(&wire::FromEngine {
                                kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                                    request: id,
                                    scheduler: 0,
                                    engine_request: id,
                                    session: None,
                                    owner: None,
                                    endpoint: None,
                                })),
                            })
                            .is_ok();
                        if !delivered {
                            return;
                        }
                        let _ = acc_tx.send(id);
                    }
                }
            }
        });
        let writer_thread = std::thread::spawn(move || {
            while let Ok((req_id, evs)) = cmd_rx.recv() {
                let wire_evs = evs
                    .into_iter()
                    .map(|e| e.to_wire(RequestId(req_id)).0)
                    .collect();
                if engine_writer
                    .lock()
                    .unwrap()
                    .deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events { events: wire_evs })),
                    })
                    .is_err()
                {
                    return;
                }
            }
        });
        let client = Arc::new(
            crate::engine::client::EngineClient::new(
                reader,
                writer,
                epoch,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: epoch,
                    processes: crate::engine::ProcessSocket::new(
                        service::Endpoint::unix(Path::new("/nonexistent/test.sock")),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        InteractiveEngine {
            client,
            tx: cmd_tx,
            accepted: acc_rx,
            reader_thread,
            writer_thread,
        }
    }

    let InteractiveEngine {
        client: old_engine,
        tx: old_tx,
        accepted: mut old_acc,
        reader_thread: old_reader,
        writer_thread: old_writer,
    } = interactive_engine(1);
    let InteractiveEngine {
        client: trial_engine,
        tx: trial_tx,
        accepted: mut trial_acc,
        reader_thread: trial_reader,
        writer_thread: trial_writer,
    } = interactive_engine(2);

    let old_hold = Arc::new(AdmissionGate::new());
    old_hold.set_target(GateTarget::Engine(Arc::clone(&old_engine)));
    let trial_hold = Arc::new(AdmissionGate::new());
    trial_hold.set_target(GateTarget::Engine(Arc::clone(&trial_engine)));

    let old_migrator = Migrator::new(Arc::clone(&old_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        0,
    );
    let trial_migrator = Migrator::new(Arc::clone(&trial_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        1,
    );

    // 1. Existing stream on previous epoch 1 emits a pre-trial token.
    let (mut old_pre, _) = old_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    let old_pre_id = tokio::time::timeout(Duration::from_secs(2), old_acc.recv())
        .await
        .expect("old_pre accepted")
        .unwrap();
    old_tx
        .send((
            old_pre_id,
            vec![
                scheduling(),
                Event::TextToken {
                    id: 101,
                    logprob: None,
                },
            ],
        ))
        .unwrap();
    assert!(matches!(
        old_pre.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        old_pre.recv().await,
        Some(Event::TextToken { id: 101, .. })
    ));

    // 2. Enter split-traffic epoch 2 trial.
    wal.enter_trial(10, TrialScope::Epoch { epoch: 2 });

    // 3. During epoch 2 trial:
    //    - `old_pre` (still on epoch 1) emits token 102.
    //    - `old_post` arrives on epoch 1 during split traffic and emits token 301.
    //    - `trial_emitted` arrives on epoch 2 and emits untrusted token 201.
    //    - `trial_zero` arrives on epoch 2, only receives `Scheduled` (0 tokens emitted).
    //    - `trial_late` arrives on epoch 2, receives `Scheduled`, then gets a late buffered token
    //      after rollback settles.
    old_tx
        .send((
            old_pre_id,
            vec![Event::TextToken {
                id: 102,
                logprob: None,
            }],
        ))
        .unwrap();
    assert!(matches!(
        old_pre.recv().await,
        Some(Event::TextToken { id: 102, .. })
    ));

    let (mut old_post, _) = old_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    let old_post_id = tokio::time::timeout(Duration::from_secs(2), old_acc.recv())
        .await
        .expect("old_post accepted")
        .unwrap();
    old_tx
        .send((
            old_post_id,
            vec![
                scheduling(),
                Event::TextToken {
                    id: 301,
                    logprob: None,
                },
            ],
        ))
        .unwrap();
    assert!(matches!(
        old_post.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        old_post.recv().await,
        Some(Event::TextToken { id: 301, .. })
    ));

    let (mut trial_emitted, _) = trial_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    let trial_emitted_id = tokio::time::timeout(Duration::from_secs(2), trial_acc.recv())
        .await
        .expect("trial_emitted accepted")
        .unwrap();
    trial_tx
        .send((
            trial_emitted_id,
            vec![
                scheduling(),
                Event::TextToken {
                    id: 201,
                    logprob: None,
                },
            ],
        ))
        .unwrap();
    assert!(matches!(
        trial_emitted.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        trial_emitted.recv().await,
        Some(Event::TextToken { id: 201, .. })
    ));

    let (mut trial_zero, _) = trial_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    let trial_zero_id = tokio::time::timeout(Duration::from_secs(2), trial_acc.recv())
        .await
        .expect("trial_zero accepted")
        .unwrap();
    trial_tx.send((trial_zero_id, vec![scheduling()])).unwrap();
    assert!(matches!(
        trial_zero.recv().await,
        Some(Event::Scheduled { .. })
    ));

    let (mut trial_late, _) = trial_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    let trial_late_id = tokio::time::timeout(Duration::from_secs(2), trial_acc.recv())
        .await
        .expect("trial_late accepted")
        .unwrap();
    trial_tx.send((trial_late_id, vec![scheduling()])).unwrap();
    assert!(matches!(
        trial_late.recv().await,
        Some(Event::Scheduled { .. })
    ));

    // 4. Untrusted rollback of epoch 2 terminates ONLY `trial_emitted`.
    let terminated =
        wal.terminate_untrusted_streams(10, TrialScope::Epoch { epoch: 2 }, "epoch 2 NaN");
    assert_eq!(terminated, vec![trial_emitted.wal_id()]);
    assert_eq!(wal.active_trial(), None);

    match tokio::time::timeout(Duration::from_secs(2), trial_emitted.recv())
        .await
        .expect("trial_emitted terminates")
    {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("epoch 2") && message.contains("epoch 2 NaN"),
                "{message}"
            );
        }
        other => panic!("expected terminal Event::Error for trial_emitted, got {other:?}"),
    }

    // Both streams on previous epoch 1 continue uninterrupted to completion.
    old_tx
        .send((
            old_pre_id,
            vec![
                Event::TextToken {
                    id: 103,
                    logprob: None,
                },
                finished(3),
            ],
        ))
        .unwrap();
    old_tx
        .send((
            old_post_id,
            vec![
                Event::TextToken {
                    id: 302,
                    logprob: None,
                },
                finished(2),
            ],
        ))
        .unwrap();
    assert!(matches!(
        old_pre.recv().await,
        Some(Event::TextToken { id: 103, .. })
    ));
    assert!(matches!(old_pre.recv().await, Some(Event::Finished { .. })));
    assert!(matches!(
        old_post.recv().await,
        Some(Event::TextToken { id: 302, .. })
    ));
    assert!(matches!(
        old_post.recv().await,
        Some(Event::Finished { .. })
    ));

    // `trial_zero` emitted zero tokens on epoch 2, so draining back to epoch 1 succeeds cleanly.
    trial_hold.set_target(GateTarget::Engine(Arc::clone(&old_engine)));
    trial_tx
        .send((
            trial_zero_id,
            vec![migratable(MigrationCause::Drain, 0, &[])],
        ))
        .unwrap();
    let migrated_zero_task = tokio::spawn(async move {
        let mut out = Vec::new();
        while let Some(ev) = trial_zero.recv().await {
            let terminal = ev.is_terminal();
            out.push(ev);
            if terminal {
                break;
            }
        }
        out
    });
    let zero_on_old = tokio::time::timeout(Duration::from_secs(2), old_acc.recv())
        .await
        .expect("trial_zero migrated onto old_engine")
        .unwrap();
    old_tx
        .send((
            zero_on_old,
            vec![
                scheduling(),
                Event::TextToken {
                    id: 401,
                    logprob: None,
                },
                finished(1),
            ],
        ))
        .unwrap();
    let zero_events = tokio::time::timeout(Duration::from_secs(2), migrated_zero_task)
        .await
        .expect("trial_zero finished")
        .unwrap();
    assert!(matches!(
        zero_events.as_slice(),
        [Event::TextToken { id: 401, .. }, Event::Finished { .. }]
    ));

    // A late socket-buffered token arriving from rolled-back epoch 2 is rejected as an error
    // rather than delivered to the client.
    trial_tx
        .send((
            trial_late_id,
            vec![Event::TextToken {
                id: 999,
                logprob: None,
            }],
        ))
        .unwrap();
    match tokio::time::timeout(Duration::from_secs(2), trial_late.recv())
        .await
        .expect("late epoch 2 token intercepted")
    {
        Some(Event::Error { message }) => {
            assert!(message.contains("epoch 2"), "{message}");
        }
        other => panic!("expected Event::Error intercepting late epoch 2 token, got {other:?}"),
    }

    assert_eq!(wal.active_count(), 0);
    drop(old_tx);
    drop(trial_tx);
    old_engine.detach();
    trial_engine.detach();
    let _ = old_reader.join();
    let _ = old_writer.join();
    let _ = trial_reader.join();
    let _ = trial_writer.join();
}

/// Regression test (`HANDOFF.md:351`, misjudgment 2): requests arriving *after* `enter_trial`
/// (in both generation and epoch trials), as well as target-epoch requests that emitted a token
/// between target activation and `enter_trial` (or rolled back before `enter_trial`), must all be
/// terminated on an untrusted rollback, while streams with zero untrusted tokens survive.
#[tokio::test]
async fn post_trial_arrivals_and_pre_enter_epoch_tokens_terminate_on_untrusted_rollback() {
    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());

    // --- Part A: Generation trial on epoch 1 ---
    let (gen_engine, _) = scripted_client(1, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 11,
                logprob: None,
            },
            Event::TextToken {
                id: 12,
                logprob: None,
            },
            finished(2),
        ]
    });
    let gen_hold = Arc::new(AdmissionGate::new());
    gen_hold.set_target(GateTarget::Engine(Arc::new(gen_engine)));
    let gen_migrator = Migrator::new(Arc::clone(&gen_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        0,
    );

    // Pre-trial request consumes token 11 before `enter_trial`, then emits nothing during trial.
    let (mut pre_clean, _) = gen_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        pre_clean.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        pre_clean.recv().await,
        Some(Event::TextToken { id: 11, .. })
    ));

    wal.enter_trial(20, TrialScope::Generation { epoch: 1 });

    // Post-trial arrival #1 emits a trial token on epoch 1 -> MUST be terminated.
    let (mut post_emitted, _) = gen_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        post_emitted.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        post_emitted.recv().await,
        Some(Event::TextToken { id: 11, .. })
    ));

    // Post-trial arrival #2 receives only `Scheduled` (0 tokens emitted) -> MUST survive.
    let (mut post_zero, _) = gen_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        post_zero.recv().await,
        Some(Event::Scheduled { .. })
    ));

    let terminated =
        wal.terminate_untrusted_streams(20, TrialScope::Generation { epoch: 1 }, "gen trial NaN");
    assert_eq!(terminated, vec![post_emitted.wal_id()]);

    assert!(matches!(
        post_emitted.recv().await,
        Some(Event::Error { .. })
    ));
    // `pre_clean` and `post_zero` finish cleanly on the kept generation.
    assert!(matches!(
        pre_clean.recv().await,
        Some(Event::TextToken { id: 12, .. })
    ));
    assert!(matches!(
        pre_clean.recv().await,
        Some(Event::Finished { .. })
    ));
    assert!(matches!(
        post_zero.recv().await,
        Some(Event::TextToken { id: 11, .. })
    ));
    assert!(matches!(
        post_zero.recv().await,
        Some(Event::TextToken { id: 12, .. })
    ));
    assert!(matches!(
        post_zero.recv().await,
        Some(Event::Finished { .. })
    ));

    // --- Part B: Epoch 2 trial catches BOTH pre-`enter_trial` and post-`enter_trial` emissions ---
    let (epoch2_engine, _) = scripted_client(2, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 41,
                logprob: None,
            },
            Event::TextToken {
                id: 42,
                logprob: None,
            },
            finished(2),
        ]
    });
    let epoch2_hold = Arc::new(AdmissionGate::new());
    epoch2_hold.set_target(GateTarget::Engine(Arc::new(epoch2_engine)));
    let epoch2_migrator = Migrator::new(Arc::clone(&epoch2_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        1,
    );

    // Emitted on epoch 2 after target activation, BEFORE `enter_trial`.
    let (mut early_epoch2, _) = epoch2_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        early_epoch2.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        early_epoch2.recv().await,
        Some(Event::TextToken { id: 41, .. })
    ));

    wal.enter_trial(21, TrialScope::Epoch { epoch: 2 });

    // Arrived AFTER `enter_trial` on epoch 2 and emitted token 41.
    let (mut late_epoch2, _) = epoch2_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        late_epoch2.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        late_epoch2.recv().await,
        Some(Event::TextToken { id: 41, .. })
    ));

    let terminated_epoch2 =
        wal.terminate_untrusted_streams(21, TrialScope::Epoch { epoch: 2 }, "epoch 2 fault");
    assert_eq!(terminated_epoch2.len(), 2);
    assert!(terminated_epoch2.contains(&early_epoch2.wal_id()));
    assert!(terminated_epoch2.contains(&late_epoch2.wal_id()));
    assert!(matches!(
        early_epoch2.recv().await,
        Some(Event::Error { .. })
    ));
    assert!(matches!(
        late_epoch2.recv().await,
        Some(Event::Error { .. })
    ));

    // --- Part C: Epoch 3 rolls back BEFORE `enter_trial` ever runs ---
    let (epoch3_engine, _) = scripted_client(3, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 51,
                logprob: None,
            },
            finished(1),
        ]
    });
    let epoch3_hold = Arc::new(AdmissionGate::new());
    epoch3_hold.set_target(GateTarget::Engine(Arc::new(epoch3_engine)));
    let epoch3_migrator = Migrator::new(Arc::clone(&epoch3_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        2,
    );
    let (mut pre_trial_epoch3, _) = epoch3_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        pre_trial_epoch3.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        pre_trial_epoch3.recv().await,
        Some(Event::TextToken { id: 51, .. })
    ));

    let terminated_epoch3 =
        wal.terminate_untrusted_streams(22, TrialScope::Epoch { epoch: 3 }, "epoch 3 early fault");
    assert_eq!(terminated_epoch3, vec![pre_trial_epoch3.wal_id()]);
    assert!(matches!(
        pre_trial_epoch3.recv().await,
        Some(Event::Error { .. })
    ));
    assert_eq!(wal.active_count(), 0);
}

/// Regression test (`#2384` P1-1): `keep()` closes the TOCTOU window between `pends()` and
/// delivering an `Event::TextToken` for both `TrialScope::Generation` (entry already marked
/// `terminated_reason` after passing `take_wal_termination`) and `TrialScope::Epoch` (zero-token
/// stream whose serving target epoch rolled back before `keep()` acquired `entry`).
#[tokio::test]
async fn keep_intercepts_text_token_racing_with_untrusted_rollback_without_leaking() {
    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::with_recording(
        crate::leader::replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
        true,
    ));

    // Path B (`TrialScope::Generation`): stream already emitted a trial token on epoch 1, then
    // `terminate_untrusted_streams` marks `terminated_reason` before `deliver(TextToken)` runs.
    let (gen_engine, _) = scripted_client(1, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 11,
                logprob: None,
            },
            Event::TextToken {
                id: 12,
                logprob: None,
            },
        ]
    });
    let gen_hold = Arc::new(AdmissionGate::new());
    gen_hold.set_target(GateTarget::Engine(Arc::new(gen_engine)));
    let gen_migrator = Migrator::new(Arc::clone(&gen_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        0,
    );
    let (mut gen_events, _) = gen_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        gen_events.recv().await,
        Some(Event::Scheduled { .. })
    ));
    wal.enter_trial(30, TrialScope::Generation { epoch: 1 });
    assert!(matches!(
        gen_events.recv().await,
        Some(Event::TextToken { id: 11, .. })
    ));

    let terminated =
        wal.terminate_untrusted_streams(30, TrialScope::Generation { epoch: 1 }, "race gen NaN");
    assert_eq!(terminated, vec![gen_events.wal_id()]);

    // Simulate a `TextToken` that already passed `take_wal_termination()` / `pends()` before
    // `terminate_untrusted_streams` ran: `deliver()` must intercept it as `Event::Error` without
    // appending token 777 or leaking it to the consumer.
    match gen_events.deliver(Some(Event::TextToken {
        id: 777,
        logprob: None,
    })) {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("epoch 1") && message.contains("race gen NaN"),
                "{message}"
            );
        }
        other => {
            panic!("expected Event::Error intercepting racing generation token, got {other:?}")
        }
    }
    assert_eq!(wal.active_count(), 0);

    // Path A (`TrialScope::Epoch`): zero-token stream on target epoch 2; rollback completes first
    // (leaving `terminated_reason == None` because 0 tokens were emitted), and a `TextToken` that
    // already passed `pends()` enters `deliver()` -> `keep()`. The post-unlock re-check of
    // `rolled_back_epoch_reason()` must intercept it as `Event::Error` without leaking or
    // recording replay rows.
    let epoch_replay = Arc::new(ReplayBuffer::with_recording(
        crate::leader::replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
        true,
    ));
    let (epoch2_engine, _) = scripted_client(2, |_| vec![scheduling()]);
    let epoch2_hold = Arc::new(AdmissionGate::new());
    epoch2_hold.set_target(GateTarget::Engine(Arc::new(epoch2_engine)));
    let epoch2_migrator = Migrator::new(Arc::clone(&epoch2_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&epoch_replay),
        1,
    );
    let (mut epoch_events, _) = epoch2_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        epoch_events.recv().await,
        Some(Event::Scheduled { .. })
    ));

    let terminated_epoch =
        wal.terminate_untrusted_streams(31, TrialScope::Epoch { epoch: 2 }, "race epoch NaN");
    assert!(
        terminated_epoch.is_empty(),
        "zero-token stream was not yet marked during scan"
    );
    assert_eq!(
        wal.cursor(epoch_events.wal_id()).unwrap().terminated_reason,
        None
    );

    match epoch_events.deliver(Some(Event::TextToken {
        id: 888,
        logprob: None,
    })) {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("epoch 2") && message.contains("race epoch NaN"),
                "{message}"
            );
        }
        other => panic!("expected Event::Error intercepting racing epoch-2 token, got {other:?}"),
    }
    assert_eq!(wal.active_count(), 0);
    assert!(
        epoch_replay.is_empty(),
        "intercepted token from rolled-back untrusted epoch must not pollute ReplayBuffer"
    );
}

/// Regression test (`#2384` P1-2): a stream that emits a token on target epoch 2 before
/// `enter_trial` and then migrates back to previous epoch 1 and emits another token before
/// `terminate_untrusted_streams(Epoch { epoch: 2 })` runs must keep `highest_emitted_epoch == 2`
/// and still terminate cleanly, while a sibling stream that stayed on epoch 1 continues intact.
#[tokio::test]
async fn pre_enter_trial_epoch_token_survives_migration_back_to_previous_epoch_and_terminates() {
    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());

    let (old_engine, _) = scripted_client(1, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 101,
                logprob: None,
            },
            Event::TextToken {
                id: 102,
                logprob: None,
            },
            finished(2),
        ]
    });
    let old_engine = Arc::new(old_engine);
    let (target_engine, _) = scripted_client(2, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 201,
                logprob: None,
            },
            migratable(MigrationCause::Drain, 0, &[]),
        ]
    });
    let target_engine = Arc::new(target_engine);

    let old_hold = Arc::new(AdmissionGate::new());
    old_hold.set_target(GateTarget::Engine(Arc::clone(&old_engine)));
    let target_hold = Arc::new(AdmissionGate::new());
    target_hold.set_target(GateTarget::Engine(Arc::clone(&target_engine)));

    let old_migrator = Migrator::new(Arc::clone(&old_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        0,
    );
    let target_migrator = Migrator::new(Arc::clone(&target_hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        1,
    );

    // Sibling stream staying exclusively on previous epoch 1.
    let (mut old_only, _) = old_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        old_only.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        old_only.recv().await,
        Some(Event::TextToken { id: 101, .. })
    ));

    // Target stream emits token 201 on epoch 2 BEFORE `enter_trial` (`active_trial == None`).
    let (mut migrated_back, _) = target_migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(
        migrated_back.recv().await,
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        migrated_back.recv().await,
        Some(Event::TextToken { id: 201, .. })
    ));
    assert_eq!(wal.active_trial(), None);

    // Target epoch 2 drains back to epoch 1, and the stream emits token 101 on epoch 1 BEFORE
    // `settle_rolled_back_trial` runs.
    target_hold.set_target(GateTarget::Engine(Arc::clone(&old_engine)));
    assert!(matches!(
        migrated_back.recv().await,
        Some(Event::TextToken { id: 101, .. })
    ));
    assert_eq!(
        wal.cursor(migrated_back.wal_id())
            .unwrap()
            .highest_emitted_epoch,
        Some(2),
        "emitting on older epoch 1 must not overwrite highest_emitted_epoch == 2"
    );

    // Untrusted rollback of epoch 2 still catches `migrated_back` and spares `old_only`.
    let terminated =
        wal.terminate_untrusted_streams(40, TrialScope::Epoch { epoch: 2 }, "early epoch 2 fault");
    assert_eq!(terminated, vec![migrated_back.wal_id()]);

    match migrated_back.recv().await {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("epoch 2") && message.contains("early epoch 2 fault"),
                "{message}"
            );
        }
        other => panic!("expected Event::Error terminating migrated_back, got {other:?}"),
    }

    assert!(matches!(
        old_only.recv().await,
        Some(Event::TextToken { id: 102, .. })
    ));
    assert!(matches!(
        old_only.recv().await,
        Some(Event::Finished { .. })
    ));
    assert_eq!(wal.active_count(), 0);
}

#[tokio::test]
async fn a_drained_engines_request_continues_on_the_next_engine() {
    let hold = Arc::new(AdmissionGate::new());
    let (first, _) = scripted_client(1, |_| {
        let mut out = vec![scheduling()];
        for i in 0..5u32 {
            out.push(Event::TextToken {
                id: u32::from(b'a') + i,
                logprob: None,
            });
        }
        out.push(migratable(MigrationCause::Drain, 0, &[]));
        out
    });
    let first = Arc::new(first);
    hold.set_target(GateTarget::Engine(Arc::clone(&first)));
    let migrator = Migrator::new(Arc::clone(&hold), 0, None);
    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(request(200))), None, None)
        .await
        .unwrap();

    let (mut tokens, mut scheduled) = (0, 0);
    while tokens < 5 {
        match events.recv().await {
            Some(Event::TextToken { .. }) => tokens += 1,
            Some(Event::Scheduled { .. }) => scheduled += 1,
            Some(_) => {}
            None => panic!("the request ended before its engine drained"),
        }
    }
    hold.set_target(GateTarget::Engine(client()));

    let finished = loop {
        match events.recv().await {
            Some(Event::TextToken { .. }) => tokens += 1,
            Some(Event::Scheduled { .. }) => scheduled += 1,
            Some(event @ Event::Finished { .. }) => break event,
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended without a finish"),
        }
    };
    assert_eq!(tokens, 200);
    assert_eq!(scheduled, 1, "the resumed scheduling is not repeated");
    assert!(
        matches!(
            finished,
            Event::Finished {
                prompt_tokens: 4,
                completion_tokens: 200,
                ..
            }
        ),
        "{finished:?}"
    );
}

#[tokio::test]
async fn a_request_that_leaves_in_its_prefill_receives_every_prompt_score_once() {
    let prompt: Vec<u32> = b"abcdefgh".iter().copied().map(u32::from).collect();

    let hold = Arc::new(AdmissionGate::new());
    let sent = prompt.clone();
    let (first, _) = scripted_client(1, move |_| {
        vec![
            scheduling(),
            scores(&sent, 1..3),
            scores(&sent, 3..5),
            migratable(MigrationCause::Drain, 0, &[]),
        ]
    });
    let first = Arc::new(first);
    hold.set_target(GateTarget::Engine(Arc::clone(&first)));
    let mut asking = request(1);
    asking.prompt_token_ids = prompt.clone();
    asking.sampling.return_prompt_logprobs = true;
    asking.sampling.n_prompt_logprobs = 2;
    let migrator = Migrator::new(Arc::clone(&hold), 0, None);
    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(asking)), None, None)
        .await
        .unwrap();

    let sent = prompt.clone();
    let (next, next_engine) = scripted_client(2, move |arrival| {
        let asks = matches!(
            arrival,
            Arrival::Submitted(Request::Generation(request))
                if request.sampling.prompt_logprobs_requested()
        );
        let mut events = vec![scheduling()];
        if asks {
            events.extend([
                scores(&sent, 1..4),
                scores(&sent, 4..7),
                scores(&sent, 7..8),
            ]);
        }
        events.push(Event::TextToken {
            id: u32::from(b'z'),
            logprob: None,
        });
        events.push(finished(1));
        events
    });
    hold.set_target(GateTarget::Engine(Arc::new(next)));

    let mut received = Vec::new();
    let mut generated = Vec::new();
    let mut finish_reason = None;
    while let Some(event) = events.recv().await {
        match &event {
            Event::PromptLogprobs { positions } => {
                let leading = positions
                    .iter()
                    .map(|position| position.entries[0].token_id);
                received.extend(leading);
            }
            Event::TextToken { id, .. } => generated.push(*id),
            Event::Finished { reason, .. } => finish_reason = Some(reason.clone()),
            _ => {}
        }
        if event.is_terminal() {
            break;
        }
    }

    assert_eq!(received, prompt[1..], "every position once, in order");
    assert_eq!(generated, vec![u32::from(b'z')]);
    assert_eq!(finish_reason, Some(proto::request::FinishReason::MaxTokens));
    let continued = submitted(&next_engine);
    assert!(continued.generated_token_ids.is_empty());
    assert_eq!(continued.sampling.n_prompt_logprobs, 2);
    assert!(continued.sampling.return_prompt_logprobs);
}

#[tokio::test]
async fn a_request_that_generated_a_token_asks_no_prompt_scores_again() {
    let prompt: Vec<u32> = b"abcd".iter().copied().map(u32::from).collect();
    let hold = Arc::new(AdmissionGate::new());
    let sent = prompt.clone();
    let (first, _) = scripted_client(1, move |_| {
        vec![
            scheduling(),
            scores(&sent, 1..4),
            Event::TextToken {
                id: u32::from(b'y'),
                logprob: None,
            },
            migratable(MigrationCause::Drain, 0, &[]),
        ]
    });
    let first = Arc::new(first);
    hold.set_target(GateTarget::Engine(Arc::clone(&first)));
    let mut asking = request(2);
    asking.prompt_token_ids = prompt;
    asking.sampling.return_prompt_logprobs = true;
    let migrator = Migrator::new(Arc::clone(&hold), 0, None);
    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(asking)), None, None)
        .await
        .unwrap();
    let (next, next_engine) = scripted_client(2, |_| {
        vec![
            Event::TextToken {
                id: u32::from(b'z'),
                logprob: None,
            },
            finished(2),
        ]
    });
    hold.set_target(GateTarget::Engine(Arc::new(next)));

    let mut scored = 0;
    loop {
        match events.recv().await {
            Some(Event::PromptLogprobs { positions }) => scored += positions.len(),
            Some(event) if event.is_terminal() => break,
            Some(_) => {}
            None => panic!("the request ended without a finish"),
        }
    }
    assert_eq!(scored, 3);
    let continued = submitted(&next_engine);
    assert_eq!(continued.generated_token_ids, [u32::from(b'y')]);
    assert!(!continued.sampling.prompt_logprobs_requested());
}

#[tokio::test]
async fn a_resumed_stream_keeps_the_scheduling_its_consumer_never_read() {
    let lost = migrating(1, MigrationCause::Loss);
    let (leader, hold) = deployment(Arc::clone(&lost));
    let (mut events, _) = leader
        .submit(Request::Generation(Box::new(request(1))))
        .await
        .unwrap();

    let scheduling = || Event::Scheduled {
        queued_at: 1.0,
        scheduled_at: 2.0,
        cached_tokens: 0,
    };
    let (next, _) = scripted_client(1, move |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: u32::from(b'a'),
                logprob: None,
            },
            finished(1),
        ]
    });
    hold.set_target(GateTarget::Engine(Arc::new(next)));
    assert!(
        matches!(events.recv().await, Some(Event::Scheduled { .. })),
        "the next engine's scheduling is the first the consumer reads, not a repeat"
    );
    assert!(matches!(events.recv().await, Some(Event::TextToken { .. })));
    assert!(matches!(events.recv().await, Some(Event::Finished { .. })));
}

#[tokio::test]
async fn a_lost_engines_request_waits_through_a_slow_relaunch() {
    let lost = migrating(1, MigrationCause::Loss);
    let (leader, hold) = deployment(Arc::clone(&lost));
    let (mut events, _) = leader
        .submit(Request::Generation(Box::new(request(8))))
        .await
        .unwrap();
    hold.set_target(GateTarget::Waiting);

    tokio::time::pause();
    let waiting = tokio::spawn(async move {
        let first = events.recv().await;
        (first, events)
    });
    tokio::time::sleep(Duration::from_secs(600)).await;
    assert!(
        !waiting.is_finished(),
        "the request stopped waiting while the deployment had no engine"
    );

    tokio::time::resume();
    hold.set_target(GateTarget::Engine(client()));
    let (first, mut events) = waiting.await.unwrap();
    let mut tokens = usize::from(matches!(first, Some(Event::TextToken { .. })));
    let finished = loop {
        match events.recv().await {
            Some(Event::TextToken { .. }) => tokens += 1,
            Some(event @ Event::Finished { .. }) => break event,
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended without a finish"),
        }
    };
    assert_eq!(tokens, 8);
    assert!(
        matches!(
            finished,
            Event::Finished {
                completion_tokens: 8,
                ..
            }
        ),
        "{finished:?}"
    );
}

#[tokio::test]
async fn losses_and_failed_transfers_beyond_the_limit_fail_the_request() {
    for cause in [MigrationCause::Loss, MigrationCause::Transfer] {
        let hold = Arc::new(AdmissionGate::new());
        hold.set_target(GateTarget::Engine(migrating(1, cause)));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(8))), None, None)
            .await
            .unwrap();
        match events.recv().await {
            Some(Event::Error { message }) => {
                assert!(message.contains("failed 1 times"), "{cause:?}: {message}")
            }
            other => panic!("expected the {cause:?} to fail the request, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn a_request_taken_over_without_its_record_fails_on_a_migratable_end() {
    let (client, _engine) = scripted_client(1, |arrival| match arrival {
        Arrival::TakenOver(RequestId(5)) => vec![migratable(MigrationCause::Drain, 0, &[])],
        Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
    });
    let stream = client.take_over(RequestId(5), 0).unwrap();
    let migrator = Migrator::new(Arc::new(AdmissionGate::new()), 0, None);
    let mut events = migrator
        .take_over(Some(stream), 0, None, &RequestCheckpoint::default())
        .unwrap();
    assert!(matches!(events.recv().await, Some(Event::Error { .. })));
}

#[tokio::test]
async fn a_lost_engines_request_continues_from_its_record() {
    let token = |letter: u8| Event::TextToken {
        id: u32::from(letter),
        logprob: None,
    };
    let (first, _) = scripted_client(1, move |_| {
        vec![
            scheduling(),
            Event::Commit {
                num_computed_tokens: 2,
            },
            token(b'a'),
            token(b'b'),
            migratable(MigrationCause::Loss, 0, &[]),
        ]
    });
    let first = Arc::new(first);
    let (leader, hold) = deployment(Arc::clone(&first));
    let mut seeded = request(4);
    seeded.sampling.seed = Some(17);
    let (mut events, _) = leader
        .submit(Request::Generation(Box::new(seeded)))
        .await
        .unwrap();
    let (next, next_engine) =
        scripted_client(2, move |_| vec![token(b'c'), token(b'd'), finished(4)]);
    hold.set_target(GateTarget::Engine(Arc::new(next)));

    let mut read = Vec::new();
    while let Some(event) = events.recv().await {
        let terminal = event.is_terminal();
        read.push(event);
        if terminal {
            break;
        }
    }
    assert!(
        !read
            .iter()
            .any(|event| matches!(event, Event::Commit { .. })),
        "{read:?}"
    );
    let tokens: Vec<u32> = read
        .iter()
        .filter_map(|event| match event {
            Event::TextToken { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(tokens, b"abcd".map(u32::from));

    let continued = submitted(&next_engine);
    assert_eq!(continued.prompt_token_ids, [1, 2, 3, 4]);
    assert_eq!(continued.generated_token_ids, b"ab".map(u32::from));
    assert_eq!(continued.sampling.seed, Some(17));
    let resume = continued.cache.resume.expect("the record names its pages");
    assert_eq!(resume.epoch, 1);
    assert_eq!(resume.num_computed_tokens, 5);
}

#[tokio::test]
async fn a_request_taken_over_with_its_record_migrates_from_it() {
    let (client, _engine) = scripted_client(1, |arrival| match arrival {
        Arrival::TakenOver(RequestId(5)) => vec![
            Event::TextToken {
                id: u32::from(b'y'),
                logprob: None,
            },
            migratable(MigrationCause::Drain, 0, &[]),
        ],
        Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
    });
    let stream = client.take_over(RequestId(5), 1).unwrap();
    let mut record = request(8);
    record.generated_token_ids = vec![u32::from(b'x')];
    record.cache.resume = Some(CacheResume {
        epoch: 1,
        request_id: 5,
        num_computed_tokens: 4,
    });
    let hold = Arc::new(AdmissionGate::new());
    let migrator = Migrator::new(Arc::clone(&hold), 0, None);
    let mut events = migrator
        .take_over(
            Some(stream),
            1,
            Some(Request::Generation(Box::new(record))),
            &RequestCheckpoint::default(),
        )
        .unwrap();
    let (next, next_engine) = scripted_client(2, |_| vec![finished(2)]);
    hold.set_target(GateTarget::Engine(Arc::new(next)));

    loop {
        match events.recv().await {
            Some(Event::Finished { .. }) => break,
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended without a finish"),
        }
    }
    let continued = submitted(&next_engine);
    assert_eq!(continued.generated_token_ids, b"xy".map(u32::from));
    assert_eq!(
        continued.cache.resume,
        Some(CacheResume {
            epoch: 1,
            request_id: 5,
            num_computed_tokens: 5,
        })
    );
}

#[tokio::test]
async fn a_handoff_continues_on_the_decode_replica_with_the_lend() {
    let token = |letter: u8| Event::TextToken {
        id: u32::from(letter),
        logprob: None,
    };
    let (first, first_engine) = scripted_client(1, move |_| {
        vec![
            token(b'a'),
            Event::Migratable {
                cause: MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: Some(lend()),
            },
        ]
    });
    let (second, second_engine) =
        scripted_client(1, move |_| vec![token(b'b'), token(b'c'), finished(3)]);
    let leader = crate::test_support::leader_over(
        "sim-model".into(),
        vec![Arc::new(first), Arc::new(second)],
    );

    let expected_extras = std::collections::BTreeMap::from([
        ("mode".to_owned(), "burst".to_owned()),
        ("tenant".to_owned(), "gold".to_owned()),
    ]);
    let mut initial = request(3);
    initial.extras = expected_extras.clone();
    let (mut events, _) = leader
        .submit_routed(
            Request::Generation(Box::new(initial)),
            Some((0, 0)),
            Some((1, 0)),
        )
        .await
        .unwrap();
    let mut tokens = Vec::new();
    let finished = loop {
        match events.recv().await {
            Some(Event::TextToken { id, .. }) => tokens.push(id),
            Some(event) if event.is_terminal() => break event,
            Some(_) => {}
            None => panic!("the request ended without a finish"),
        }
    };
    assert!(matches!(finished, Event::Finished { .. }), "{finished:?}");
    assert_eq!(tokens, b"abc".map(u32::from));

    let Ok(Request::Generation(submitted)) = first_engine.submitted.try_recv() else {
        panic!("the prefill replica took no token request");
    };
    assert!(submitted.transfer && submitted.lend.is_none());
    let Ok(Request::Generation(continued)) = second_engine.submitted.try_recv() else {
        panic!("the decode replica took no token request");
    };
    assert!(!continued.transfer);
    assert_eq!(continued.lend, Some(lend()));
    assert_eq!(continued.generated_token_ids, [u32::from(b'a')]);
    assert_eq!(continued.extras, expected_extras);
}

#[tokio::test]
async fn a_migration_whose_receive_is_dropped_goes_on_at_the_next_receive() {
    let hold = Arc::new(AdmissionGate::new());
    let (first, _) = scripted_client(1, |_| {
        let token = |letter: u8| Event::TextToken {
            id: u32::from(letter),
            logprob: None,
        };
        vec![
            scheduling(),
            token(b'a'),
            token(b'b'),
            migratable(MigrationCause::Drain, 0, &[]),
        ]
    });
    let first = Arc::new(first);
    hold.set_target(GateTarget::Engine(Arc::clone(&first)));
    let migrator = Migrator::new(Arc::clone(&hold), 0, None);
    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    hold.set_target(GateTarget::Waiting);

    let mut tokens = Vec::new();
    while let Ok(event) = tokio::time::timeout(Duration::from_millis(300), events.recv()).await {
        match event {
            Some(Event::TextToken { id, .. }) => tokens.push(id),
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended before its engine drained"),
        }
    }
    assert_eq!(tokens, b"ab".map(u32::from));

    hold.set_target(GateTarget::Engine(client()));
    let end = read_to_end(&mut events, &mut tokens).await;
    assert!(matches!(end, Event::Finished { .. }), "{end:?}");
    assert_eq!(tokens, b"abcd".map(u32::from));
}

#[tokio::test]
async fn an_exec_after_a_handoff_step_continues_on_the_decode_replica() {
    let token = |letter: u8| Event::TextToken {
        id: u32::from(letter),
        logprob: None,
    };
    let (first, _) = crate::test_support::scripted_steps_client(1, move |arrival| match arrival {
        Arrival::Submitted(_) => vec![
            vec![scheduling()],
            vec![
                token(b'a'),
                Event::Migratable {
                    cause: MigrationCause::Handoff,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: Some(lend()),
                },
            ],
        ],
        Arrival::TakenOver(_) => Vec::new(),
    });
    let (second, second_engine) = scripted_client(1, move |_| {
        vec![scheduling(), token(b'b'), token(b'c'), finished(3)]
    });
    let leader = crate::test_support::leader_over(
        "sim-model".into(),
        vec![Arc::new(first), Arc::new(second)],
    );
    let expected_extras = std::collections::BTreeMap::from([
        ("mode".to_owned(), "burst".to_owned()),
        ("tenant".to_owned(), "gold".to_owned()),
    ]);
    let mut initial = request(3);
    initial.extras = expected_extras.clone();
    let (mut events, _) = leader
        .submit_routed(
            Request::Generation(Box::new(initial)),
            Some((0, 0)),
            Some((1, 0)),
        )
        .await
        .unwrap();

    let mut tokens = Vec::new();
    while tokens.is_empty() {
        let event = events.recv().await.expect("the prefill replica serves");
        for event in std::iter::once(event).chain(std::iter::from_fn(|| events.same_step())) {
            match event {
                Event::TextToken { id, .. } => tokens.push(id),
                event if event.is_terminal() => panic!("{event:?}"),
                _ => {}
            }
        }
    }
    let mut next = across_exec(&leader, &mut events);
    drop(events);

    let end = read_to_end(&mut next, &mut tokens).await;
    assert!(matches!(end, Event::Finished { .. }), "{end:?}");
    assert_eq!(tokens, b"abc".map(u32::from));
    let Ok(Request::Generation(continued)) = second_engine.submitted.try_recv() else {
        panic!("the decode replica took no token request");
    };
    assert_eq!(continued.lend, Some(lend()));
    assert_eq!(continued.generated_token_ids, [u32::from(b'a')]);
    assert_eq!(continued.extras, expected_extras);
}

/// Whether `engine` was asked to take a request's stream over.
fn asked_to_take_over(engine: &crate::test_support::ScriptedEngine) -> bool {
    engine
        .commands
        .try_iter()
        .any(|command| matches!(command.kind, Some(wire::command::Kind::Takeover(_))))
}

/// A request that moved to another replica's engine after its submission (a handoff to the
/// decode replica here; an epoch change that moves every replica, or a rollback, alike) goes
/// on there across a daemon exec. Each engine numbers its requests on its own, so the first
/// engine serves a request of the same number as the one the second serves the moved request
/// under: the takeover reaches the second engine, the client receives every token once and its
/// own request's end, and the first engine's request is left alone.
#[tokio::test]
async fn an_exec_takes_a_request_over_on_the_replica_it_moved_to() {
    let token = |letter: u8| Event::TextToken {
        id: u32::from(letter),
        logprob: None,
    };
    let (first, first_engine) =
        crate::test_support::scripted_steps_client(1, move |arrival| match arrival {
            // The other request, which this engine numbers as the second engine numbers the
            // moved one: it streams on.
            Arrival::Submitted(Request::Generation(request)) if request.max_und_tokens == 9 => {
                vec![vec![scheduling()], vec![token(b'x')]]
            }
            Arrival::Submitted(_) => vec![
                vec![scheduling()],
                vec![
                    token(b'a'),
                    Event::Migratable {
                        cause: MigrationCause::Handoff,
                        denoised_steps: 0,
                        stored_layout: Vec::new(),
                        lend: Some(lend()),
                    },
                ],
            ],
            Arrival::TakenOver(_) => vec![vec![token(b'z'), finished(9)]],
        });
    let (second, _second_engine) =
        crate::test_support::scripted_steps_client(1, move |arrival| match arrival {
            Arrival::Submitted(_) => vec![vec![scheduling()], vec![token(b'b')]],
            Arrival::TakenOver(_) => vec![vec![token(b'c'), finished(3)]],
        });
    let leader = crate::test_support::leader_over(
        "sim-model".into(),
        vec![Arc::new(first), Arc::new(second)],
    );
    let (_other, _) = leader
        .submit_routed(
            Request::Generation(Box::new(request(9))),
            Some((0, 0)),
            None,
        )
        .await
        .unwrap();
    let (mut events, _) = leader
        .submit_routed(
            Request::Generation(Box::new(request(3))),
            Some((0, 0)),
            Some((1, 0)),
        )
        .await
        .unwrap();

    // The client reads the first engine's token, then the second engine's after the handoff.
    let mut tokens = Vec::new();
    while tokens.len() < 2 {
        let event = tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("the request goes on")
            .expect("the request streams");
        for event in std::iter::once(event).chain(std::iter::from_fn(|| events.same_step())) {
            match event {
                Event::TextToken { id, .. } => tokens.push(id),
                event if event.is_terminal() => panic!("{event:?}"),
                _ => {}
            }
        }
    }
    assert_eq!(tokens, b"ab".map(u32::from));

    let mut next = across_exec(&leader, &mut events);
    drop(events);
    let end = read_to_end(&mut next, &mut tokens).await;
    assert!(
        matches!(
            end,
            Event::Finished {
                completion_tokens: 3,
                ..
            }
        ),
        "{end:?}"
    );
    assert_eq!(tokens, b"abc".map(u32::from));
    assert!(!asked_to_take_over(&first_engine));
}

/// A takeover names a request by the identity its engine gave it, which names a request on that
/// engine alone: a takeover placed on a replica the deployment does not serve fails by name, and
/// no other engine is asked for the request.
#[tokio::test]
async fn a_takeover_on_a_replica_not_served_asks_no_other_engine() {
    let (only, only_engine) = scripted_client(1, |_| vec![scheduling(), finished(1)]);
    let leader = crate::test_support::leader_over("sim-model".into(), vec![Arc::new(only)]);

    let refused = leader.take_over(
        1,
        RequestId(1),
        0,
        None,
        &crate::leader::wal::RequestCheckpoint::default(),
    );
    let Err(error) = refused else {
        panic!("a takeover on replica 1 of one replica went on");
    };
    assert!(error.to_string().contains("replica 1"), "{error}");
    assert!(!asked_to_take_over(&only_engine));
}

/// A replica's ordinal need not be its position among the serving replicas: an update that
/// splits the new requests numbers its target replicas after the ones they replace, and they
/// lead the serving replicas once the split ends. A request on the replica at position 1 whose
/// ordinal is 0, beside one at position 0 whose ordinal is 1, is taken over on its own engine
/// across an exec.
#[tokio::test]
async fn an_exec_places_a_request_by_position_whatever_the_replica_ordinal() {
    let token = |letter: u8| Event::TextToken {
        id: u32::from(letter),
        logprob: None,
    };
    let (serving, _serving_engine) = scripted_client(1, move |arrival| match arrival {
        Arrival::Submitted(_) => vec![scheduling(), token(b'a')],
        Arrival::TakenOver(_) => vec![token(b'b'), finished(2)],
    });
    let (target, target_engine) = scripted_client(1, move |arrival| match arrival {
        Arrival::Submitted(_) => vec![scheduling(), token(b'x')],
        Arrival::TakenOver(_) => vec![token(b'z'), finished(2)],
    });
    let leader = crate::test_support::leader_over("sim-model".into(), vec![Arc::new(serving)]);
    let first = Arc::clone(&leader.replicas()[0]);
    let beside = leader.replicas.create_replica(
        &first.config(),
        Arc::new(target),
        first.observer(),
        leader.recorder.clone(),
        1,
    );
    leader
        .replicas
        .replace_serving(vec![Arc::clone(&beside), Arc::clone(&first)]);
    assert_eq!((beside.ordinal(), first.ordinal()), (1, 0));

    let (mut events, _) = first
        .submit(Request::Generation(Box::new(request(2))), None, None)
        .await
        .unwrap();
    let mut tokens = Vec::new();
    while tokens.is_empty() {
        match tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("the request goes on")
        {
            Some(Event::TextToken { id, .. }) => tokens.push(id),
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended"),
        }
    }

    let mut next = across_exec(&leader, &mut events);
    drop(events);
    let end = read_to_end(&mut next, &mut tokens).await;
    assert!(matches!(end, Event::Finished { .. }), "{end:?}");
    assert_eq!(tokens, b"ab".map(u32::from));
    assert!(!asked_to_take_over(&target_engine));
}

#[tokio::test]
async fn an_exec_in_a_scoring_prefill_repeats_no_prompt_score() {
    let prompt: Vec<u32> = b"abcdefgh".iter().copied().map(u32::from).collect();

    let sent = prompt.clone();
    let (first, _) = scripted_client(1, move |arrival| match arrival {
        Arrival::Submitted(_) => vec![scheduling(), scores(&sent, 1..3)],
        Arrival::TakenOver(_) => vec![
            scores(&sent, 3..5),
            migratable(MigrationCause::Drain, 0, &[]),
        ],
    });
    let first = Arc::new(first);
    let (leader, hold) = deployment(Arc::clone(&first));
    let mut asking = request(1);
    asking.prompt_token_ids = prompt.clone();
    asking.sampling.return_prompt_logprobs = true;
    asking.sampling.n_prompt_logprobs = 2;
    let (mut events, _) = leader
        .submit(Request::Generation(Box::new(asking)))
        .await
        .unwrap();

    let leading = |positions: &[PositionLogprobs]| -> Vec<u32> {
        positions
            .iter()
            .map(|position| position.entries[0].token_id)
            .collect()
    };
    let mut received = Vec::new();
    while received.len() < 2 {
        match events.recv().await {
            Some(Event::PromptLogprobs { positions }) => received.extend(leading(&positions)),
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended in its prefill"),
        }
    }
    let mut next = across_exec(&leader, &mut events);
    drop(events);

    let sent = prompt.clone();
    let (following, _) = scripted_client(2, move |arrival| {
        let asks = matches!(
            arrival,
            Arrival::Submitted(Request::Generation(request))
                if request.sampling.prompt_logprobs_requested()
        );
        let mut events = vec![scheduling()];
        if asks {
            events.extend([scores(&sent, 1..4), scores(&sent, 4..8)]);
        }
        events.push(Event::TextToken {
            id: u32::from(b'z'),
            logprob: None,
        });
        events.push(finished(1));
        events
    });
    let following = Arc::new(following);
    hold.set_target(GateTarget::Engine(Arc::clone(&following)));

    let end = loop {
        match tokio::time::timeout(Duration::from_secs(5), next.recv())
            .await
            .expect("the request goes on")
        {
            Some(Event::PromptLogprobs { positions }) => received.extend(leading(&positions)),
            Some(event) if event.is_terminal() => break event,
            Some(_) => {}
            None => panic!("the request ended without a terminal event"),
        }
    };
    assert!(matches!(end, Event::Finished { .. }), "{end:?}");
    assert_eq!(received, prompt[1..], "every position once, in order");
}

#[tokio::test]
async fn an_exec_keeps_the_migrations_a_request_survived() {
    let token = |letter: u8| Event::TextToken {
        id: u32::from(letter),
        logprob: None,
    };

    let (engine, _) = scripted_client(1, move |arrival| match arrival {
        Arrival::Submitted(Request::Generation(request)) => {
            match request.generated_token_ids.len() {
                0 => vec![
                    scheduling(),
                    token(b'a'),
                    migratable(MigrationCause::Transfer, 0, &[]),
                ],
                1 => vec![scheduling(), token(b'b')],
                _ => vec![scheduling(), token(b'c'), finished(3)],
            }
        }
        Arrival::Submitted(_) => Vec::new(),
        Arrival::TakenOver(_) => vec![migratable(MigrationCause::Transfer, 0, &[])],
    });
    let mut config = crate::config::Config::default();
    config.checkpoint.model = Some("sim-model".into());
    config.service.migration.max_migrations = 1;
    let leader = crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(engine)],
    );
    let (mut events, _) = leader
        .submit(Request::Generation(Box::new(request(3))))
        .await
        .unwrap();

    let mut tokens = Vec::new();
    while tokens.len() < 2 {
        match tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("the request goes on")
        {
            Some(Event::TextToken { id, .. }) => tokens.push(id),
            Some(event) if event.is_terminal() => panic!("{event:?}"),
            Some(_) => {}
            None => panic!("the request ended before its continuation's token"),
        }
    }
    assert_eq!(tokens, b"ab".map(u32::from));

    let mut next = across_exec(&leader, &mut events);
    drop(events);
    let end = read_to_end(&mut next, &mut tokens).await;
    match end {
        Event::Error { message } => assert!(message.contains("failed 2 times"), "{message}"),
        other => panic!("expected the second transfer to fail the request, got {other:?}"),
    }
    assert_eq!(tokens, b"ab".map(u32::from));
}

#[test]
fn a_media_request_continues_from_the_calls_it_computed() {
    let mut record = Request::Media(Box::new(proto::request::MediaRequest {
        request_id: RequestId(3),
        trace: 0,
        priority: 0,
        media: hlse::request::Media::default(),
        cache: CachePolicy::default(),
        containers: Vec::new(),
    }));
    let drained = Migration::of(&migratable(MigrationCause::Drain, 0, &[]), 4, None).unwrap();
    let provenance = CacheResume {
        epoch: 4,
        request_id: 17,
        num_computed_tokens: 0,
    };

    let first = continuation(&mut record, &drained, None, Some(provenance), 9);
    assert_eq!(
        first.cache().resume,
        Some(CacheResume {
            num_computed_tokens: 9,
            ..provenance
        })
    );

    let later = continuation(&mut record, &drained, None, None, 5);
    assert_eq!(
        later
            .cache()
            .resume
            .map(|resume| resume.num_computed_tokens),
        Some(9)
    );
}

#[tokio::test]
async fn wal_terminates_stream_after_untrusted_trial_token_and_records_replay() {
    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());
    let (engine, _script) = scripted_client(1, |_| {
        vec![
            Event::Scheduled {
                queued_at: 0.0,
                scheduled_at: 0.0,
                cached_tokens: 0,
            },
            Event::TextToken {
                id: 101,
                logprob: None,
            },
            Event::TextToken {
                id: 102,
                logprob: None,
            },
            Event::TextToken {
                id: 103,
                logprob: None,
            },
        ]
    });
    let engine = Arc::new(engine);
    let hold = Arc::new(AdmissionGate::new());
    hold.set_target(GateTarget::Engine(Arc::clone(&engine)));
    let migrator = Migrator::new(Arc::clone(&hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        0,
    );

    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();

    // Consume Scheduled + first clean token before trial.
    assert!(matches!(events.recv().await, Some(Event::Scheduled { .. })));
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 101, .. })
    ));
    assert_eq!(wal.active_count(), 1);

    // Enter generation trial on epoch 1 and deliver an untrusted trial token.
    wal.enter_trial(9, TrialScope::Generation { epoch: 1 });
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 102, .. })
    ));

    // Real prefill + decode rows were recorded into ReplayBuffer.
    let batches = replay.snapshot(&proto::replay::ReplayFilter::default());
    assert!(!batches.is_empty(), "real traffic populated ReplayBuffer");

    // Untrusted rollback detects the emitted trial token and terminates the stream cleanly.
    let terminated =
        wal.terminate_untrusted_streams(9, TrialScope::Generation { epoch: 1 }, "trial NaN");
    assert_eq!(terminated, vec![events.wal_id()]);
    match events.recv().await {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("untrusted trial tokens") && message.contains("trial NaN"),
                "{message}"
            );
        }
        other => panic!("expected clean WAL termination Event::Error, got {other:?}"),
    }
    assert_eq!(wal.active_count(), 0);
}

/// `RecoveryCursor` (last emitted epoch and untrusted trial epoch) crosses a daemon `exec` inside
/// `RequestCheckpoint`: dropping the old handed-over stream does not evict the taken-over WAL entry, and
/// untrusted rollback after the upgrade still terminates a stream that emitted a trial token
/// before the upgrade.
#[tokio::test]
async fn an_exec_preserves_recovery_cursor_and_trial_rollback_across_daemon_upgrade() {
    let (engine, _) = scripted_client(1, |arrival| match arrival {
        Arrival::Submitted(_) => vec![
            Event::Scheduled {
                queued_at: 0.0,
                scheduled_at: 0.0,
                cached_tokens: 64,
            },
            Event::TextToken {
                id: 1001,
                logprob: None,
            },
            Event::TextToken {
                id: 1002,
                logprob: None,
            },
        ],
        Arrival::TakenOver(_) => vec![
            Event::TextToken {
                id: 1003,
                logprob: None,
            },
            finished(3),
        ],
    });
    let (leader, _hold) = deployment(Arc::new(engine));
    let mut long_prompt = request(4);
    long_prompt.prompt_token_ids = (0..70).collect();

    let (mut events, _) = leader
        .submit(Request::Generation(Box::new(long_prompt)))
        .await
        .unwrap();

    // Consume Scheduled (64 cached tokens) + first clean token before entering a trial.
    assert!(matches!(events.recv().await, Some(Event::Scheduled { .. })));
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 1001, .. })
    ));

    leader
        .wal()
        .enter_trial(5, TrialScope::Generation { epoch: 1 });
    // Emit one untrusted trial token before daemon exec.
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 1002, .. })
    ));

    // Hand over across daemon exec and drop the old stream.
    let mut next = across_exec(&leader, &mut events);
    drop(events);

    // The taken-over stream remains registered in the WAL with its exact pre-exec cursor.
    assert_eq!(leader.wal().active_count(), 1);
    let cursor = leader
        .wal()
        .cursor(next.wal_id)
        .expect("taken-over request registered in WAL");
    assert_eq!(cursor.highest_emitted_epoch, Some(1));
    assert_eq!(cursor.untrusted_epoch, Some(1));
    assert_eq!(cursor.terminated_reason, None);

    // Untrusted rollback after the upgrade cleanly terminates the stream instead of stitching.
    let terminated = leader.wal().terminate_untrusted_streams(
        5,
        TrialScope::Generation { epoch: 1 },
        "post-exec trial NaN",
    );
    assert_eq!(terminated, vec![next.wal_id()]);
    match next.recv().await {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("untrusted trial tokens")
                    && message.contains("post-exec trial NaN"),
                "{message}"
            );
        }
        other => panic!("expected post-exec WAL termination Event::Error, got {other:?}"),
    }
    assert_eq!(leader.wal().active_count(), 0);
}

#[tokio::test]
async fn cancel_trial_clears_trial_state_without_terminating_healthy_streams() {
    use proto::admin::{Failure, FailureKind};
    use proto::process::FaultKind;

    // Healthy rollback kinds must not trigger untrusted stream termination.
    for kind in [
        FailureKind::Decision,
        FailureKind::Deadline,
        FailureKind::PrepareFailed,
        FailureKind::SpawnFailed,
        FailureKind::ClaimFailed,
        FailureKind::BuildMismatch,
        FailureKind::StaleModules,
    ] {
        let failure = Failure::new(kind, "healthy rollback".to_owned());
        assert!(
            !is_untrusted_rollback(Some(&failure)),
            "expected healthy rollback for {kind:?}"
        );
    }
    assert!(!is_untrusted_rollback(None));

    // Untrusted fault and engine-failure rollback kinds must trigger untrusted stream termination.
    for kind in [
        FailureKind::NonFiniteLogits,
        FailureKind::Fault(FaultKind::Device),
        FailureKind::Fault(FaultKind::Weights),
        FailureKind::Fault(FaultKind::Work),
        FailureKind::Fault(FaultKind::Scheduler),
        FailureKind::Stalled,
        FailureKind::ScheduleRolledBack,
        FailureKind::ProcessExit,
        FailureKind::RolledBack,
    ] {
        let failure = Failure::new(kind, "fault rollback".to_owned());
        assert!(
            is_untrusted_rollback(Some(&failure)),
            "expected untrusted rollback for {kind:?}"
        );
    }

    // Healthy cancellation clears untrusted-token marks without terminating live streams.
    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());
    let (engine, _) = scripted_client(1, |_| {
        vec![
            scheduling(),
            Event::TextToken {
                id: 100,
                logprob: None,
            },
            Event::TextToken {
                id: 101,
                logprob: None,
            },
            Event::TextToken {
                id: 102,
                logprob: None,
            },
            finished(3),
        ]
    });
    let hold = Arc::new(AdmissionGate::new());
    hold.set_target(GateTarget::Engine(Arc::new(engine)));
    let migrator = Migrator::new(Arc::clone(&hold), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&replay),
        0,
    );
    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(events.recv().await, Some(Event::Scheduled { .. })));
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 100, .. })
    ));

    wal.enter_trial(11, TrialScope::Generation { epoch: 1 });
    assert_eq!(wal.active_trial(), Some(11));
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 101, .. })
    ));
    let during = wal.cursor(events.wal_id()).unwrap();
    assert_eq!(during.untrusted_epoch, Some(1));

    wal.cancel_trial(11);
    assert_eq!(wal.active_trial(), None);
    let after = wal.cursor(events.wal_id()).unwrap();
    assert_eq!(after.untrusted_epoch, None);
    assert_eq!(after.terminated_reason, None);

    // Stream continues cleanly to completion after healthy cancellation.
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 102, .. })
    ));
    assert!(matches!(events.recv().await, Some(Event::Finished { .. })));
}

/// When two replicas sharing a resident host suffer simultaneous engine loss
/// (`MigrationCause::Loss`), host-RAM WAL replay resumes every in-flight request across both
/// replicas onto freshly launched replacement engines without dropping tokens or re-emitting
/// scheduling events.
#[tokio::test]
async fn simultaneous_shared_host_loss_recovers_all_in_flight_requests_losslessly() {
    let (lost_a, _) = scripted_client(1, |_| {
        let mut out = vec![scheduling()];
        for i in 0..4u32 {
            out.push(Event::TextToken {
                id: u32::from(b'a') + i,
                logprob: None,
            });
        }
        out.push(migratable(MigrationCause::Loss, 0, &[]));
        out
    });
    let (lost_b, _) = scripted_client(1, |_| {
        let mut out = vec![scheduling()];
        for i in 0..6u32 {
            out.push(Event::TextToken {
                id: u32::from(b'k') + i,
                logprob: None,
            });
        }
        out.push(migratable(MigrationCause::Loss, 0, &[]));
        out
    });
    let lost_a = Arc::new(lost_a);
    let lost_b = Arc::new(lost_b);
    let leader = crate::test_support::leader_over(
        "sim-model".into(),
        vec![Arc::clone(&lost_a), Arc::clone(&lost_b)],
    );
    let hold_a = Arc::clone(&leader.replicas()[0].hold);
    let hold_b = Arc::clone(&leader.replicas()[1].hold);

    let (mut events_a, _) = leader
        .submit(Request::Generation(Box::new(request(120))))
        .await
        .unwrap();
    let (mut events_b, _) = leader
        .submit(Request::Generation(Box::new(request(150))))
        .await
        .unwrap();

    // Simultaneous shared-host crash holds both replicas while the fresh host restarts.
    hold_a.set_target(GateTarget::Waiting);
    hold_b.set_target(GateTarget::Waiting);

    // Drain the tokens emitted before the shared host crashed.
    let (mut tokens_a, mut sched_a) = (0, 0);
    while tokens_a < 4 {
        match events_a.recv().await {
            Some(Event::TextToken { .. }) => tokens_a += 1,
            Some(Event::Scheduled { .. }) => sched_a += 1,
            Some(_) => {}
            None => panic!("replica A stream closed before shared host loss"),
        }
    }
    let (mut tokens_b, mut sched_b) = (0, 0);
    while tokens_b < 4 {
        match events_b.recv().await {
            Some(Event::TextToken { .. }) => tokens_b += 1,
            Some(Event::Scheduled { .. }) => sched_b += 1,
            Some(_) => {}
            None => panic!("replica B stream closed before shared host loss"),
        }
    }

    // Both replicas recover onto fresh replacement engines (epoch 2).
    hold_a.set_target(GateTarget::Engine(client()));
    hold_b.set_target(GateTarget::Engine(client()));

    let finish_a = loop {
        match events_a.recv().await {
            Some(Event::TextToken { .. }) => tokens_a += 1,
            Some(Event::Scheduled { .. }) => sched_a += 1,
            Some(event @ Event::Finished { .. }) => break event,
            Some(event) if event.is_terminal() => panic!("replica A failed: {event:?}"),
            Some(_) => {}
            None => panic!("replica A ended without finish"),
        }
    };
    let finish_b = loop {
        match events_b.recv().await {
            Some(Event::TextToken { .. }) => tokens_b += 1,
            Some(Event::Scheduled { .. }) => sched_b += 1,
            Some(event @ Event::Finished { .. }) => break event,
            Some(event) if event.is_terminal() => panic!("replica B failed: {event:?}"),
            Some(_) => {}
            None => panic!("replica B ended without finish"),
        }
    };

    assert_eq!((tokens_a, sched_a), (120, 1));
    assert_eq!((tokens_b, sched_b), (150, 1));
    assert!(matches!(
        finish_a,
        Event::Finished {
            prompt_tokens: 4,
            completion_tokens: 120,
            ..
        }
    ));
    assert!(matches!(
        finish_b,
        Event::Finished {
            prompt_tokens: 4,
            completion_tokens: 150,
            ..
        }
    ));
}

/// Regression test (`S4-002`): a stream actively awaiting `events.recv()` on an idle or stalled
/// trial engine must wake immediately when `Wal::terminate_untrusted_streams` terminates it,
/// without waiting for another frame from the engine.
#[tokio::test]
async fn soft_fault_recovery_actively_wakes_blocked_stream_without_engine_frame() {
    use std::os::unix::net::UnixStream;
    use std::path::Path;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
    let reader = Connection::new(daemon_sock.try_clone().unwrap()).unwrap();
    let writer = Connection::new(daemon_sock).unwrap();
    let mut engine_end = Connection::new(engine_sock).unwrap();
    let client = Arc::new(
        crate::engine::client::EngineClient::new(
            reader,
            writer,
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 1,
                processes: crate::engine::ProcessSocket::new(
                    service::Endpoint::unix(Path::new("/nonexistent/test.sock")),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let (leader, _hold) = deployment(Arc::clone(&client));
    let wal = leader.wal();

    // Fake engine accepts submission, emits Scheduled + 2 tokens (one clean, one during trial),
    // then goes completely silent while holding the socket open.
    let (trial_ready_tx, trial_ready_rx) = tokio::sync::oneshot::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let engine_thread = std::thread::spawn(move || {
        let msg: wire::ToEngine = engine_end.recv_next().unwrap();
        let req_id = match msg.kind {
            Some(to_engine::Kind::Submit(sub)) => sub.requests[0].id,
            other => panic!("expected Submit, got {other:?}"),
        };
        engine_end
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                    request: req_id,
                    scheduler: 0,
                    engine_request: req_id,
                    session: None,
                    owner: None,
                    endpoint: None,
                })),
            })
            .unwrap();
        let send_ev = |conn: &mut Connection, ev: Event| {
            let (wire_ev, _) = ev.to_wire(RequestId(req_id));
            conn.deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Events(wire::Events {
                    events: vec![wire_ev],
                })),
            })
            .unwrap();
        };
        send_ev(
            &mut engine_end,
            Event::Scheduled {
                queued_at: 0.0,
                scheduled_at: 0.0,
                cached_tokens: 0,
            },
        );
        send_ev(
            &mut engine_end,
            Event::TextToken {
                id: 11,
                logprob: None,
            },
        );
        // Wait until the caller entered trial before sending the trial-tainted token.
        let _ = trial_ready_rx.blocking_recv();
        send_ev(
            &mut engine_end,
            Event::TextToken {
                id: 12,
                logprob: None,
            },
        );
        // Hold the socket open without sending anything else until test ends.
        let _ = done_rx.recv();
    });

    let (mut events, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(request(4))), None, None)
        .await
        .unwrap();
    assert!(matches!(events.recv().await, Some(Event::Scheduled { .. })));
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 11, .. })
    ));
    wal.enter_trial(7, TrialScope::Generation { epoch: 1 });
    let _ = trial_ready_tx.send(());
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 12, .. })
    ));

    // Park `events.recv()` before triggering rollback from another task; engine sends nothing.
    let wal_clone = Arc::clone(wal);
    let trigger = tokio::spawn(async move {
        tokio::task::yield_now().await;
        wal_clone.terminate_untrusted_streams(
            7,
            TrialScope::Generation { epoch: 1 },
            "trial NaN while stream idle",
        )
    });
    let event = tokio::time::timeout(Duration::from_secs(2), events.recv())
        .await
        .expect("blocked stream must wake immediately on untrusted rollback");
    match event {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("untrusted trial tokens")
                    && message.contains("trial NaN while stream idle"),
                "{message}"
            );
        }
        other => panic!("expected terminal Event::Error, got {other:?}"),
    }
    let terminated = trigger.await.unwrap();
    assert_eq!(terminated.len(), 1);
    assert_eq!(wal.active_count(), 0);

    let _ = done_tx.send(());
    client.detach();
    let _ = engine_thread.join();
}

/// Reproducing test for `Drain` and `Transfer` replica re-selection (`HANDOFF.md:192-200`):
/// When a single draining replica (`DEP4`) scales up to multiple target replicas (`DP4`), `Drain`
/// and `Transfer` continuations must route through `Router::route` according to each target
/// replica's real free capacity (preserving `in_flight = keep` `StateSeeds` on `Drain`) instead
/// of piling every migrating request onto the old replica's `hold` (`Target 0`).
#[tokio::test]
async fn drain_and_transfer_reselect_replica_via_router_instead_of_piling_onto_old_hold() {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct PickingRouter {
        target_hold: Arc<AdmissionGate>,
        routed_calls: AtomicUsize,
    }

    impl Router for PickingRouter {
        fn route<'a>(
            &'a self,
            _request: &'a Request,
            named: Option<(u32, u32)>,
            _lender: Option<&'a proto::request::Lend>,
        ) -> Pin<Box<dyn Future<Output = Result<Target, SubmitError>> + Send + 'a>> {
            assert_eq!(
                named, None,
                "Drain and Transfer migrations must re-route freshly without stale named slot"
            );
            self.routed_calls.fetch_add(1, Ordering::SeqCst);
            let hold = Arc::clone(&self.target_hold);
            Box::pin(async move {
                Ok(Target {
                    first: Next {
                        replica: 1,
                        scheduler: 0,
                        hold,
                    },
                    decode: None,
                })
            })
        }

        fn program_epoch(&self) -> u64 {
            0
        }

        fn reevaluate_entry<'a>(
            &'a self,
            _epoch: u64,
            _wal: &'a Wal,
            _active: ActiveRouteItem,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(std::future::ready(()))
        }
    }

    for cause in [MigrationCause::Drain, MigrationCause::Transfer] {
        let hold_0 = Arc::new(AdmissionGate::new());
        let hold_1 = Arc::new(AdmissionGate::new());

        let (source, _) = scripted_client(1, move |_| {
            let mut out = vec![scheduling()];
            for i in 0..3u32 {
                out.push(Event::TextToken {
                    id: u32::from(b'a') + i,
                    logprob: None,
                });
            }
            out.push(migratable(cause, 1, &[]));
            out
        });
        let source = Arc::new(source);
        hold_0.set_target(GateTarget::Engine(Arc::clone(&source)));

        // Target 0 sits behind `hold_0` (simulating `make_whole` redirecting old replica 0's hold
        // to target 0, which has no spare capacity); Target 1 sits behind `hold_1` (chosen by
        // `Router::route` based on real free capacity).
        let (target_0, target_0_rx) = scripted_client(2, |_| Vec::new());
        let target_0 = Arc::new(target_0);
        let (target_1, target_1_rx) = scripted_client(2, |arrival| {
            let Arrival::Submitted(Request::Generation(gen_req)) = arrival else {
                panic!("expected submitted generation continuation");
            };
            let emitted = gen_req.generated_token_ids.len() as u32;
            let mut out = Vec::new();
            for i in emitted..8u32 {
                out.push(Event::TextToken {
                    id: u32::from(b'a') + i,
                    logprob: None,
                });
            }
            out.push(Event::Finished {
                reason: proto::request::FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 8,
            });
            out
        });
        let target_1 = Arc::new(target_1);

        let router = Arc::new(PickingRouter {
            target_hold: Arc::clone(&hold_1),
            routed_calls: AtomicUsize::new(0),
        });
        let router_weak = Arc::downgrade(&router) as std::sync::Weak<dyn Router>;
        let migrator = Migrator::new(Arc::clone(&hold_0), 2, Some(router_weak));
        let (mut events, _) = migrator
            .submit(Request::Generation(Box::new(request(8))), None, None)
            .await
            .unwrap();

        let mut received = Vec::new();
        while received.len() < 3 {
            match events.recv().await {
                Some(Event::TextToken { id, .. }) => received.push(id),
                Some(Event::Scheduled { .. }) => {}
                other => panic!("unexpected event before {cause:?}: {other:?}"),
            }
        }

        if cause == MigrationCause::Drain {
            hold_0.keep(StateSeeds {
                epoch: 1,
                prefix_seeds: Some(vec![[7u8; 32], [11u8; 32]]),
            });
        }
        hold_0.set_target(GateTarget::Engine(Arc::clone(&target_0)));
        hold_1.set_target(GateTarget::Engine(Arc::clone(&target_1)));

        let finished = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match events.recv().await {
                    Some(Event::TextToken { id, .. }) => received.push(id),
                    Some(event @ Event::Finished { .. }) => break event,
                    Some(Event::Scheduled { .. }) => {}
                    other => panic!("unexpected event after {cause:?}: {other:?}"),
                }
            }
        })
        .await
        .expect("continuation timed out (piled onto full Target 0 instead of re-routing)");

        assert_eq!(
            router.routed_calls.load(Ordering::SeqCst),
            1,
            "{cause:?} must re-select replica via Router::route instead of using old hold"
        );
        assert!(
            target_0_rx.submitted.try_recv().is_err(),
            "old hold's Target 0 must receive 0 requests when Router picks Target 1 ({cause:?})"
        );
        let gen_req = target_1_rx
            .submitted
            .try_recv()
            .expect("Router-selected Target 1 must receive continuation");
        if cause == MigrationCause::Drain {
            assert_eq!(gen_req.cache().state_seeds, vec![[7u8; 32], [11u8; 32]]);
            assert!(!gen_req.cache().write);
        }
        assert_eq!(
            received,
            (0..8u32).map(|i| u32::from(b'a') + i).collect::<Vec<_>>()
        );
        assert!(matches!(
            finished,
            Event::Finished {
                completion_tokens: 8,
                ..
            }
        ));
    }
}

/// Reproducing test for GPU hard fault continuation (`HANDOFF.md:355-372`):
/// Two replicas each serve a request. Replica 0 fails with `CUDA_ERROR_ILLEGAL_ADDRESS` (a hard
/// GPU fault). Neither replica's request may be terminated: Replica 1's request finishes cleanly
/// unaffected, and Replica 0's request migrates via ordinary `Loss` continuation onto Replica 1
/// and finishes with complete, non-duplicated tokens.
#[tokio::test(flavor = "multi_thread")]
async fn hard_gpu_fault_on_one_replica_continues_in_flight_requests_without_affecting_other_replica()
 {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    // Serve a live test process socket so `EngineClient` proves engine 1's process stopped on
    // fault before continuing in-flight requests via ordinary `Loss` migration.
    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    // Replica 0: accepts one request, emits Scheduled + 3 tokens, then suffers a hard GPU fault
    // (`EngineState::Failed("CUDA_ERROR_ILLEGAL_ADDRESS")` + socket close).
    let (daemon_sock0, engine_sock0) = UnixStream::pair().unwrap();
    let mut engine0 = Connection::new(engine_sock0).unwrap();
    let client0 = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(daemon_sock0.try_clone().unwrap()).unwrap(),
            Connection::new(daemon_sock0).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 1,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );

    let (fault_trigger_tx, fault_trigger_rx) = std::sync::mpsc::channel::<()>();
    let engine0_thread = std::thread::spawn(move || {
        let submit = loop {
            let msg: wire::ToEngine = engine0.recv_next().unwrap();
            match msg.kind {
                Some(to_engine::Kind::Submit(submit)) => break submit,
                Some(to_engine::Kind::CacheSync(_)) => continue,
                other => panic!("unexpected frame on replica 0: {other:?}"),
            }
        };
        let req_id = submit.requests[0].id;
        engine0
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                    request: req_id,
                    scheduler: 0,
                    engine_request: 101,
                    session: None,
                    owner: None,
                    endpoint: None,
                })),
            })
            .unwrap();
        let send_ev = |conn: &mut Connection, event: Event| {
            let (wire_ev, _) = event.to_wire(RequestId(req_id));
            conn.deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::Events(wire::Events {
                    events: vec![wire_ev],
                })),
            })
            .unwrap();
        };
        send_ev(&mut engine0, scheduling());
        for i in 0..3u32 {
            send_ev(
                &mut engine0,
                Event::TextToken {
                    id: u32::from(b'a') + i,
                    logprob: None,
                },
            );
        }
        // Wait until both streams are active and have emitted initial tokens, then emit a hard
        // GPU fault state frame and drop the connection (triggering `watch_engine` + `Loss`).
        let _ = fault_trigger_rx.recv();
        let _ = engine0.deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                error: "CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered"
                    .to_owned(),
                ..Default::default()
            })),
        });
        drop(engine0);
    });

    // Replica 1: healthy replica that serves Request B (5 tokens) AND accepts Request A's `Loss`
    // continuation (completing tokens 3..8) plus answers `Route` queries.
    let (daemon_sock1, engine_sock1) = UnixStream::pair().unwrap();
    let mut engine1 = Connection::new(engine_sock1).unwrap();
    let client1 = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(daemon_sock1.try_clone().unwrap()).unwrap(),
            Connection::new(daemon_sock1).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 2,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );

    let (finish_b_tx, finish_b_rx) = std::sync::mpsc::channel::<()>();
    let engine1_thread = std::thread::spawn(move || {
        let mut next_id = 200u64;
        let mut req_b_id = None;
        while let Ok(msg) = engine1.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(route)),
                })) => {
                    let _ = engine1.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(0),
                                decode_slot: Some(0),
                            })),
                        })),
                    });
                }
                Some(to_engine::Kind::Submit(submit)) => {
                    let item = &submit.requests[0];
                    let req_id = item.id;
                    let engine_req = next_id;
                    next_id += 1;
                    let _ = engine1.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: engine_req,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let decoded = Request::from_wire(item.clone()).unwrap();
                    let Request::Generation(gen_req) = decoded else {
                        panic!("expected generation request on replica 1");
                    };
                    let emitted = gen_req.generated_token_ids.len() as u32;
                    let send_ev = |conn: &mut Connection, to: u64, ev: Event| {
                        let (wire_ev, _) = ev.to_wire(RequestId(to));
                        let _ = conn.deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Events(wire::Events {
                                events: vec![wire_ev],
                            })),
                        });
                    };
                    if emitted == 0 {
                        // Request B (healthy replica): emit Scheduled + 2 tokens, wait for
                        // Replica 0's hard fault to fire, then finish tokens 2..5.
                        req_b_id = Some(req_id);
                        send_ev(&mut engine1, req_id, scheduling());
                        for i in 0..2u32 {
                            send_ev(
                                &mut engine1,
                                req_id,
                                Event::TextToken {
                                    id: u32::from(b'k') + i,
                                    logprob: None,
                                },
                            );
                        }
                    } else {
                        // Request A's `Loss` continuation: finish remaining tokens 3..8 and also
                        // release Request B's remaining tokens 2..5!
                        for i in emitted..8u32 {
                            send_ev(
                                &mut engine1,
                                req_id,
                                Event::TextToken {
                                    id: u32::from(b'a') + i,
                                    logprob: None,
                                },
                            );
                        }
                        send_ev(
                            &mut engine1,
                            req_id,
                            Event::Finished {
                                reason: proto::request::FinishReason::Stop,
                                stop_reason: None,
                                prompt_tokens: 4,
                                completion_tokens: 8,
                            },
                        );
                        if let Some(b_id) = req_b_id.take() {
                            let _ = finish_b_rx.recv_timeout(Duration::from_secs(2));
                            for i in 2..5u32 {
                                send_ev(
                                    &mut engine1,
                                    b_id,
                                    Event::TextToken {
                                        id: u32::from(b'k') + i,
                                        logprob: None,
                                    },
                                );
                            }
                            send_ev(
                                &mut engine1,
                                b_id,
                                Event::Finished {
                                    reason: proto::request::FinishReason::Stop,
                                    stop_reason: None,
                                    prompt_tokens: 4,
                                    completion_tokens: 5,
                                },
                            );
                        }
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Shutdown(_)),
                })) => break,
                _ => {}
            }
        }
    });

    let leader = crate::test_support::leader_over(
        "hard-fault-model".into(),
        vec![Arc::clone(&client0), Arc::clone(&client1)],
    );

    let (mut stream_a, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(request(8))), None, None)
        .await
        .unwrap();
    let (mut stream_b, _) = leader.replicas()[1]
        .submit(Request::Generation(Box::new(request(5))), None, None)
        .await
        .unwrap();

    // Receive initial tokens on both replicas before Replica 0 faults.
    let mut tokens_a = Vec::new();
    while tokens_a.len() < 3 {
        match stream_a.recv().await {
            Some(Event::TextToken { id, .. }) => tokens_a.push(id),
            Some(Event::Scheduled { .. }) => {}
            other => panic!("unexpected initial event on stream A: {other:?}"),
        }
    }
    let mut tokens_b = Vec::new();
    while tokens_b.len() < 2 {
        match stream_b.recv().await {
            Some(Event::TextToken { id, .. }) => tokens_b.push(id),
            Some(Event::Scheduled { .. }) => {}
            other => panic!("unexpected initial event on stream B: {other:?}"),
        }
    }

    // Trigger hard GPU fault on Replica 0; watch_engine observes EngineState::Failed with
    // CUDA_ERROR_ILLEGAL_ADDRESS.
    fault_trigger_tx.send(()).unwrap();
    let _ = finish_b_tx.send(());

    // Stream A must migrate onto Replica 1 and complete all 8 tokens cleanly (no Error!).
    let fin_a = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match stream_a.recv().await {
                Some(Event::TextToken { id, .. }) => tokens_a.push(id),
                Some(event @ Event::Finished { .. }) => break event,
                Some(Event::Scheduled { .. }) => {}
                other => panic!("stream A must continue across hard GPU fault, got: {other:?}"),
            }
        }
    })
    .await
    .expect("stream A timed out waiting to continue after hard GPU fault");

    // Stream B on healthy Replica 1 must complete all 5 tokens completely unaffected!
    let fin_b = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match stream_b.recv().await {
                Some(Event::TextToken { id, .. }) => tokens_b.push(id),
                Some(event @ Event::Finished { .. }) => break event,
                Some(Event::Scheduled { .. }) => {}
                other => panic!(
                    "healthy stream B must stay unaffected by Replica 0 fault, got: {other:?}"
                ),
            }
        }
    })
    .await
    .expect("stream B timed out");

    assert_eq!(
        tokens_a,
        (0..8u32).map(|i| u32::from(b'a') + i).collect::<Vec<_>>()
    );
    assert_eq!(
        tokens_b,
        (0..5u32).map(|i| u32::from(b'k') + i).collect::<Vec<_>>()
    );
    assert!(matches!(
        fin_a,
        Event::Finished {
            completion_tokens: 8,
            ..
        }
    ));
    assert!(matches!(
        fin_b,
        Event::Finished {
            completion_tokens: 5,
            ..
        }
    ));

    client0.detach();
    client1.detach();
    let _ = engine0_thread.join();
    let _ = engine1_thread.join();
}

/// When a prefill engine returns `(session, owner, endpoint)` in `Accepted` for a request routed
/// with a decode target, `Migrator::submit` immediately dispatches `ToEngine::Follow` to the
/// decode engine and dispatches `ToEngine::CancelFollow` if the stream is cancelled before handoff.
#[tokio::test]
async fn streaming_follow_dispatches_on_accepted_and_cancels_on_abort() {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    // Prefill engine: answers Accepted with storage lender `(session=7, owner=99, endpoint)`.
    let (p_daemon, p_engine) = UnixStream::pair().unwrap();
    let mut prefill_conn = Connection::new(p_engine).unwrap();
    let prefill_client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(p_daemon.try_clone().unwrap()).unwrap(),
            Connection::new(p_daemon).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 1,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let prefill_thread = std::thread::spawn(move || {
        while let Ok(msg) = prefill_conn.recv_next::<wire::ToEngine>() {
            if let Some(to_engine::Kind::Submit(sub)) = msg.kind {
                let req_id = sub.requests[0].id;
                let _ = prefill_conn.deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                        request: req_id,
                        scheduler: 0,
                        engine_request: 500,
                        session: Some(7),
                        owner: Some(99),
                        endpoint: Some("10.0.0.1:9000".to_owned()),
                    })),
                });
            }
        }
    });

    // Decode engine: records received `Follow` and `CancelFollow` frames.
    let (d_daemon, d_engine) = UnixStream::pair().unwrap();
    let mut decode_conn = Connection::new(d_engine).unwrap();
    let decode_client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(d_daemon.try_clone().unwrap()).unwrap(),
            Connection::new(d_daemon).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 2,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let (follow_tx, follow_rx) = std::sync::mpsc::channel();
    let (cancel_tx, cancel_rx) = std::sync::mpsc::channel();
    let decode_thread = std::thread::spawn(move || {
        while let Ok(msg) = decode_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Follow(f)) => {
                    let _ = follow_tx.send(f);
                }
                Some(to_engine::Kind::CancelFollow(c)) => {
                    let _ = cancel_tx.send(c);
                }
                _ => {}
            }
        }
    });

    let p_hold = Arc::new(AdmissionGate::new());
    p_hold.set_target(GateTarget::Engine(Arc::clone(&prefill_client)));
    let d_hold = Arc::new(AdmissionGate::new());
    d_hold.set_target(GateTarget::Engine(Arc::clone(&decode_client)));

    let migrator = Migrator::new(p_hold, 2, None);
    let (mut events, _) = migrator
        .submit(
            Request::Generation(Box::new(request(12))),
            Some(0),
            Some(Next {
                hold: d_hold,
                replica: 1,
                scheduler: 2,
            }),
        )
        .await
        .unwrap();

    let follow = follow_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("decode engine must receive Follow on prefill Accepted");
    assert_eq!(follow.scheduler, Some(2));
    assert_eq!(follow.session, 7);
    assert_eq!(follow.owner, 99);
    assert_eq!(follow.endpoint.as_deref(), Some("10.0.0.1:9000"));
    assert_eq!(follow.prompt_tokens, 4);

    // Cancelling the stream before handoff sends CancelFollow to decode.
    events.cancel();
    let cancel = cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("decode engine must receive CancelFollow when prefill stream is cancelled");
    assert_eq!(cancel.scheduler, Some(2));
    assert_eq!(cancel.session, 7);
    assert_eq!(cancel.owner, 99);
    assert_eq!(cancel.endpoint.as_deref(), Some("10.0.0.1:9000"));

    prefill_client.detach();
    decode_client.detach();
    let _ = prefill_thread.join();
    let _ = decode_thread.join();
}

/// When a prefill engine returns `Accepted` without lender coordinates and emits
/// `FromEngine::FollowReady` only once `BufferPool::attach` completes, `Migrator::submit`
/// must NOT send `ToEngine::Follow` on `Accepted` alone, MUST dispatch
/// `ToEngine::Follow` immediately when `FollowReady` arrives (even before `recv()` is polled),
/// and MUST NOT dispatch `Follow` if the request is cancelled before `FollowReady` arrives.
#[tokio::test]
async fn streaming_follow_waits_for_follow_ready_after_accepted_and_ignores_post_cancel() {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let (p_daemon, p_engine) = UnixStream::pair().unwrap();
    let mut prefill_conn = Connection::new(p_engine).unwrap();
    let prefill_client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(p_daemon.try_clone().unwrap()).unwrap(),
            Connection::new(p_daemon).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 1,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let (gate_tx, gate_rx) = std::sync::mpsc::channel::<(u64, u64)>();
    let (sent_req_tx, sent_req_rx) = std::sync::mpsc::channel::<u64>();
    let prefill_thread = std::thread::spawn(move || {
        while let Ok(msg) = prefill_conn.recv_next::<wire::ToEngine>() {
            if let Some(to_engine::Kind::Submit(sub)) = msg.kind {
                let req_id = sub.requests[0].id;
                // Send `Accepted` with NO lender coordinates (prefill not attached yet).
                let _ = prefill_conn.deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                        request: req_id,
                        scheduler: 0,
                        engine_request: 600 + req_id,
                        session: None,
                        owner: None,
                        endpoint: None,
                    })),
                });
                let _ = sent_req_tx.send(req_id);
                if let Ok((expected_id, owner_id)) = gate_rx.recv() {
                    let _ = prefill_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::FollowReady(wire::FollowReady {
                            request: expected_id,
                            session: 13,
                            owner: owner_id,
                            endpoint: Some("10.0.0.7:9000".to_owned()),
                        })),
                    });
                }
            }
        }
    });

    let (d_daemon, d_engine) = UnixStream::pair().unwrap();
    let mut decode_conn = Connection::new(d_engine).unwrap();
    let decode_client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(d_daemon.try_clone().unwrap()).unwrap(),
            Connection::new(d_daemon).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 2,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let (follow_tx, follow_rx) = std::sync::mpsc::channel();
    let (cancel_tx, cancel_rx) = std::sync::mpsc::channel();
    let decode_thread = std::thread::spawn(move || {
        while let Ok(msg) = decode_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Follow(f)) => {
                    let _ = follow_tx.send(f);
                }
                Some(to_engine::Kind::CancelFollow(c)) => {
                    let _ = cancel_tx.send(c);
                }
                _ => {}
            }
        }
    });

    let p_hold = Arc::new(AdmissionGate::new());
    p_hold.set_target(GateTarget::Engine(Arc::clone(&prefill_client)));
    let d_hold = Arc::new(AdmissionGate::new());
    d_hold.set_target(GateTarget::Engine(Arc::clone(&decode_client)));

    let migrator = Migrator::new(p_hold, 2, None);

    // 1. Submit request 1: Accepted without lender must NOT dispatch Follow yet.
    let (mut events1, _) = migrator
        .submit(
            Request::Generation(Box::new(request(12))),
            Some(0),
            Some(Next {
                hold: Arc::clone(&d_hold),
                replica: 1,
                scheduler: 2,
            }),
        )
        .await
        .unwrap();
    let req1_id = sent_req_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(
        follow_rx.recv_timeout(Duration::from_millis(50)).is_err(),
        "ToEngine::Follow must NOT be sent before prefill emits FollowReady"
    );

    // Emit FollowReady -> decode must receive ToEngine::Follow immediately!
    gate_tx.send((req1_id, 777)).unwrap();
    let follow = follow_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("decode engine must receive Follow on prefill FollowReady");
    assert_eq!(follow.scheduler, Some(2));
    assert_eq!(follow.session, 13);
    assert_eq!(follow.owner, 777);
    assert_eq!(follow.endpoint.as_deref(), Some("10.0.0.7:9000"));
    events1.cancel();
    let cancel = cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("cancelling after FollowReady must send CancelFollow");
    assert_eq!(cancel.owner, 777);

    // 2. Submit request 2, cancel BEFORE FollowReady -> late FollowReady must NOT send Follow!
    let (mut events2, _) = migrator
        .submit(
            Request::Generation(Box::new(request(13))),
            Some(0),
            Some(Next {
                hold: d_hold,
                replica: 1,
                scheduler: 2,
            }),
        )
        .await
        .unwrap();
    let req2_id = sent_req_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    events2.cancel();
    gate_tx.send((req2_id, 888)).unwrap();
    assert!(
        follow_rx.recv_timeout(Duration::from_millis(80)).is_err(),
        "late FollowReady for an already-cancelled request must NOT send Follow"
    );

    drop(gate_tx);
    prefill_client.detach();
    decode_client.detach();
    let _ = prefill_thread.join();
    let _ = decode_thread.join();
}

/// When `MigrationCause::Handoff` re-routes a prefill request to a DIFFERENT decode
/// replica/scheduler than the one that received `ToEngine::Follow`, the daemon must cancel
/// the original decode target's `active_follow` (`ToEngine::CancelFollow`); when
/// handing off to the SAME `(client, scheduler)`, it must NOT cancel so the target adopts it.
#[tokio::test]
async fn handoff_rerouted_to_different_decode_cancels_original_follow() {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let make_client = |engine_num: u64| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let conn = Connection::new(engine_sock).unwrap();
        let client = Arc::new(
            crate::engine::client::EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_num,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, conn)
    };

    // Prefill engine (replica 0): accepts, emits FollowReady(owner=301), answers `Route` pointing
    // to Decode B (replica 2), and emits Migratable(Handoff) when triggered.
    let (p_client, mut p_conn) = make_client(1);
    let (handoff_tx, handoff_rx) = std::sync::mpsc::channel::<()>();
    let p_thread = std::thread::spawn(move || {
        while let Ok(msg) = p_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 901,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::FollowReady(wire::FollowReady {
                            request: req_id,
                            session: 5,
                            owner: 301,
                            endpoint: None,
                        })),
                    });
                    if handoff_rx.recv().is_ok() {
                        let (ev, _) = Event::Migratable {
                            cause: MigrationCause::Handoff,
                            denoised_steps: 0,
                            lend: Some(proto::request::Lend {
                                endpoint: None,
                                session: 5,
                                owner: 301,
                                tokens: 4,
                                root: None,
                            }),
                            stored_layout: Vec::new(),
                        }
                        .to_wire(RequestId(req_id));
                        let _ = p_conn.deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Events(wire::Events {
                                events: vec![ev],
                            })),
                        });
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(route)),
                })) => {
                    let b_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 2)
                        .expect("replica 2 slot present") as u32;
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(b_slot),
                                decode_slot: None,
                            })),
                        })),
                    });
                }
                _ => {}
            }
        }
    });

    // Decode engine A (replica 1): receives initial `Follow`; also answers `Route` pointing to
    // Decode engine B (replica 2).
    let (d_a_client, mut d_a_conn) = make_client(2);
    let (a_follow_tx, a_follow_rx) = std::sync::mpsc::channel();
    let (a_cancel_tx, a_cancel_rx) = std::sync::mpsc::channel();
    let d_a_thread = std::thread::spawn(move || {
        while let Ok(msg) = d_a_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Follow(f)) => {
                    let _ = a_follow_tx.send(f);
                }
                Some(to_engine::Kind::CancelFollow(c)) => {
                    let _ = a_cancel_tx.send(c);
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(route)),
                })) => {
                    let b_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 2)
                        .expect("replica 2 slot present") as u32;
                    let _ = d_a_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(b_slot),
                                decode_slot: None,
                            })),
                        })),
                    });
                }
                _ => {}
            }
        }
    });

    // Decode engine B (replica 2): accepts the re-routed Handoff continuation and finishes it.
    let (d_b_client, mut d_b_conn) = make_client(3);
    let d_b_thread = std::thread::spawn(move || {
        while let Ok(msg) = d_b_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(route)),
                })) => {
                    let b_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 2)
                        .expect("replica 2 slot present") as u32;
                    let _ = d_b_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(b_slot),
                                decode_slot: None,
                            })),
                        })),
                    });
                }
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = d_b_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 902,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let (tok, _) = Event::TextToken {
                        id: 42,
                        logprob: None,
                    }
                    .to_wire(RequestId(req_id));
                    let (fin, _) = Event::Finished {
                        reason: proto::request::FinishReason::Stop,
                        stop_reason: None,
                        prompt_tokens: 4,
                        completion_tokens: 1,
                    }
                    .to_wire(RequestId(req_id));
                    let _ = d_b_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events {
                            events: vec![tok, fin],
                        })),
                    });
                }
                _ => {}
            }
        }
    });

    // Build Leader over prefill (0), decode A (1), decode B (2).
    let leader = crate::test_support::leader_over(
        "follow-reroute-model".into(),
        vec![
            Arc::clone(&p_client),
            Arc::clone(&d_a_client),
            Arc::clone(&d_b_client),
        ],
    );
    let decode_a_target = leader.replicas()[1].next_target(0);
    let (mut events, _) = leader.replicas()[0]
        .submit(
            Request::Generation(Box::new(request(20))),
            Some(0),
            Some(decode_a_target),
        )
        .await
        .unwrap();

    // Decode A receives initial `Follow`.
    let follow = a_follow_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("decode A must receive initial Follow");
    assert_eq!(follow.owner, 301);

    // Clear pre-planned `decode` (simulating a program swap / target invalidation) so Handoff
    // re-routes through `routes.route()`, which chooses Decode B instead of Decode A!
    let _ = leader.wal().clear_decodes_and_snapshot_active();
    handoff_tx.send(()).unwrap();

    // Consume continuation output from Decode B.
    let mut got_token = false;
    while let Some(ev) = events.recv().await {
        if matches!(ev, Event::TextToken { id: 42, .. }) {
            got_token = true;
        }
    }
    assert!(
        got_token,
        "re-routed continuation must complete on decode B"
    );

    // Decode A MUST have received `ToEngine::CancelFollow` because Handoff landed on Decode B!
    let cancel = a_cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("re-routed Handoff to Decode B must cancel original Follow on Decode A");
    assert_eq!(cancel.session, 5);
    assert_eq!(cancel.owner, 301);

    p_client.detach();
    d_a_client.detach();
    d_b_client.detach();
    let _ = p_thread.join();
    let _ = d_a_thread.join();
    let _ = d_b_thread.join();
}

/// End-to-end daemon `CacheView` test (`HANDOFF.md:453-456`):
/// 1. Connecting two replicas enables scheduler cache reporting (`CacheSync { reporting: Some(true) }`).
/// 2. A `FromEngine::CacheDelta` emitted by replica 0 is immediately synced to replica 1's router.
/// 3. Submitting a generation request to replica 0 pushes `CACHE_TIER_EXPECTED` blocks to replica 1
///    ahead of prefill completion, and finishing/dropping the request deterministically clears
///    unconfirmed expected keys (`tiers == 0`).
#[tokio::test]
async fn cache_view_syncs_deltas_and_expected_blocks_across_multi_replica_engines() {
    use std::os::unix::net::UnixStream;
    use std::sync::Mutex;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;
    use storage::key::{
        CACHE_TIER_DEVICE, CACHE_TIER_EXPECTED, CacheContextDecl, CacheKeyScope, PromptCacheKeys,
    };

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let make_client = |engine_id: u64| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let engine_read = Connection::new(engine_sock.try_clone().unwrap()).unwrap();
        let engine_write = Arc::new(Mutex::new(Connection::new(engine_sock).unwrap()));
        let client = Arc::new(
            EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_id,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, engine_read, engine_write)
    };

    let (client0, mut conn0, writer0) = make_client(1);
    let (client1, mut conn1, _writer1) = make_client(2);

    let (sync0_tx, sync0_rx) = std::sync::mpsc::channel();
    let (delta0_tx, delta0_rx) = std::sync::mpsc::channel::<wire::CacheDelta>();
    let delta_writer0 = Arc::clone(&writer0);
    let t0_delta = std::thread::spawn(move || {
        while let Ok(delta) = delta0_rx.recv() {
            let _ = delta_writer0.lock().unwrap().deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::CacheDelta(delta)),
            });
        }
    });
    let t0 = std::thread::spawn(move || {
        while let Ok(frame) = conn0.recv_next::<wire::ToEngine>() {
            match frame.kind {
                Some(to_engine::Kind::CacheSync(sync)) => {
                    let _ = sync0_tx.send(sync);
                }
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = writer0.lock().unwrap().deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 500,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                }
                _ => {}
            }
        }
    });

    let (sync1_tx, sync1_rx) = std::sync::mpsc::channel();
    let t1 = std::thread::spawn(move || {
        while let Ok(frame) = conn1.recv_next::<wire::ToEngine>() {
            if let Some(to_engine::Kind::CacheSync(sync)) = frame.kind {
                let _ = sync1_tx.send(sync);
            }
        }
    });

    let leader = crate::test_support::leader_over(
        "cache-sync-model".into(),
        vec![Arc::clone(&client0), Arc::clone(&client1)],
    );

    // 1. Both replicas must receive `reporting = Some(true)` because `total_schedulers == 2 > 1`.
    let recv_reporting = |rx: &std::sync::mpsc::Receiver<wire::CacheSync>| {
        for _ in 0..8 {
            let sync = rx.recv_timeout(Duration::from_secs(2)).expect("CacheSync");
            if sync.reporting == Some(true) {
                return true;
            }
        }
        false
    };
    assert!(
        recv_reporting(&sync0_rx),
        "replica 0 must enable cache reporting"
    );
    assert!(
        recv_reporting(&sync1_rx),
        "replica 1 must enable cache reporting"
    );

    // 2. Replica 0 emits a `CacheDelta` with scope + confirmed block 0.
    let scope = CacheKeyScope {
        computation: [0x5A; 32],
        block_size: 16,
        contexts: vec![CacheContextDecl {
            overwrite: false,
            window: 0,
        }],
    };
    let mut gen_req = request(32);
    gen_req.prompt_token_ids = (0..32).collect();
    let keys = PromptCacheKeys::compute(&scope, &gen_req.prompt_token_ids, None, 0)
        .expect("prompt keys")
        .context_keys(0)
        .to_vec();
    assert_eq!(keys.len(), 2);

    delta0_tx
        .send(wire::CacheDelta {
            scheduler: 0,
            reset: true,
            scope: Some(proto::request::cache_scope_to_wire(&scope)),
            entries: vec![wire::CacheEntry {
                key_prefix: keys[0],
                tiers: u32::from(CACHE_TIER_DEVICE),
            }],
        })
        .unwrap();

    let mut saw_confirmed = false;
    for _ in 0..8 {
        let sync = sync1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("confirmed CacheSync on replica 1");
        if sync.slots.iter().any(|slot| {
            slot.replica == 0
                && slot.scheduler == 0
                && slot
                    .entries
                    .iter()
                    .any(|e| e.key_prefix == keys[0] && e.tiers == u32::from(CACHE_TIER_DEVICE))
        }) {
            saw_confirmed = true;
            break;
        }
    }
    assert!(
        saw_confirmed,
        "replica 1 must receive confirmed block 0 from replica 0"
    );

    // 3. Submitting `gen_req` to replica 0 must push `CACHE_TIER_EXPECTED` for unconfirmed block 1
    //    (and NOT re-emit already confirmed block 0) to replica 1.
    let (events, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(gen_req)), Some(0), None)
        .await
        .unwrap();

    let mut saw_expected = false;
    for _ in 0..8 {
        let sync = sync1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected CacheSync on replica 1");
        if sync.slots.iter().any(|slot| {
            slot.replica == 0
                && slot.scheduler == 0
                && slot
                    .entries
                    .iter()
                    .any(|e| e.key_prefix == keys[1] && e.tiers == u32::from(CACHE_TIER_EXPECTED))
        }) {
            saw_expected = true;
            break;
        }
    }
    assert!(
        saw_expected,
        "replica 1 must receive expected block 1 immediately on submission"
    );

    // 4. Dropping the request stream before block 1 commits must clear block 1 (`tiers == 0`).
    drop(events);
    let mut saw_cleared = false;
    for _ in 0..8 {
        let sync = sync1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("clear CacheSync on replica 1");
        if sync.slots.iter().any(|slot| {
            slot.replica == 0
                && slot.scheduler == 0
                && slot
                    .entries
                    .iter()
                    .any(|e| e.key_prefix == keys[1] && e.tiers == 0)
        }) {
            saw_cleared = true;
            break;
        }
    }
    assert!(
        saw_cleared,
        "dropping an unconfirmed request must deterministically clear its expected blocks"
    );

    drop(delta0_tx);
    client0.detach();
    client1.detach();
    let _ = t0_delta.join();
    let _ = t0.join();
    let _ = t1.join();
}

/// Behavioral test for `HANDOFF.md:1429-1434`:
/// 1. When `SetTransfer` fails on the source engine, WAL state (`transfer`, `decode`) is never
///    mutated ahead of engine confirmation.
/// 2. When `SetTransfer` succeeds, `confirm_transfer_if_placed` commits `decode = Some(dest)`
///    once so the subsequent `MigrationCause::Handoff` migrates directly to `dest` without a
///    second `Route` RPC.
#[tokio::test]
async fn confirmed_transfer_commits_single_decode_target_and_failed_rpc_leaves_wal_untouched() {
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let make_client = |engine_id: u64| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let engine_end = Connection::new(engine_sock).unwrap();
        let client = Arc::new(
            EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_id,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, engine_end)
    };

    let (p_client, mut p_conn) = make_client(1);
    let (d1_client, mut d1_conn) = make_client(2);
    let (d2_client, mut d2_conn) = make_client(3);

    let extra_routes = Arc::new(AtomicUsize::new(0));
    let extra_routes_p = Arc::clone(&extra_routes);
    let extra_routes_d1 = Arc::clone(&extra_routes);
    let extra_routes_d2 = Arc::clone(&extra_routes);
    let (handoff_tx, handoff_rx) = std::sync::mpsc::channel::<()>();

    // Prefill replica 0: fails the first `SetTransfer`, succeeds the second; counts any unexpected
    // `Route` calls and answers `RouteBatch` by picking replica 2 (slot 2).
    let p_thread = std::thread::spawn(move || {
        let mut set_transfer_calls = 0usize;
        let mut active_req_id = None;
        while let Ok(msg) = p_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    active_req_id = Some(req_id);
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 701,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::RouteBatch(batch)),
                })) => {
                    let d2_slot = batch
                        .slots
                        .iter()
                        .position(|s| s.replica == 2)
                        .expect("replica 2 present") as u32;
                    let results = batch
                        .items
                        .iter()
                        .map(|_| wire::RoutedSlot {
                            decode_slot: Some(d2_slot),
                        })
                        .collect();
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: batch.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::RoutedBatch(
                                wire::RoutedBatch { results },
                            )),
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::SetTransfer(st)),
                })) => {
                    set_transfer_calls += 1;
                    let error = if set_transfer_calls == 1 {
                        "injected set_transfer failure".to_owned()
                    } else {
                        String::new()
                    };
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: st.id,
                            error,
                            reports: None,
                        })),
                    });
                    if set_transfer_calls == 2
                        && handoff_rx.recv().is_ok()
                        && let Some(req_id) = active_req_id
                    {
                        let (ev, _) =
                            migratable(MigrationCause::Handoff, 0, &[]).to_wire(RequestId(req_id));
                        let _ = p_conn.deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Events(wire::Events {
                                events: vec![ev],
                            })),
                        });
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(_)),
                })) => {
                    extra_routes_p.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    });

    let d1_thread = std::thread::spawn(move || {
        while let Ok(msg) = d1_conn.recv_next::<wire::ToEngine>() {
            if matches!(
                msg.kind,
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(_)),
                }))
            ) {
                extra_routes_d1.fetch_add(1, Ordering::SeqCst);
            }
        }
    });

    let d2_thread = std::thread::spawn(move || {
        while let Ok(msg) = d2_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = d2_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 702,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let (tok, _) = Event::TextToken {
                        id: 99,
                        logprob: None,
                    }
                    .to_wire(RequestId(req_id));
                    let (fin, _) = Event::Finished {
                        reason: proto::request::FinishReason::Stop,
                        stop_reason: None,
                        prompt_tokens: 16,
                        completion_tokens: 1,
                    }
                    .to_wire(RequestId(req_id));
                    let _ = d2_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events {
                            events: vec![tok, fin],
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(_)),
                })) => {
                    extra_routes_d2.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    });

    let leader = crate::test_support::leader_over(
        "single-target-model".into(),
        vec![
            Arc::clone(&p_client),
            Arc::clone(&d1_client),
            Arc::clone(&d2_client),
        ],
    );
    let (mut events, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(request(16))), Some(0), None)
        .await
        .unwrap();

    // 1. First re-evaluation fails `SetTransfer`: WAL must remain completely untouched
    //    (`transfer == false`, `decode == None`).
    let epoch1 = leader.replicas.advance_program_epoch();
    let active1 = leader.wal().clear_decodes_and_snapshot_active();
    assert_eq!(active1.len(), 1);
    assert_eq!(active1[0].prompt_len, 4);
    assert_eq!(active1[0].generated_len, 0);
    leader
        .replicas
        .reevaluate_transfers(epoch1, leader.wal(), active1)
        .await;
    {
        let entry = leader
            .wal()
            .lock()
            .entries
            .get(&events.wal_id)
            .cloned()
            .unwrap();
        let guard = lock_entry(&entry);
        assert_eq!(
            guard.decode, None,
            "failed SetTransfer must not set WAL decode"
        );
        let Some(Request::Generation(gen_req)) = &guard.request else {
            panic!("generation request present");
        };
        assert!(
            !gen_req.transfer,
            "failed SetTransfer must not mutate WAL transfer"
        );
    }

    // 2. Second re-evaluation succeeds: WAL commits `transfer == true` AND `decode == Some((2, 0))`
    //    so Handoff migrates straight to replica 2 with ZERO extra `Route` RPC calls.
    let epoch2 = leader.replicas.advance_program_epoch();
    let active2 = leader.wal().clear_decodes_and_snapshot_active();
    leader
        .replicas
        .reevaluate_transfers(epoch2, leader.wal(), active2)
        .await;
    {
        let entry = leader
            .wal()
            .lock()
            .entries
            .get(&events.wal_id)
            .cloned()
            .unwrap();
        let guard = lock_entry(&entry);
        assert_eq!(
            guard.decode,
            Some((2, 0)),
            "confirmed SetTransfer must record the single chosen decode target"
        );
    }

    handoff_tx.send(()).unwrap();
    let mut got_token = false;
    while let Some(ev) = events.recv().await {
        if matches!(ev, Event::TextToken { id: 99, .. }) {
            got_token = true;
        }
    }
    assert!(got_token, "handoff must complete on replica 2");
    assert_eq!(
        extra_routes.load(Ordering::SeqCst),
        0,
        "Handoff must reuse the single chosen decode target without re-running Route"
    );

    p_client.detach();
    d1_client.detach();
    d2_client.detach();
    let _ = p_thread.join();
    let _ = d1_thread.join();
    let _ = d2_thread.join();
}

/// Regression tests for `#2248` P1-1:
/// 1. Single-scheduler `Replica::install_engine` replaces the existing client count instead of
///    double-counting old + new, keeping `reporting == false` with zero `CacheSync` frames.
/// 2. Scaling down `2 -> 1` when no cached slots exist still broadcasts `reporting: Some(false)`
///    so the surviving engine turns off `cache_reporting`.
#[tokio::test]
async fn single_scheduler_install_engine_keeps_reporting_off_and_empty_scale_down_sends_false() {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{self, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let make_client = |engine_id: u64| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let mut engine_conn = Connection::new(engine_sock).unwrap();
        let (sync_tx, sync_rx) = std::sync::mpsc::channel::<wire::CacheSync>();
        let thread = std::thread::spawn(move || {
            while let Ok(frame) = engine_conn.recv_next::<wire::ToEngine>() {
                if let Some(to_engine::Kind::CacheSync(sync)) = frame.kind {
                    let _ = sync_tx.send(sync);
                }
            }
        });
        let client = Arc::new(
            EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_id,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, sync_rx, thread)
    };

    // 1. Start single-replica single-scheduler deployment: reporting stays false, zero frames.
    let (c0_old, rx0_old, t0_old) = make_client(1);
    let leader = crate::test_support::leader_over("single-sched".into(), vec![Arc::clone(&c0_old)]);
    assert!(!leader.replicas.cache_view.reporting());

    // Replace replica 0's engine via `Replica::install_engine` (simulating relaunch / standby
    // promotion where `replica.client()` still holds `c0_old` during `on_client_installed`).
    let (c0_new, rx0_new, t0_new) = make_client(2);
    leader.replicas()[0].install_engine(Arc::clone(&c0_new));
    assert!(
        !leader.replicas.cache_view.reporting(),
        "replacing a single-scheduler client must not double-count schedulers or enable reporting"
    );
    assert!(
        rx0_old.try_recv().is_err(),
        "old single-scheduler client must receive zero CacheSync frames"
    );
    assert!(
        rx0_new.try_recv().is_err(),
        "new single-scheduler client must receive zero CacheSync frames"
    );

    // 2. Scale up to 2 replicas (still with empty cache slots): reporting flips true.
    let (c1, rx1, t1) = make_client(3);
    let r0 = Arc::clone(&leader.replicas()[0]);
    let r1 = leader.replicas.create_replica_optional(
        &crate::config::Config::default(),
        Some(Arc::clone(&c1)),
        Arc::new(crate::updates::observe::Observer::new(Duration::from_secs(
            60,
        ))),
        crate::test_support::recorder(),
        1,
    );
    leader
        .replicas
        .replace_serving(vec![Arc::clone(&r0), Arc::clone(&r1)]);
    assert!(leader.replicas.cache_view.reporting());
    let wait_reporting = |rx: &std::sync::mpsc::Receiver<wire::CacheSync>, want: bool| {
        for _ in 0..8 {
            let sync = rx.recv_timeout(Duration::from_secs(2)).expect("CacheSync");
            if sync.reporting == Some(want) {
                return true;
            }
        }
        false
    };
    assert!(wait_reporting(&rx0_new, true));
    assert!(wait_reporting(&rx1, true));

    // 3. Scale back down 2 -> 1 while `CacheView` slots are completely empty: surviving replica 0
    //    MUST still receive `reporting: Some(false)` to disable `cache_reporting`.
    assert!(
        leader
            .replicas
            .cache_view
            .full_snapshot(false)
            .slots
            .is_empty()
    );
    leader.replicas.replace_serving(vec![Arc::clone(&r0)]);
    assert!(!leader.replicas.cache_view.reporting());
    assert!(
        wait_reporting(&rx0_new, false),
        "2 -> 1 scale-down with empty cache slots must still broadcast reporting: Some(false)"
    );

    c0_old.detach();
    c0_new.detach();
    c1.detach();
    let _ = t0_old.join();
    let _ = t0_new.join();
    let _ = t1.join();
}

/// Regression tests for `#2248` P1-2:
/// 1. Dropping a pending `Migrator::submit` future while awaiting `hold.submit` deterministically
///    clears provisional `CACHE_TIER_EXPECTED` keys from `CacheView` and sibling mirrors.
/// 2. `RequestEvents::migrate` rebinds `CACHE_TIER_EXPECTED` when the target engine returns an
///    `accepted_scheduler` different from the initially requested scheduler.
#[tokio::test]
async fn dropped_submit_future_clears_expected_blocks_and_migrate_rebinds_accepted_scheduler() {
    use std::os::unix::net::UnixStream;
    use std::sync::Mutex;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;
    use storage::key::{CACHE_TIER_EXPECTED, CacheContextDecl, CacheKeyScope, PromptCacheKeys};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let make_client = |engine_id: u64, schedulers: u32| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let engine_read = Connection::new(engine_sock.try_clone().unwrap()).unwrap();
        let engine_write = Arc::new(Mutex::new(Connection::new(engine_sock).unwrap()));
        let mut info = crate::test_support::engine_info();
        info.schedulers = schedulers;
        let client = Arc::new(
            EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                info,
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_id,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, engine_read, engine_write)
    };

    let (client0, mut conn0, writer0) = make_client(1, 1);
    let (client1, mut conn1, writer1) = make_client(2, 2);

    let (sync0_tx, sync0_rx) = std::sync::mpsc::channel();
    let (sync1_tx, sync1_rx) = std::sync::mpsc::channel();
    let (submit0_seen_tx, submit0_seen_rx) = std::sync::mpsc::channel::<u64>();
    let (release_handoff_tx, release_handoff_rx) = std::sync::mpsc::channel::<()>();

    // Engine 0: holds the first Submit without replying `Accepted` (cancelled by test), accepts
    // the second Submit and immediately triggers `MigrationCause::Handoff`.
    let w0 = Arc::clone(&writer0);
    let t0 = std::thread::spawn(move || {
        let mut submit_count = 0usize;
        while let Ok(frame) = conn0.recv_next::<wire::ToEngine>() {
            match frame.kind {
                Some(to_engine::Kind::CacheSync(sync)) => {
                    let _ = sync0_tx.send(sync);
                }
                Some(to_engine::Kind::Submit(sub)) => {
                    submit_count += 1;
                    let req_id = sub.requests[0].id;
                    let _ = submit0_seen_tx.send(req_id);
                    if submit_count == 2 {
                        let _ = w0.lock().unwrap().deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                                request: req_id,
                                scheduler: 0,
                                engine_request: 801,
                                session: None,
                                owner: None,
                                endpoint: None,
                            })),
                        });
                        if release_handoff_rx.recv().is_ok() {
                            let (ev, _) = migratable(MigrationCause::Handoff, 0, &[])
                                .to_wire(RequestId(req_id));
                            let _ = w0.lock().unwrap().deliver(&wire::FromEngine {
                                kind: Some(from_engine::Kind::Events(wire::Events {
                                    events: vec![ev],
                                })),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    });

    // Engine 1 (2 schedulers): accepts migrated Submit on scheduler 1 even when requested on
    // scheduler 0.
    let w1 = Arc::clone(&writer1);
    let t1 = std::thread::spawn(move || {
        while let Ok(frame) = conn1.recv_next::<wire::ToEngine>() {
            match frame.kind {
                Some(to_engine::Kind::CacheSync(sync)) => {
                    let _ = sync1_tx.send(sync);
                }
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = w1.lock().unwrap().deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 1,
                            engine_request: 802,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                }
                _ => {}
            }
        }
    });

    let leader = crate::test_support::leader_over(
        "cancel-and-rebind".into(),
        vec![Arc::clone(&client0), Arc::clone(&client1)],
    );

    let scope = CacheKeyScope {
        computation: [0x33; 32],
        block_size: 16,
        contexts: vec![CacheContextDecl {
            overwrite: false,
            window: 0,
        }],
    };
    let wire_scope = proto::request::cache_scope_to_wire(&scope);
    let init_delta = |writer: &Arc<Mutex<Connection>>, scheduler: u32| {
        writer
            .lock()
            .unwrap()
            .deliver(&wire::FromEngine {
                kind: Some(from_engine::Kind::CacheDelta(wire::CacheDelta {
                    scheduler,
                    reset: true,
                    scope: Some(wire_scope.clone()),
                    entries: Vec::new(),
                })),
            })
            .unwrap();
    };
    init_delta(&writer0, 0);
    init_delta(&writer1, 0);
    init_delta(&writer1, 1);

    let wait_slot = |rx: &std::sync::mpsc::Receiver<wire::CacheSync>,
                     replica: u32,
                     scheduler: u32,
                     key: Option<(u64, u32)>| {
        for _ in 0..32 {
            let sync = rx.recv_timeout(Duration::from_secs(2)).expect("CacheSync");
            if sync.slots.iter().any(|s| {
                s.replica == replica
                    && s.scheduler == scheduler
                    && match key {
                        None => s.reset,
                        Some((k, tiers)) => s
                            .entries
                            .iter()
                            .any(|e| e.key_prefix == k && e.tiers == tiers),
                    }
            }) {
                return true;
            }
        }
        false
    };
    assert!(wait_slot(&sync1_rx, 0, 0, None));
    assert!(wait_slot(&sync0_rx, 1, 0, None));
    assert!(wait_slot(&sync0_rx, 1, 1, None));

    let mut req1 = request(32);
    req1.prompt_token_ids = (0..32).collect();
    let keys = PromptCacheKeys::compute(&scope, &req1.prompt_token_ids, None, 0)
        .expect("prompt keys")
        .context_keys(0)
        .to_vec();
    assert_eq!(keys.len(), 2);

    // Part A: Start submit future on replica 0, wait until engine 0 receives Submit and engine 1
    // sees `CACHE_TIER_EXPECTED`, then drop the pending future before `Accepted` arrives.
    {
        let replica0 = Arc::clone(&leader.replicas()[0]);
        let req1_clone = req1.clone();
        let mut pending = Box::pin(async move {
            replica0
                .submit(Request::Generation(Box::new(req1_clone)), Some(0), None)
                .await
        });
        tokio::select! {
            _ = &mut pending => panic!("first submit must remain pending without Accepted"),
            _ = tokio::task::spawn_blocking(move || {
                submit0_seen_rx.recv_timeout(Duration::from_secs(2)).expect("submit 1 seen");
            }) => {}
        }
        assert!(
            wait_slot(
                &sync1_rx,
                0,
                0,
                Some((keys[0], u32::from(CACHE_TIER_EXPECTED)))
            ),
            "pending submit must publish provisional expected keys"
        );
        // Drop the in-flight submit future!
        drop(pending);
    }
    assert!(
        wait_slot(&sync1_rx, 0, 0, Some((keys[0], 0))),
        "dropping a pending submit future must clear provisional expected keys with zero leak"
    );
    let snap = leader.replicas.cache_view.full_snapshot(true);
    assert!(
        snap.slots.iter().all(|s| s.entries.is_empty()),
        "CacheView must hold zero leaked expected entries after dropped submit"
    );

    // Part B: Submit second request on replica 0 targeting decode `(1, 0)`, trigger Handoff, and
    // verify `migrate` rebinds `CACHE_TIER_EXPECTED` onto actual `accepted_scheduler = 1`.
    let next = leader.replicas()[1].next_target(0);
    let (mut events, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(req1)), Some(0), Some(next))
        .await
        .unwrap();
    release_handoff_tx.send(()).unwrap();
    // Drive `events.recv()` until the handoff submits and rebinds onto `(1, 1)`.
    let recv_task = tokio::spawn(async move {
        let _ = events.recv().await;
    });
    let expected_key = keys[0];
    let rebound = tokio::task::spawn_blocking(move || {
        wait_slot(
            &sync0_rx,
            1,
            1,
            Some((expected_key, u32::from(CACHE_TIER_EXPECTED))),
        )
    })
    .await
    .unwrap();
    assert!(
        rebound,
        "migrate must rebind expected blocks to actual accepted_scheduler (1, 1)"
    );
    let snap = leader.replicas.cache_view.full_snapshot(true);
    let has_on = |replica: u32, scheduler: u32| {
        snap.slots.iter().any(|s| {
            s.replica == replica
                && s.scheduler == scheduler
                && s.entries.iter().any(|e| {
                    e.key_prefix == expected_key && e.tiers == u32::from(CACHE_TIER_EXPECTED)
                })
        })
    };
    assert!(
        !has_on(1, 0),
        "old requested scheduler (1, 0) must not retain provisional expected blocks after rebind"
    );
    assert!(
        has_on(1, 1),
        "accepted scheduler (1, 1) must hold provisional expected blocks after rebind"
    );
    recv_task.abort();

    client0.detach();
    client1.detach();
    let _ = t0.join();
    let _ = t1.join();
}

/// Regression test for `#2248` P1-3: when `Event::End(Migratable(Handoff))` arrives from the
/// source engine BEFORE `EngineReply::Operated` for `SetTransfer`, pre-staging `guard.decode`
/// guarantees `RequestEvents::migrate` still lands on the single chosen `confirm.dest` with zero
/// extra `Route` RPCs.
#[tokio::test]
async fn handoff_racing_ahead_of_set_transfer_reply_hits_staged_decode_target() {
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let make_client = |engine_id: u64| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let engine_end = Connection::new(engine_sock).unwrap();
        let client = Arc::new(
            EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_id,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, engine_end)
    };

    let (p_client, mut p_conn) = make_client(1);
    let (d1_client, mut d1_conn) = make_client(2);
    let (d2_client, mut d2_conn) = make_client(3);

    let extra_routes = Arc::new(AtomicUsize::new(0));
    let extra_routes_p = Arc::clone(&extra_routes);
    let extra_routes_d1 = Arc::clone(&extra_routes);
    let extra_routes_d2 = Arc::clone(&extra_routes);
    let (release_operated_tx, release_operated_rx) = std::sync::mpsc::channel::<()>();

    // Source replica 0: upon receiving `SetTransfer`, emits `Event::End(Migratable(Handoff))`
    // FIRST and holds back `EngineReply::Operated` until the test confirms migration completed on
    // replica 2!
    let p_thread = std::thread::spawn(move || {
        let mut active_req_id = None;
        while let Ok(msg) = p_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    active_req_id = Some(req_id);
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 901,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::RouteBatch(batch)),
                })) => {
                    let d2_slot = batch
                        .slots
                        .iter()
                        .position(|s| s.replica == 2)
                        .expect("replica 2 present") as u32;
                    let results = batch
                        .items
                        .iter()
                        .map(|_| wire::RoutedSlot {
                            decode_slot: Some(d2_slot),
                        })
                        .collect();
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: batch.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::RoutedBatch(
                                wire::RoutedBatch { results },
                            )),
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::SetTransfer(st)),
                })) => {
                    // Send Handoff event BEFORE replying Operated!
                    if let Some(req_id) = active_req_id {
                        let (ev, _) =
                            migratable(MigrationCause::Handoff, 0, &[]).to_wire(RequestId(req_id));
                        let _ = p_conn.deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Events(wire::Events {
                                events: vec![ev],
                            })),
                        });
                    }
                    let _ = release_operated_rx.recv();
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: st.id,
                            error: String::new(),
                            reports: None,
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(_)),
                })) => {
                    extra_routes_p.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    });

    let d1_thread = std::thread::spawn(move || {
        while let Ok(msg) = d1_conn.recv_next::<wire::ToEngine>() {
            if matches!(
                msg.kind,
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(_)),
                }))
            ) {
                extra_routes_d1.fetch_add(1, Ordering::SeqCst);
            }
        }
    });

    let d2_thread = std::thread::spawn(move || {
        while let Ok(msg) = d2_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = d2_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 902,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let (tok, _) = Event::TextToken {
                        id: 77,
                        logprob: None,
                    }
                    .to_wire(RequestId(req_id));
                    let (fin, _) = Event::Finished {
                        reason: proto::request::FinishReason::Stop,
                        stop_reason: None,
                        prompt_tokens: 16,
                        completion_tokens: 1,
                    }
                    .to_wire(RequestId(req_id));
                    let _ = d2_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events {
                            events: vec![tok, fin],
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(_)),
                })) => {
                    extra_routes_d2.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    });

    let leader = crate::test_support::leader_over(
        "early-handoff-race".into(),
        vec![
            Arc::clone(&p_client),
            Arc::clone(&d1_client),
            Arc::clone(&d2_client),
        ],
    );
    let (mut events, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(request(16))), Some(0), None)
        .await
        .unwrap();

    let epoch = leader.replicas.advance_program_epoch();
    let active = leader.wal().clear_decodes_and_snapshot_active();
    let replicas = Arc::clone(&leader.replicas);
    let wal = Arc::clone(leader.wal());
    let reeval = tokio::spawn(async move {
        replicas.reevaluate_transfers(epoch, &wal, active).await;
    });

    // While `SetTransfer` Operated is still blocked, the early Handoff event must already migrate
    // straight to replica 2 using the pre-staged `guard.decode == Some((2, 0))`!
    let mut got_token = false;
    while let Some(ev) = events.recv().await {
        if matches!(ev, Event::TextToken { id: 77, .. }) {
            got_token = true;
        }
    }
    assert!(got_token, "early Handoff must complete on staged replica 2");
    assert_eq!(
        extra_routes.load(Ordering::SeqCst),
        0,
        "early Handoff ahead of SetTransfer reply must hit pre-staged decode without extra Route"
    );

    // Now unblock `SetTransfer` Operated and ensure `reevaluate_transfers` exits cleanly.
    release_operated_tx.send(()).unwrap();
    reeval.await.unwrap();

    p_client.detach();
    d1_client.detach();
    d2_client.detach();
    let _ = p_thread.join();
    let _ = d1_thread.join();
    let _ = d2_thread.join();
}

#[tokio::test]
async fn wal_stream_skips_replay_when_disabled_and_retains_zero_copy_rows_after_finish() {
    // 1. Disabled mode (`sanitizer.enabled = false`) records zero rows and pins zero host RAM.
    let disabled_replay = Arc::new(ReplayBuffer::with_recording(
        crate::leader::replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
        false,
    ));
    let (engine_off, _) = scripted_client(1, |_| {
        vec![
            Event::Scheduled {
                queued_at: 0.0,
                scheduled_at: 0.0,
                cached_tokens: 0,
            },
            Event::TextToken {
                id: 501,
                logprob: None,
            },
            Event::TextToken {
                id: 502,
                logprob: None,
            },
            Event::TextToken {
                id: 503,
                logprob: None,
            },
            Event::Finished {
                prompt_tokens: 2048,
                completion_tokens: 3,
                reason: proto::request::FinishReason::Stop,
                stop_reason: None,
            },
        ]
    });
    let hold_off = Arc::new(AdmissionGate::new());
    hold_off.set_target(GateTarget::Engine(Arc::new(engine_off)));
    let migrator_off = Migrator::new(Arc::clone(&hold_off), 0, None).with_wal_and_replay(
        Arc::new(Wal::new()),
        Arc::clone(&disabled_replay),
        0,
    );
    let mut big_prompt = request(1);
    big_prompt.prompt_token_ids = (1..=2048u32).collect();
    let (mut events_off, _) = migrator_off
        .submit(Request::Generation(Box::new(big_prompt)), None, None)
        .await
        .unwrap();
    while events_off.recv().await.is_some() {}
    assert!(disabled_replay.is_empty());
    assert_eq!(disabled_replay.used_bytes(), 0);

    // 2. Enabled mode records by WAL reference (single backing log accounting across all decode
    //    steps) and detaches cleanly on `Finished` so snapshots remain intact with D=4 follow-up.
    let wal = Arc::new(Wal::new());
    let enabled_replay = Arc::new(ReplayBuffer::with_recording(
        crate::leader::replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
        true,
    ));
    let generated: Vec<u32> = (10_000..10_010u32).collect();
    let gen_clone = generated.clone();
    let (engine_on, _) = scripted_client(1, move |_| {
        let mut evs = vec![Event::Scheduled {
            queued_at: 0.0,
            scheduled_at: 0.0,
            cached_tokens: 0,
        }];
        for &id in &gen_clone {
            evs.push(Event::TextToken { id, logprob: None });
        }
        evs.push(Event::Finished {
            prompt_tokens: 32_768,
            completion_tokens: gen_clone.len(),
            reason: proto::request::FinishReason::Stop,
            stop_reason: None,
        });
        evs
    });
    let hold_on = Arc::new(AdmissionGate::new());
    hold_on.set_target(GateTarget::Engine(Arc::new(engine_on)));
    let migrator_on = Migrator::new(Arc::clone(&hold_on), 0, None).with_wal_and_replay(
        Arc::clone(&wal),
        Arc::clone(&enabled_replay),
        0,
    );
    let prompt_tokens: Vec<u32> = (1..=32_768u32).collect();
    let mut req = request(2);
    req.prompt_token_ids = prompt_tokens.clone();
    let (mut events_on, _) = migrator_on
        .submit(Request::Generation(Box::new(req)), None, None)
        .await
        .unwrap();
    while events_on.recv().await.is_some() {}
    assert_eq!(wal.active_count(), 0);

    let batches = enabled_replay.snapshot(&proto::replay::ReplayFilter {
        max_total_tokens: 100_000,
        max_row_tokens: Some(100_000),
        max_batches: 4,
        exclude_multimodal: true,
    });
    assert_eq!(batches.len(), 2, "expected both prefill and decode batches");
    let one_backing_bytes = (prompt_tokens.len() + generated.len()) * std::mem::size_of::<u32>();
    assert!(
        enabled_replay.used_bytes() < one_backing_bytes + 4096,
        "shared WAL backing must be counted once (~{} B), got {} B",
        one_backing_bytes,
        enabled_replay.used_bytes()
    );

    let prefill = batches
        .iter()
        .find(|b| b.rows[0].kind == proto::replay::ReplayKind::Prefill)
        .expect("prefill batch retained after finish");
    assert_eq!(prefill.rows[0].step_tokens, prompt_tokens);
    assert_eq!(prefill.rows[0].followup_tokens, generated[..4]);

    let decode = batches
        .iter()
        .find(|b| b.rows[0].kind == proto::replay::ReplayKind::Decode)
        .expect("decode batch retained after finish");
    assert_eq!(decode.rows[0].prefix_tokens, prompt_tokens);
    assert_eq!(decode.rows[0].step_tokens, vec![generated[0]]);
    assert_eq!(decode.rows[0].followup_tokens, generated[1..5]);
}

/// Long-output requests (e.g., 8,192 generated tokens) whose `WalRowRef` rows only read the
/// initial prefill/decode prefix + `MAX_FOLLOWUP_TOKENS` truncate and shrink their detached
/// `WalTokenLog` backing to `max_end` on both finish and checkpoint so
/// actual resident host RAM stays strictly bounded by `ReplayBuffer::used_bytes()`.
#[tokio::test]
async fn detached_long_output_wal_log_truncates_to_referenced_bound_and_matches_replay_bytes() {
    let prompt_tokens: Vec<u32> = (10..26).collect(); // 16 prompt tokens
    let gen_count = 8_192usize;
    let generated: Vec<u32> = (1000..1000 + gen_count as u32).collect();

    let replay = Arc::new(ReplayBuffer::with_recording(
        crate::leader::replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
        true,
    ));

    // 1. Finish path (`detach_replay_log_and_clear_entry`).
    let gen_for_finish = generated.clone();
    let (engine_fin, _) = scripted_client(1, move |_| {
        let mut evs = vec![Event::Scheduled {
            queued_at: 0.0,
            scheduled_at: 0.0,
            cached_tokens: 0,
        }];
        for &tok in &gen_for_finish {
            evs.push(Event::TextToken {
                id: tok,
                logprob: None,
            });
        }
        evs.push(Event::Finished {
            prompt_tokens: 16,
            completion_tokens: gen_for_finish.len(),
            reason: proto::request::FinishReason::Stop,
            stop_reason: None,
        });
        evs
    });
    let hold_fin = Arc::new(AdmissionGate::new());
    hold_fin.set_target(GateTarget::Engine(Arc::new(engine_fin)));
    let migrator_fin = Migrator::new(Arc::clone(&hold_fin), 0, None).with_wal_and_replay(
        Arc::new(Wal::new()),
        Arc::clone(&replay),
        0,
    );
    let mut req_fin = request(10);
    req_fin.prompt_token_ids = prompt_tokens.clone();
    let (mut stream_fin, _) = migrator_fin
        .submit(Request::Generation(Box::new(req_fin)), None, None)
        .await
        .unwrap();
    while stream_fin.recv().await.is_some() {}

    let expected_cap = prompt_tokens.len() + 1 + crate::leader::replay_buffer::MAX_FOLLOWUP_TOKENS; // 21
    let expected_bytes = expected_cap * std::mem::size_of::<u32>();
    // `replay_log` is detached on finish; verify `used_bytes()` reflects the exact bounded prefix
    // (~84 B + small metadata), NOT the 32 KiB 8192-token tail, and materialized rows stay exact.
    replay.flush();
    assert!(
        replay.used_bytes() < expected_bytes + 4096,
        "used_bytes must stay bounded to referenced prefix (~{expected_bytes} B), got {}",
        replay.used_bytes()
    );
    let batches = replay.snapshot(&proto::replay::ReplayFilter {
        max_total_tokens: 4096,
        max_row_tokens: Some(4096),
        max_batches: 4,
        exclude_multimodal: true,
    });
    assert_eq!(batches.len(), 2);
    let decode = batches
        .iter()
        .find(|b| b.rows[0].kind == proto::replay::ReplayKind::Decode)
        .expect("decode row");
    assert_eq!(decode.rows[0].prefix_tokens, prompt_tokens);
    assert_eq!(decode.rows[0].step_tokens, vec![generated[0]]);
    assert_eq!(decode.rows[0].followup_tokens, generated[1..5]);

    // 2. Checkpoint path (`RequestEvents::checkpoint`) also truncates cloned detached tail.
    let replay_ckpt = Arc::new(ReplayBuffer::with_recording(
        crate::leader::replay_buffer::DEFAULT_REPLAY_BUFFER_BYTES,
        true,
    ));
    let gen_for_ckpt = generated.clone();
    let (engine_ckpt, _) = scripted_client(1, move |_| {
        let mut evs = vec![Event::Scheduled {
            queued_at: 0.0,
            scheduled_at: 0.0,
            cached_tokens: 0,
        }];
        for &tok in &gen_for_ckpt {
            evs.push(Event::TextToken {
                id: tok,
                logprob: None,
            });
        }
        evs
    });
    let hold_ckpt = Arc::new(AdmissionGate::new());
    hold_ckpt.set_target(GateTarget::Engine(Arc::new(engine_ckpt)));
    let migrator_ckpt = Migrator::new(Arc::clone(&hold_ckpt), 0, None).with_wal_and_replay(
        Arc::new(Wal::new()),
        Arc::clone(&replay_ckpt),
        0,
    );
    let mut req_ckpt = request(11);
    req_ckpt.prompt_token_ids = prompt_tokens.clone();
    let (mut stream_ckpt, _) = migrator_ckpt
        .submit(Request::Generation(Box::new(req_ckpt)), None, None)
        .await
        .unwrap();
    // Consume all 8,192 tokens without finishing, then checkpoint while live.
    let mut seen_tokens = 0usize;
    while seen_tokens < gen_count {
        if matches!(stream_ckpt.recv().await, Some(Event::TextToken { .. })) {
            seen_tokens += 1;
        }
    }
    let log_ref = Arc::clone(stream_ckpt.replay_log.as_ref().expect("live replay_log"));
    let _snap = stream_ckpt.checkpoint(0).expect("checkpoint live stream");
    assert_eq!(
        log_ref.total_len(),
        expected_cap,
        "checkpoint detached WalTokenLog must truncate 8192-token tail to exact max_end={expected_cap}"
    );
}

/// An epoch switch's race at the drain boundary: the deployment routes a request to the engine
/// that serves, and that engine begins its drain before it reads the request, since the drain
/// command and the request travel on different connections. The engine hands the request back
/// unadmitted: it states `Draining` on the request's link and then ends the request, with no
/// acceptance, as a drain's migration that stored nothing. The request runs on the engine the
/// switch made serve, which is given it as it was submitted, and the client receives the
/// request's whole output and no refusal.
#[tokio::test]
async fn a_request_that_reaches_its_engine_after_the_drain_began_completes_on_the_next() {
    use crate::test_support::holding_client;

    let (draining, link) = holding_client(1);
    let (leader, hold) = deployment(Arc::new(draining));
    let leader = Arc::new(leader);

    // The deployment's schedule routes the request to epoch 1's scheduler, which serves.
    let submitting = {
        let leader = Arc::clone(&leader);
        tokio::spawn(async move {
            leader
                .submit_routed(
                    Request::Generation(Box::new(request(3))),
                    Some((0, 0)),
                    None,
                )
                .await
        })
    };
    let (submit, mut link) = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(move || {
            let mut link = link;
            loop {
                let (frame, _) = link
                    .recv_next_with::<wire::ToEngine>()
                    .expect("the daemon's frame");
                if let Some(wire::to_engine::Kind::Submit(submit)) = frame.kind {
                    return (submit, link);
                }
            }
        }),
    )
    .await
    .expect("the daemon submits the request to the engine that serves")
    .unwrap();

    // The switch: epoch 2 serves and the replica's hold directs requests to it, and epoch 1,
    // whose drain began before it read the request, hands the request back.
    let (next, next_engine) = scripted_client(2, |arrival| match arrival {
        Arrival::Submitted(Request::Generation(request)) => {
            let mut events = vec![scheduling()];
            events.extend((0..request.max_und_tokens).map(|token| Event::TextToken {
                id: u32::from(b'a') + token as u32,
                logprob: None,
            }));
            events.push(finished(request.max_und_tokens));
            events
        }
        _ => Vec::new(),
    });
    hold.set_target(GateTarget::Engine(Arc::new(next)));
    let draining_state = wire::State {
        state: wire::EngineState::Draining as i32,
        info: None,
        error: String::new(),
        stage: String::new(),
        fault: None,
    };
    let (handed_back, _) =
        migratable(MigrationCause::Drain, 0, &[]).to_wire(RequestId(submit.requests[0].id));
    for kind in [
        wire::from_engine::Kind::State(draining_state),
        wire::from_engine::Kind::Event(handed_back),
    ] {
        link.deliver(&wire::FromEngine { kind: Some(kind) })
            .expect("the engine's frame");
    }

    let (mut events, _) = submitting.await.unwrap().expect("the request is submitted");
    let mut received = Vec::new();
    while let Some(event) = tokio::time::timeout(Duration::from_secs(5), events.recv())
        .await
        .expect("the request goes on")
    {
        received.push(event);
    }
    let tokens: Vec<u32> = received
        .iter()
        .filter_map(|event| match event {
            Event::TextToken { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(
        tokens,
        [u32::from(b'a'), u32::from(b'b'), u32::from(b'c')],
        "{received:?}"
    );
    assert!(
        matches!(
            received.last(),
            Some(Event::Finished {
                completion_tokens: 3,
                ..
            })
        ),
        "{received:?}"
    );

    // Epoch 2 was given the request as the client submitted it: nothing generated, nothing
    // carried from epoch 1.
    let resubmitted = submitted(&next_engine);
    assert_eq!(resubmitted.prompt_token_ids, [1, 2, 3, 4]);
    assert_eq!(resubmitted.max_und_tokens, 3);
    assert!(resubmitted.generated_token_ids.is_empty());
    assert!(resubmitted.cache.resume.is_none());
    assert!(resubmitted.lend.is_none());
}

/// Regression test: a stream blocked mid-migration (e.g. waiting for a replacement engine after
/// `MigrationCause::Loss`) must abort immediately with `Event::Error` when
/// `Wal::terminate_untrusted_streams` terminates it, without waiting for or submitting to a live
/// engine.
#[tokio::test]
async fn wal_termination_aborts_in_flight_migration_without_submitting_to_live_engine() {
    let hold = Arc::new(AdmissionGate::new());
    let (trial_engine, _) = scripted_client(29, |arrival| match arrival {
        Arrival::Submitted(_) => vec![
            scheduling(),
            Event::TextToken {
                id: 99,
                logprob: None,
            },
            migratable(MigrationCause::Drain, 0, &[]),
        ],
        _ => Vec::new(),
    });
    let trial_engine = Arc::new(trial_engine);
    hold.set_target(GateTarget::Engine(Arc::clone(&trial_engine)));

    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());
    let migrator =
        Migrator::new(Arc::clone(&hold), 2, None).with_wal_and_replay(Arc::clone(&wal), replay, 0);

    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(request(8))), None, None)
        .await
        .unwrap();
    assert!(matches!(events.recv().await, Some(Event::Scheduled { .. })));
    assert!(matches!(
        events.recv().await,
        Some(Event::TextToken { id: 99, .. })
    ));

    // Park the gate so the `Loss` migration blocks inside `carry_out() -> hold.ready()`.
    hold.set_target(GateTarget::Waiting);

    let wal_trigger = Arc::clone(&wal);
    let trigger = tokio::spawn(async move {
        tokio::task::yield_now().await;
        wal_trigger.terminate_untrusted_streams(
            33,
            TrialScope::Epoch { epoch: 29 },
            "rollback while migrating",
        )
    });

    let event = tokio::time::timeout(Duration::from_secs(2), events.recv())
        .await
        .expect("in-flight migration must abort immediately on WAL termination");
    assert!(
        matches!(
            event,
            Some(Event::Error { ref message }) if message.contains("rollback while migrating")
        ),
        "expected Event::Error aborting migration, got {event:?}"
    );
    assert_eq!(trigger.await.unwrap().len(), 1);
    assert_eq!(wal.active_count(), 0);
}

/// Regression for multi-replica multi-scheduler (`2 × 4` DEP4+DEP4) TOCTOU program swap:
/// `Wal::clear_decode_and_snapshot_entry` must cancel any armed `active_follow` targeting the
/// pre-swap `(replica, scheduler)` decode slot so a role flip (`P0+D1 -> D0+P1`) racing with
/// submission leaves zero orphaned streaming follows on the flipped unit.
#[tokio::test]
async fn clear_decode_and_snapshot_entry_cancels_active_follow_on_2x4_slot() {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));

    let (p_daemon, p_engine) = UnixStream::pair().unwrap();
    let mut prefill_conn = Connection::new(p_engine).unwrap();
    let prefill_client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(p_daemon.try_clone().unwrap()).unwrap(),
            Connection::new(p_daemon).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 1,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let prefill_thread = std::thread::spawn(move || {
        while let Ok(msg) = prefill_conn.recv_next::<wire::ToEngine>() {
            if let Some(to_engine::Kind::Submit(sub)) = msg.kind {
                let req_id = sub.requests[0].id;
                let _ = prefill_conn.deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                        request: req_id,
                        scheduler: 3,
                        engine_request: 700,
                        session: Some(11),
                        owner: Some(42),
                        endpoint: Some("10.0.0.10:9000".to_owned()),
                    })),
                });
            }
        }
    });

    let (d_daemon, d_engine) = UnixStream::pair().unwrap();
    let mut decode_conn = Connection::new(d_engine).unwrap();
    let decode_client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(d_daemon.try_clone().unwrap()).unwrap(),
            Connection::new(d_daemon).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::engine::client::EngineProcess {
                engine: 2,
                processes: crate::engine::ProcessSocket::new(
                    supervision.endpoint.clone(),
                    "test".to_owned(),
                ),
                control: None,
            },
        )
        .unwrap(),
    );
    let (follow_tx, follow_rx) = std::sync::mpsc::channel();
    let (cancel_tx, cancel_rx) = std::sync::mpsc::channel();
    let decode_thread = std::thread::spawn(move || {
        while let Ok(msg) = decode_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Follow(f)) => {
                    let _ = follow_tx.send(f);
                }
                Some(to_engine::Kind::CancelFollow(c)) => {
                    let _ = cancel_tx.send(c);
                }
                _ => {}
            }
        }
    });

    let p_hold = Arc::new(AdmissionGate::new());
    p_hold.set_target(GateTarget::Engine(Arc::clone(&prefill_client)));
    let d_hold = Arc::new(AdmissionGate::new());
    d_hold.set_target(GateTarget::Engine(Arc::clone(&decode_client)));

    let wal = Arc::new(Wal::new());
    let replay = Arc::new(ReplayBuffer::default());
    let migrator = Migrator::new(p_hold, 2, None).with_wal_and_replay(Arc::clone(&wal), replay, 0);

    // Submit onto replica 0 scheduler 3 with decode target replica 1 scheduler 2.
    let (events, accepted_scheduler) = migrator
        .submit(
            Request::Generation(Box::new(request(16))),
            Some(3),
            Some(Next {
                hold: d_hold,
                replica: 1,
                scheduler: 2,
            }),
        )
        .await
        .unwrap();
    assert_eq!(accepted_scheduler, Some(3));

    let follow = follow_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("decode replica 1 must receive Follow for scheduler 2");
    assert_eq!(follow.scheduler, Some(2));
    assert_eq!(follow.session, 11);
    assert_eq!(follow.owner, 42);

    // A TOCTOU program swap clears the single entry's decode target and must cancel the armed
    // streaming follow on replica 1 scheduler 2 immediately.
    let item = wal
        .clear_decode_and_snapshot_entry(events.wal_id)
        .expect("active WAL entry must be snapshotted");
    assert_eq!(item.placement.scheduler, Some(3));

    let cancel = cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("clear_decode_and_snapshot_entry must cancel active_follow");
    assert_eq!(cancel.scheduler, Some(2));
    assert_eq!(cancel.session, 11);
    assert_eq!(cancel.owner, 42);
    assert_eq!(cancel.endpoint.as_deref(), Some("10.0.0.10:9000"));

    drop(events);
    prefill_client.detach();
    decode_client.detach();
    let _ = prefill_thread.join();
    let _ = decode_thread.join();
}

/// Regression test: when `MigrationCause::Handoff` re-routes via `Router::route` and receives a
/// `(prefill, Some(decode))` split, it must land directly on the decode replica with
/// `transfer == false` (never re-arming a handoff chain), and repeated no-progress handoffs must
/// terminate against `max_migrations` instead of looping indefinitely.
#[tokio::test]
async fn handoff_rerouted_to_pd_split_lands_on_decode_without_rearming_transfer_or_looping() {
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let make_client = |engine_num: u64| {
        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let conn = Connection::new(engine_sock).unwrap();
        let client = Arc::new(
            crate::engine::client::EngineClient::new(
                Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
                Connection::new(daemon_sock).unwrap(),
                1,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: engine_num,
                    processes: crate::engine::ProcessSocket::new(
                        supervision.endpoint.clone(),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        (client, conn)
    };

    // Prefill replica (0): accepts initial submission, emits Migratable(Handoff), and answers
    // `Route` with a PD split `(prefill = 0, decode = Some(1))`!
    let prefill_submits = Arc::new(AtomicUsize::new(0));
    let prefill_submits_clone = Arc::clone(&prefill_submits);
    let (p_client, mut p_conn) = make_client(1);
    let p_thread = std::thread::spawn(move || {
        while let Ok(msg) = p_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(route)),
                })) => {
                    let p_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 0)
                        .expect("replica 0 slot present") as u32;
                    let d_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 1)
                        .expect("replica 1 slot present") as u32;
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(p_slot),
                                decode_slot: Some(d_slot),
                            })),
                        })),
                    });
                }
                Some(to_engine::Kind::Submit(sub)) => {
                    prefill_submits_clone.fetch_add(1, Ordering::SeqCst);
                    let req_id = sub.requests[0].id;
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 501,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let (ev, _) = Event::Migratable {
                        cause: MigrationCause::Handoff,
                        denoised_steps: 0,
                        stored_layout: Vec::new(),
                        lend: Some(proto::request::Lend {
                            endpoint: Some("10.0.0.1:7000".to_owned()),
                            session: 7,
                            owner: 501,
                            tokens: 4,
                            root: None,
                        }),
                    }
                    .to_wire(RequestId(req_id));
                    let _ = p_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events { events: vec![ev] })),
                    });
                }
                _ => {}
            }
        }
    });

    // Decode replica (1): records `transfer` on every incoming submission and deliberately keeps
    // emitting `Migratable(Handoff)` without generating any tokens to test the loop bound.
    let (transfer_tx, transfer_rx) = std::sync::mpsc::channel::<bool>();
    let decode_submits = Arc::new(AtomicUsize::new(0));
    let decode_submits_clone = Arc::clone(&decode_submits);
    let (d_client, mut d_conn) = make_client(2);
    let d_thread = std::thread::spawn(move || {
        while let Ok(msg) = d_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Route(route)),
                })) => {
                    let p_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 0)
                        .expect("replica 0 slot present") as u32;
                    let d_slot = route
                        .slots
                        .iter()
                        .position(|s| s.replica == 1)
                        .expect("replica 1 slot present") as u32;
                    let _ = d_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(p_slot),
                                decode_slot: Some(d_slot),
                            })),
                        })),
                    });
                }
                Some(to_engine::Kind::Submit(sub)) => {
                    decode_submits_clone.fetch_add(1, Ordering::SeqCst);
                    let req = &sub.requests[0];
                    let transfer = match req.kind.as_ref() {
                        Some(proto::request::wire::request::Kind::Generation(gen_req)) => {
                            gen_req.transfer
                        }
                        _ => true,
                    };
                    let _ = transfer_tx.send(transfer);
                    let _ = d_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req.id,
                            scheduler: 0,
                            engine_request: 601,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    // Emit another Handoff with zero generated tokens!
                    let (ev, _) =
                        migratable(MigrationCause::Handoff, 0, &[]).to_wire(RequestId(req.id));
                    let _ = d_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events { events: vec![ev] })),
                    });
                }
                _ => {}
            }
        }
    });

    let leader = crate::test_support::leader_over(
        "handoff-loop-guard".into(),
        vec![Arc::clone(&p_client), Arc::clone(&d_client)],
    );
    for replica in leader.replicas() {
        replica.set_max_migrations(1);
    }

    // Submit directly to replica 0 with no pre-planned decode so Handoff must invoke `Route`.
    let (mut events, _) = leader.replicas()[0]
        .submit(Request::Generation(Box::new(request(8))), Some(0), None)
        .await
        .unwrap();

    let terminal = tokio::time::timeout(Duration::from_secs(5), events.recv())
        .await
        .expect("repeated no-progress handoffs must terminate instead of looping forever");
    assert!(
        matches!(
            terminal,
            Some(Event::Error { ref message }) if message.contains("handed off")
        ),
        "expected handoff loop termination error, got {terminal:?}"
    );
    // Prefill replica received only the initial submit (never re-bounced onto prefill 0).
    assert_eq!(prefill_submits.load(Ordering::SeqCst), 1);
    // Decode replica received the first handoff + 1 counted repeated handoff (max_migrations = 1),
    // and NEVER received `transfer == true`.
    assert_eq!(decode_submits.load(Ordering::SeqCst), 2);
    assert!(!transfer_rx.recv().unwrap());
    assert!(!transfer_rx.recv().unwrap());

    p_client.detach();
    d_client.detach();
    let _ = p_thread.join();
    let _ = d_thread.join();
}

/// Regression test: when a multi-choice caller drives `poll_step()` -> `migrate_pending()` and
/// migration fails terminally while the source engine holds an unhanded `Lend`, `migrate_pending()`
/// must immediately cancel the source stream to release the lend BEFORE `RequestEvents` is dropped.
#[tokio::test]
async fn migrate_pending_error_immediately_abandons_unhanded_lend() {
    use std::os::unix::net::UnixStream;

    use proto::request::wire::{self, from_engine, to_engine};
    use service::Connection;

    let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
    let mut engine_conn = Connection::new(engine_sock).unwrap();
    let client = Arc::new(
        crate::engine::client::EngineClient::new(
            Connection::new(daemon_sock.try_clone().unwrap()).unwrap(),
            Connection::new(daemon_sock).unwrap(),
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::test_support::unsupervised(1),
        )
        .unwrap(),
    );

    let (cancel_tx, cancel_rx) = std::sync::mpsc::channel::<u64>();
    let engine_thread = std::thread::spawn(move || {
        while let Ok(msg) = engine_conn.recv_next::<wire::ToEngine>() {
            match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => {
                    let req_id = sub.requests[0].id;
                    let _ = engine_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                            request: req_id,
                            scheduler: 0,
                            engine_request: 701,
                            session: None,
                            owner: None,
                            endpoint: None,
                        })),
                    });
                    let (ev, _) = Event::Migratable {
                        cause: MigrationCause::Handoff,
                        denoised_steps: 0,
                        stored_layout: Vec::new(),
                        lend: Some(proto::request::Lend {
                            endpoint: Some("10.0.0.1:7000".to_owned()),
                            session: 11,
                            owner: 701,
                            tokens: 4,
                            root: None,
                        }),
                    }
                    .to_wire(RequestId(req_id));
                    let _ = engine_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Events(wire::Events { events: vec![ev] })),
                    });
                }
                Some(to_engine::Kind::Command(cmd)) => {
                    if matches!(cmd.kind, Some(wire::command::Kind::Cancel(_))) {
                        let _ = cancel_tx.send(cmd.request);
                        return;
                    }
                }
                _ => {}
            }
        }
    });

    let hold = Arc::new(AdmissionGate::new());
    hold.set_target(GateTarget::Engine(Arc::clone(&client)));
    // Standalone migrator with `routes = None`: Handoff migration fails terminally.
    let migrator = Migrator::new(Arc::clone(&hold), 2, None);
    let (mut events, _) = migrator
        .submit(Request::Generation(Box::new(request(8))), None, None)
        .await
        .unwrap();

    let step = std::future::poll_fn(|cx| events.poll_step(cx)).await;
    assert!(
        matches!(step, Step::Migrate),
        "expected Step::Migrate, got {step:?}"
    );

    let err = events
        .migrate_pending()
        .await
        .expect_err("handoff without routes must fail");
    assert!(matches!(err, Event::Error { .. }), "{err:?}");

    // CRITICAL: `events` is still alive (as in a multi-choice HTTP stream with sibling choices).
    // The lender engine MUST already have received `Cancel` to release its unhanded `Lend`.
    let cancelled_req = cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("migrate_pending error must immediately abandon unhanded lend before drop");
    assert!(cancelled_req > 0);

    drop(events);
    client.detach();
    let _ = engine_thread.join();
}
