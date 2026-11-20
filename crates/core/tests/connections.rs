//! Behavioral and safety property tests (C1–C3) for `uniserve_core::connections::Connections`,
//! aligned with `tools/verification/connections/model/Connections.tla` and `ConnectionsSafety.tla`.

use std::collections::{BTreeMap, BTreeSet};

use uniserve_core::connections::{ConnId, ConnState, ConnectionFault, Connections, Input, Output};
use uniserve_core::machine::{Machine as _, drain, replay};

#[test]
fn c1_inbound_bytes_delivered_in_order_once() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Accept {
        listener: 1,
        connection: 10,
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Accepted {
            listener: 1,
            connection: 10,
        }]
    );

    machine.take(Input::Read {
        connection: 10,
        bytes: b"GET /he".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 10,
        len: 7,
    });
    machine.take(Input::AcceptNeedMore {
        connection: 10,
        generation: 0,
    });
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.rx_off(10), 0);

    machine.take(Input::Read {
        connection: 10,
        bytes: b"alth HTTP/1.1\r\n\r\nGET /v1".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 10,
        len: 31,
    });
    machine.take(Input::AcceptCommit {
        connection: 10,
        generation: 0,
        consumed: 24,
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Delivered {
            connection: 10,
            offset: 0,
            bytes: b"GET /health HTTP/1.1\r\n\r\n".to_vec(),
        }]
    );
    assert_eq!(machine.delivered(10), b"GET /health HTTP/1.1\r\n\r\n");
    assert_eq!(machine.unread(10), b"GET /v1");
    assert!(machine.invariants_hold());
}

#[test]
fn c2_outbound_order_and_write_error_closes_connection() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Connect {
        connection: 7,
        address: "127.0.0.1:2379".to_owned(),
    });
    let _ = drain(&mut machine);

    machine.take(Input::Respond {
        connection: 7,
        generation: 0,
        bytes: b"HTTP/1.1 200 OK\r\n\r\nhello".to_vec(),
    });
    let _ = drain(&mut machine);

    machine.take(Input::Written {
        connection: 7,
        count: 19,
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Flushed {
            connection: 7,
            offset: 0,
            bytes: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
        }]
    );

    machine.take(Input::WriteError { connection: 7 });
    assert_eq!(drain(&mut machine), vec![Output::Close { connection: 7 }]);
    assert_eq!(machine.state(7), ConnState::Closed);
    assert_eq!(machine.written(7), b"HTTP/1.1 200 OK\r\n\r\n");
    assert_eq!(machine.pending_write(7), b"hello");
    assert!(machine.invariants_hold());
}

#[test]
fn c3_daemon_exec_and_engine_loss_preserve_state_and_reject_stale_generation() {
    let mut machine = Connections::new([1, 2]);
    machine.take(Input::Accept {
        listener: 1,
        connection: 9,
    });
    machine.take(Input::Read {
        connection: 9,
        bytes: b"abcdef".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    machine.take(Input::AcceptCommit {
        connection: 9,
        generation: 0,
        consumed: 3,
    });
    machine.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    let _ = drain(&mut machine);

    // Daemon exec preserves listeners, open connections, and rx/tx buffers.
    machine.take(Input::DaemonExecStart);
    assert_eq!(
        drain(&mut machine),
        vec![Output::ExecStarted { exec_count: 1 }]
    );
    let snapshot = machine.snapshot();
    let mut resumed = Connections::restore(snapshot);
    resumed.take(Input::DaemonExecFinish);
    assert_eq!(
        drain(&mut resumed),
        vec![Output::ExecFinished { exec_count: 1 }]
    );
    assert_eq!(resumed.listeners(), &BTreeSet::from([1, 2]));
    assert_eq!(resumed.unread(9), b"def");

    // Engine dies mid-flight; stale generation commits/responses are rejected.
    resumed.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    resumed.take(Input::LoseEngine);
    assert_eq!(
        drain(&mut resumed),
        vec![Output::EngineLost { loss_count: 1 }]
    );
    resumed.take(Input::RestartEngine);
    assert_eq!(
        drain(&mut resumed),
        vec![Output::EngineRestarted { generation: 1 }]
    );
    resumed.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    resumed.take(Input::AcceptCommit {
        connection: 9,
        generation: 0,
        consumed: 3,
    });
    resumed.take(Input::Respond {
        connection: 9,
        generation: 0,
        bytes: b"stale".to_vec(),
    });
    assert_eq!(
        drain(&mut resumed),
        vec![
            Output::Fault(ConnectionFault::StaleGeneration {
                connection: 9,
                expected: 1,
                found: 0,
            }),
            Output::Fault(ConnectionFault::StaleGeneration {
                connection: 9,
                expected: 1,
                found: 0,
            }),
        ]
    );
    resumed.take(Input::AcceptCommit {
        connection: 9,
        generation: 1,
        consumed: 3,
    });
    assert_eq!(
        drain(&mut resumed),
        vec![Output::Delivered {
            connection: 9,
            offset: 3,
            bytes: b"def".to_vec(),
        }]
    );
    assert_eq!(resumed.delivered(9), b"abcdef");
    assert!(resumed.invariants_hold());
}

#[test]
fn c1_c2_c3_replay_trace_holds_invariants_at_every_step() {
    let initial_listeners = BTreeSet::from([1, 2]);
    let mut machine = Connections::new(initial_listeners.iter().copied());
    let mut obs_delivered: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_written: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut trace = Vec::new();

    let inputs = vec![
        Input::Accept {
            listener: 1,
            connection: 1,
        },
        Input::Read {
            connection: 1,
            bytes: b"GET /health HTTP/1.1\r\n\r\n".to_vec(),
        },
        Input::AcceptStart {
            connection: 1,
            len: 24,
        },
        Input::LoseEngine,
        Input::RestartEngine,
        Input::AcceptStart {
            connection: 1,
            len: 24,
        },
        Input::AcceptCommit {
            connection: 1,
            generation: 1,
            consumed: 24,
        },
        Input::Respond {
            connection: 1,
            generation: 1,
            bytes: b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec(),
        },
        Input::DaemonExecStart,
        Input::DaemonExecFinish,
        Input::Written {
            connection: 1,
            count: 40,
        },
        Input::Close { connection: 1 },
    ];

    for input in inputs {
        machine.take(input.clone());
        let outputs = drain(&mut machine);
        for out in &outputs {
            match out {
                Output::Delivered {
                    connection, bytes, ..
                } => obs_delivered
                    .entry(*connection)
                    .or_default()
                    .extend_from_slice(bytes),
                Output::Flushed {
                    connection, bytes, ..
                } => obs_written
                    .entry(*connection)
                    .or_default()
                    .extend_from_slice(bytes),
                _ => {}
            }
        }
        assert!(machine.invariants_hold());
        assert_eq!(machine.listeners(), &initial_listeners);
        assert_eq!(
            obs_delivered.get(&1).map(Vec::as_slice).unwrap_or(&[]),
            machine.delivered(1)
        );
        assert_eq!(
            obs_written.get(&1).map(Vec::as_slice).unwrap_or(&[]),
            machine.written(1)
        );
        trace.push((input, outputs));
    }

    let mut replayed = Connections::new(initial_listeners);
    assert_eq!(replay(&mut replayed, trace), Ok(()));
}
