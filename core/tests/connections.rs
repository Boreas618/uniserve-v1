//! Behavioral and safety property tests (C1–C3) for `hlse_core::connections::Connections`,
//! aligned with `tools/verification/connections/model/Connections.tla` and `ConnectionsSafety.tla`.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::connections::{
    ConnId, ConnState, ConnectionError, Connections, Input, Output, recorded,
};
use hlse_core::machine::{Machine as _, drain, replay};

#[test]
fn c1_inbound_bytes_delivered_in_order_once() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Take { listener: 1 });
    machine.take(recorded::accept(1, 10));
    assert_eq!(
        drain(&mut machine),
        vec![recorded::grant(1), recorded::accepted(1, 10)]
    );

    machine.take(Input::Read {
        connection: 10,
        bytes: b"GET /he".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 10,
        len: 7,
    });
    machine.take(recorded::need_more(10, 0));
    assert_eq!(
        drain(&mut machine),
        vec![recorded::call(10, 0, 0, 0, b"GET /he".to_vec())]
    );
    assert_eq!(machine.rx_off(10), 0);

    machine.take(Input::Read {
        connection: 10,
        bytes: b"alth HTTP/1.1\r\n\r\nGET /v1".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 10,
        len: 31,
    });
    let _call = drain(&mut machine);
    machine.take(recorded::commit(10, 0, 24));
    assert_eq!(
        drain(&mut machine),
        vec![recorded::delivered(
            10,
            0,
            b"GET /health HTTP/1.1\r\n\r\n".to_vec()
        )]
    );
    assert_eq!(machine.rx_off(10), 24);
    assert_eq!(machine.unread(10), b"GET /v1");
    assert!(machine.invariants_hold());
}

#[test]
fn c2_outbound_order_and_write_error_closes_connection() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Connect {
        address: "127.0.0.1:2379".to_owned(),
    });
    let Some(Output::Connect(dial)) = machine.next() else {
        panic!("the machine asked for no dial");
    };
    machine.take(dial.established(7));
    let _ = drain(&mut machine);

    machine.take(Input::Respond {
        connection: 7,
        generation: 0,
        bytes: b"HTTP/1.1 200 OK\r\n\r\nhello".to_vec(),
    });
    let _ = drain(&mut machine);

    machine.take(recorded::written(7, 0, 19));
    assert_eq!(
        drain(&mut machine),
        vec![Output::Flushed {
            connection: 7,
            offset: 0,
            bytes: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
        }]
    );
    assert_eq!(machine.tx_off(7), 19);
    assert_eq!(machine.pending_write(7), b"hello");

    machine.take(recorded::write_error(7));
    assert_eq!(drain(&mut machine), vec![recorded::close(7)]);
    assert_eq!(machine.state(7), ConnState::Closed);
    assert_eq!(machine.live_count(), 0);
    assert!(machine.pending_write(7).is_empty());
    assert!(machine.invariants_hold());
}

#[test]
fn c3_daemon_exec_and_engine_loss_preserve_state_and_reject_stale_generation() {
    let mut machine = Connections::new([1, 2]);
    machine.take(Input::Take { listener: 1 });
    machine.take(recorded::accept(1, 9));
    machine.take(Input::Read {
        connection: 9,
        bytes: b"abcdef".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    machine.take(recorded::commit(9, 0, 3));
    machine.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    let _ = drain(&mut machine);

    // Daemon exec refuses while an accept call is in flight; once settled with NeedMore, it
    // preserves listeners, open connections, and unread/unwritten rx/tx buffers.
    machine.take(Input::StopIntake);
    machine.take(Input::DaemonExecStart);
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::AcceptAlreadyInFlight(9))]
    );
    machine.take(recorded::need_more(9, 0));
    assert!(drain(&mut machine).is_empty());

    machine.take(Input::DaemonExecStart);
    let mut started = drain(&mut machine);
    let Some(Output::Handover(handover)) = started.pop() else {
        panic!("an exec's start is answered with a handover");
    };
    assert!(started.is_empty());
    let snapshot = machine.snapshot(&handover).expect("active handover");
    assert_eq!(snapshot.connections[&9].rx_off, 3);
    assert_eq!(snapshot.connections[&9].rx_buf, b"def");
    let (mut resumed, adopted) = Connections::restore(snapshot).expect("valid snapshot");
    resumed.take(adopted.finished());
    assert_eq!(
        drain(&mut resumed),
        vec![Output::ExecFinished { exec_count: 1 }]
    );
    assert_eq!(resumed.listeners(), &BTreeSet::from([1, 2]));
    assert_eq!(resumed.rx_off(9), 3);
    assert_eq!(resumed.unread(9), b"def");

    // Engine dies mid-flight; stale generation commits/responses are rejected.
    resumed.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    resumed.take(Input::LoseEngine);
    assert_eq!(
        drain(&mut resumed),
        vec![
            recorded::call(9, 0, 3, 0, b"def".to_vec()),
            Output::EngineLost { loss_count: 1 },
        ]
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
    let _call = drain(&mut resumed);
    resumed.take(recorded::commit(9, 0, 3));
    resumed.take(Input::Respond {
        connection: 9,
        generation: 0,
        bytes: b"stale".to_vec(),
    });
    assert_eq!(
        drain(&mut resumed),
        vec![
            Output::Fault(ConnectionError::StaleGeneration {
                connection: 9,
                expected: 1,
                found: 0,
            }),
            Output::Fault(ConnectionError::StaleGeneration {
                connection: 9,
                expected: 1,
                found: 0,
            }),
        ]
    );
    resumed.take(recorded::commit(9, 1, 3));
    assert_eq!(
        drain(&mut resumed),
        vec![recorded::delivered(9, 3, b"def".to_vec())]
    );
    assert_eq!(resumed.rx_off(9), 6);
    assert!(resumed.unread(9).is_empty());
    assert!(resumed.invariants_hold());
}

#[test]
fn c1_c2_c3_replay_trace_holds_invariants_at_every_step() {
    let initial_listeners = BTreeSet::from([1, 2]);
    let mut machine = Connections::new(initial_listeners.iter().copied());
    let mut obs_read: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_delivered: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_responded: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_written: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut expected_outputs = Vec::new();

    let make_inputs = || {
        vec![
            Input::Take { listener: 1 },
            recorded::accept(1, 1),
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
            recorded::commit(1, 1, 24),
            Input::Respond {
                connection: 1,
                generation: 1,
                bytes: b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec(),
            },
            Input::StopIntake,
            Input::DaemonExecStart,
            recorded::exec_finish(1),
            recorded::written(1, 0, 40),
            Input::Close { connection: 1 },
        ]
    };

    for input in make_inputs() {
        let obs = match &input {
            Input::Read { connection, bytes } => Some((true, *connection, bytes.clone())),
            Input::Respond {
                connection, bytes, ..
            } => Some((false, *connection, bytes.clone())),
            _ => None,
        };
        machine.take(input);
        let outputs = drain(&mut machine);
        let refused = outputs.iter().any(|o| matches!(o, Output::Fault(_)));
        if !refused && let Some((is_read, connection, bytes)) = obs {
            if is_read {
                obs_read
                    .entry(connection)
                    .or_default()
                    .extend_from_slice(&bytes);
            } else {
                obs_responded
                    .entry(connection)
                    .or_default()
                    .extend_from_slice(&bytes);
            }
        }
        for out in &outputs {
            match out {
                Output::Delivered(delivered) => obs_delivered
                    .entry(delivered.connection())
                    .or_default()
                    .extend_from_slice(delivered.bytes()),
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
        if machine.state(1) == ConnState::Open {
            let del = obs_delivered.get(&1).map(Vec::as_slice).unwrap_or(&[]);
            assert_eq!(machine.rx_off(1), del.len());
            let mut rx_full = del.to_vec();
            rx_full.extend_from_slice(machine.unread(1));
            assert_eq!(rx_full, obs_read.get(&1).map(Vec::as_slice).unwrap_or(&[]));

            let wr = obs_written.get(&1).map(Vec::as_slice).unwrap_or(&[]);
            assert_eq!(machine.tx_off(1), wr.len());
            let mut tx_full = wr.to_vec();
            tx_full.extend_from_slice(machine.pending_write(1));
            assert_eq!(
                tx_full,
                obs_responded.get(&1).map(Vec::as_slice).unwrap_or(&[])
            );
        }
        expected_outputs.push(outputs);
    }

    assert_eq!(machine.live_count(), 0);
    assert_eq!(machine.state(1), ConnState::Closed);

    let mut replayed = Connections::new(initial_listeners);
    let trace: Vec<_> = make_inputs().into_iter().zip(expected_outputs).collect();
    assert_eq!(replay(&mut replayed, trace), Ok(()));
}

#[test]
fn opening_transferring_and_closing_1000_connections_stays_bounded() {
    let mut machine = Connections::new([1]);
    let in_chunk = vec![0x5a_u8; 2048];
    let out_chunk = vec![0xa5_u8; 2048];

    // Interleave 10 live connections with 1,000 short-lived connections closed in varied orders.
    for live_id in 1u64..=10 {
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, live_id));
        machine.take(Input::Read {
            connection: live_id,
            bytes: b"keepalive".to_vec(),
        });
        let _ = drain(&mut machine);
    }

    for cid in 11u64..=1010 {
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, cid));
        machine.take(Input::Read {
            connection: cid,
            bytes: in_chunk.clone(),
        });
        machine.take(Input::AcceptStart {
            connection: cid,
            len: in_chunk.len(),
        });
        machine.take(recorded::commit(cid, 0, in_chunk.len() - 12));
        // Unread buffer must hold only the unconsumed 12-byte tail.
        assert_eq!(machine.rx_buf(cid).len(), 12);
        assert_eq!(machine.unread(cid).len(), 12);

        machine.take(Input::Respond {
            connection: cid,
            generation: 0,
            bytes: out_chunk.clone(),
        });
        machine.take(recorded::written(
            cid,
            machine.tx_off(cid),
            out_chunk.len() - 7,
        ));
        // Pending write buffer must hold only the unwritten 7-byte tail.
        assert_eq!(machine.tx_buf(cid).len(), 7);
        assert_eq!(machine.pending_write(cid).len(), 7);

        machine.take(recorded::written(cid, machine.tx_off(cid), 7));
        assert!(machine.tx_buf(cid).is_empty());

        machine.take(Input::Close { connection: cid });
        let _ = drain(&mut machine);
    }

    // Only the 10 live connections remain in runtime memory and in `ConnectionsCheckpoint`.
    assert_eq!(machine.live_count(), 10);
    assert_eq!(machine.open_connections().len(), 10);
    machine.take(Input::StopIntake);
    machine.take(Input::DaemonExecStart);
    let Some(Output::Handover(handover)) = drain(&mut machine).pop() else {
        panic!("expected handover");
    };
    let snap = machine.snapshot(&handover).expect("active handover");
    assert_eq!(snap.connections.len(), 10);
    for live_id in 1u64..=10 {
        assert_eq!(snap.connections[&live_id].rx_buf, b"keepalive");
    }
    machine.take(handover.failed());
    machine.take(Input::ResumeIntake);
    let _ = drain(&mut machine);

    // Close the remaining 10 live connections; runtime table and snapshot become completely empty.
    for live_id in 1u64..=10 {
        machine.take(Input::Close {
            connection: live_id,
        });
        let _ = drain(&mut machine);
    }
    assert_eq!(machine.live_count(), 0);
    assert!(machine.open_connections().is_empty());
    machine.take(Input::StopIntake);
    machine.take(Input::DaemonExecStart);
    let Some(Output::Handover(handover)) = drain(&mut machine).pop() else {
        panic!("expected handover");
    };
    assert!(
        machine
            .snapshot(&handover)
            .expect("active handover")
            .connections
            .is_empty()
    );
    machine.take(handover.failed());
    machine.take(Input::ResumeIntake);
    let _ = drain(&mut machine);
    assert!(machine.invariants_hold());
}

/// C4: an exec starts only once the intake is stopped and every take it granted is settled, and
/// no take is granted while the intake is stopped; a take granted before the stop is settled by
/// its connection's `Accept`, which the handover then holds.
#[test]
fn an_exec_holds_every_connection_taken_before_its_intake_stopped() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Take { listener: 1 });
    assert_eq!(drain(&mut machine), vec![recorded::grant(1)]);
    machine.take(Input::StopIntake);
    assert!(!machine.intake_open());
    assert_eq!(machine.taking(), 1);

    // A take outstanding refuses the exec, and the stopped intake refuses a new take.
    machine.take(Input::DaemonExecStart);
    assert!(matches!(drain(&mut machine).as_slice(), [Output::Fault(_)]));
    machine.take(Input::Take { listener: 1 });
    assert!(matches!(drain(&mut machine).as_slice(), [Output::Fault(_)]));

    // The connection taken before the stop is accepted, and the exec then holds it.
    machine.take(recorded::accept(1, 7));
    let _ = drain(&mut machine);
    assert_eq!(machine.taking(), 0);
    machine.take(Input::DaemonExecStart);
    let mut started = drain(&mut machine);
    let Some(Output::Handover(handover)) = started.pop() else {
        panic!("an exec's start is answered with a handover");
    };
    assert!(started.is_empty());
    let snapshot = machine.snapshot(&handover).expect("active handover");
    assert!(snapshot.connections.contains_key(&7));

    // The image that goes on with the deployment opens the intake again.
    let (mut resumed, adopted) = Connections::restore(snapshot).expect("valid snapshot");
    resumed.take(adopted.finished());
    let _ = drain(&mut resumed);
    assert!(resumed.intake_open());
}
