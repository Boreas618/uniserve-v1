use std::collections::BTreeMap;

use super::*;
use crate::machine::{drain, replay};

/// The one output `machine` queued.
fn only(machine: &mut Connections) -> Output {
    let mut outputs = drain(machine);
    assert_eq!(outputs.len(), 1, "one output, got {outputs:?}");
    outputs.pop().unwrap()
}

/// Accepts `connection` from `listener`'s backlog through the take's grant.
fn open(machine: &mut Connections, listener: ListenerId, connection: ConnId) {
    machine.take(Input::Take { listener });
    let Output::Grant(grant) = only(machine) else {
        panic!("a take is answered with a grant");
    };
    machine.take(grant.accepted(connection));
    let _ = drain(machine);
}

/// The handover of an exec, held once the intake stopped.
fn hand_over(machine: &mut Connections) -> Checkpoint {
    machine.take(Input::StopIntake);
    machine.take(Input::DaemonExecStart);
    let Output::Handover(handover) = only(machine) else {
        panic!("an exec's start is answered with a handover");
    };
    handover
}

/// An exec whose handover began and did not replace the image gives the image its machine
/// back: every connection, offset and buffered byte as it was, the queued response bytes
/// handed to the writers again from the committed offset, reading and committing allowed
/// again, and the intake back once the exec's stop resumes it.
/// C4: a dial is settled by the connection it established or by its failure, which opens no
/// connection; once an exec stopped the intake no dial is asked, and the exec starts only
/// once every dial asked before it settled.
#[test]
fn a_dial_settles_by_its_connection_or_its_failure_before_an_exec() {
    let mut machine = Connections::new([0]);
    machine.take(Input::Connect {
        address: "127.0.0.1:4317".to_owned(),
    });
    machine.take(Input::Connect {
        address: "127.0.0.1:5557".to_owned(),
    });
    let mut dials = drain(&mut machine).into_iter().map(|output| match output {
        Output::Connect(dial) => dial,
        other => panic!("expected a dial, got {other:?}"),
    });
    let (otlp, events) = (dials.next().unwrap(), dials.next().unwrap());
    assert_eq!(machine.dialing(), 2);

    machine.take(Input::StopIntake);
    machine.take(Input::Connect {
        address: "127.0.0.1:9000".to_owned(),
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::IntakeStopped)]
    );
    machine.take(Input::DaemonExecStart);
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::IntakeOpen)]
    );

    machine.take(otlp.established(1));
    assert_eq!(drain(&mut machine), vec![recorded::established(1)]);
    assert_eq!(machine.state(1), ConnState::Open);

    machine.take(events.failed());
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.state(2), ConnState::Unused);
    assert_eq!(machine.dialing(), 0);

    machine.take(recorded::dial_failed("127.0.0.1:5557".to_owned()));
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::NoDial)]
    );

    machine.take(Input::DaemonExecStart);
    assert_eq!(drain(&mut machine), vec![recorded::handover(1)]);
    assert!(machine.invariants_hold());
}

#[test]
fn an_exec_that_does_not_happen_gives_the_machine_back() {
    let mut machine = Connections::new([1]);
    open(&mut machine, 1, 5);
    machine.take(Input::Read {
        connection: 5,
        bytes: b"GET / HTTP/1.1\r\n".to_vec(),
    });
    machine.take(Input::Respond {
        connection: 5,
        generation: 0,
        bytes: b"HTTP/1.1 200 OK\r\n\r\nbody".to_vec(),
    });
    let Output::Write(write) = only(&mut machine) else {
        panic!("a response is answered with a write");
    };
    // The socket wrote the response's head before the exec stopped its writer.
    let (written, rest) = write.wrote(19);
    machine.take(written);
    let _ = drain(&mut machine);
    assert!(rest.is_some());

    let handover = hand_over(&mut machine);
    // While the handover holds the machine nothing reads or writes: the next image would
    // resume from what the handover states.
    machine.take(Input::Read {
        connection: 5,
        bytes: b"host: x\r\n\r\n".to_vec(),
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::ExecInProgress)]
    );

    machine.take(handover.failed());
    assert_eq!(
        drain(&mut machine),
        vec![
            Output::ExecCancelled { exec_count: 1 },
            recorded::write(5, 19, b"body".to_vec()),
        ]
    );
    assert!(!machine.execing());
    assert_eq!(machine.unread(5), b"GET / HTTP/1.1\r\n");
    assert_eq!(machine.tx_off(5), 19);

    // Bytes that waited in the socket meanwhile are read now.
    machine.take(Input::Read {
        connection: 5,
        bytes: b"host: x\r\n\r\n".to_vec(),
    });
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.unread(5), b"GET / HTTP/1.1\r\nhost: x\r\n\r\n");

    // The intake stays stopped until the exec's stop gives the listeners back.
    machine.take(Input::Take { listener: 1 });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::IntakeStopped)]
    );
    machine.take(Input::ResumeIntake);
    machine.take(Input::Take { listener: 1 });
    assert_eq!(drain(&mut machine), vec![recorded::grant(1)]);

    // A cancellation of the handover already cancelled answers nothing.
    let refused = machine.refusals();
    machine.take(recorded::exec_cancel(1));
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::NotExecing)]
    );
    assert_eq!(machine.refusals(), refused + 1);
    assert!(machine.invariants_hold());
}

/// The next image's machine holds what the handover handed over: every listener, every live
/// connection with its offsets and buffered bytes, every closed identity (never reused), and
/// the counters.
#[test]
fn restore_reproduces_the_handed_over_machine() {
    let mut machine = Connections::new([1, 2]);
    for connection in 1..=4 {
        open(&mut machine, 1, connection);
    }
    machine.take(Input::Close { connection: 2 });
    machine.take(Input::Close { connection: 3 });
    machine.take(Input::Read {
        connection: 1,
        bytes: b"abcdef".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 1,
        len: 6,
    });
    let _ = drain(&mut machine);
    machine.take(recorded::commit(1, 0, 2));
    machine.take(Input::Respond {
        connection: 4,
        generation: 0,
        bytes: b"xyz".to_vec(),
    });
    machine.take(recorded::written(4, 0, 1));
    machine.take(Input::LoseEngine);
    machine.take(Input::RestartEngine);
    let _ = drain(&mut machine);

    let handover = hand_over(&mut machine);
    let (mut resumed, adopted) =
        Connections::restore(machine.snapshot(&handover).expect("active handover"))
            .expect("valid snapshot");
    assert_eq!(adopted.exec_count(), handover.exec_count());
    assert!(resumed.execing());
    assert_eq!(resumed.listeners(), machine.listeners());
    assert_eq!(resumed.open_connections(), machine.open_connections());
    for connection in 0..=5 {
        assert_eq!(resumed.state(connection), machine.state(connection));
        assert_eq!(resumed.rx_off(connection), machine.rx_off(connection));
        assert_eq!(resumed.unread(connection), machine.unread(connection));
        assert_eq!(resumed.tx_off(connection), machine.tx_off(connection));
        assert_eq!(
            resumed.pending_write(connection),
            machine.pending_write(connection)
        );
    }
    assert_eq!(resumed.exec_count(), machine.exec_count());
    assert_eq!(resumed.engine_alive(), machine.engine_alive());
    assert_eq!(resumed.engine_gen(), machine.engine_gen());
    assert_eq!(resumed.loss_count(), machine.loss_count());
    assert!(resumed.invariants_hold());

    resumed.take(adopted.finished());
    let _ = drain(&mut resumed);
    // A closed identity stays closed in the next image.
    resumed.take(Input::Take { listener: 1 });
    resumed.take(recorded::accept(1, 3));
    assert_eq!(
        drain(&mut resumed),
        vec![
            recorded::grant(1),
            Output::Fault(ConnectionError::ConnectionAlreadyUsed(3)),
        ]
    );
}

/// A response that answers nothing the machine asked for (a write report replayed, one at an
/// offset it never handed, a commit with no call outstanding) is refused, counted, and
/// changes nothing.
#[test]
fn a_response_the_machine_did_not_ask_for_changes_nothing() {
    let mut machine = Connections::new([1]);
    open(&mut machine, 1, 1);
    machine.take(Input::Respond {
        connection: 1,
        generation: 0,
        bytes: b"0123456789".to_vec(),
    });
    let Output::Write(write) = only(&mut machine) else {
        panic!("a response is answered with a write");
    };
    let (written, _rest) = write.wrote(4);
    machine.take(written);
    let _ = drain(&mut machine);
    assert_eq!(machine.tx_off(1), 4);

    // The same report again, a report at an offset never handed, and a commit no call asked
    // for.
    for response in [
        recorded::written(1, 0, 4),
        recorded::written(1, 7, 1),
        recorded::commit(1, 0, 1),
    ] {
        machine.take(response);
    }
    let refused = drain(&mut machine);
    assert_eq!(refused.len(), 3);
    assert!(
        refused
            .iter()
            .all(|output| matches!(output, Output::Fault(_)))
    );
    assert_eq!(machine.refusals(), 3);
    assert_eq!(machine.tx_off(1), 4);
    assert_eq!(machine.pending_write(1), b"456789");
    assert!(machine.invariants_hold());
}

/// C1: inbound bytes are delivered to `Handler::accept` in order, exactly once, even when
/// partial reads trigger `AcceptNeedMore` before a full request completes.
#[test]
fn c1_inbound_bytes_delivered_in_order_once() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Take { listener: 1 });
    let Output::Grant(grant) = only(&mut machine) else {
        panic!("a take is answered with a grant");
    };
    machine.take(grant.accepted(10));
    assert_eq!(drain(&mut machine), vec![recorded::accepted(1, 10)]);

    // Partial HTTP request arrives.
    machine.take(Input::Read {
        connection: 10,
        bytes: b"GET /he".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 10,
        len: 7,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("an accept start is answered with a call");
    };
    assert_eq!(call.bytes(), b"GET /he");
    machine.take(call.need_more());
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.rx_off(10), 0);
    assert_eq!(machine.unread(10), b"GET /he");

    // Remainder of first request plus start of second pipelined request arrives.
    machine.take(Input::Read {
        connection: 10,
        bytes: b"alth HTTP/1.1\r\n\r\nGET /v1".to_vec(),
    });
    assert_eq!(machine.unread(10).len(), 31);
    machine.take(Input::AcceptStart {
        connection: 10,
        len: 31,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("an accept start is answered with a call");
    };
    // C5: the handler peeked the first 7 bytes; the call hands only what follows them.
    assert_eq!(call.offset(), 0);
    assert_eq!(call.peek_off(), 7);
    assert_eq!(call.bytes(), b"alth HTTP/1.1\r\n\r\nGET /v1");
    machine.take(call.commit(24));
    assert_eq!(
        drain(&mut machine),
        vec![recorded::delivered(
            10,
            0,
            b"GET /health HTTP/1.1\r\n\r\n".to_vec()
        )]
    );
    assert_eq!(machine.rx_off(10), 24);
    assert_eq!(machine.rx_buf(10), b"GET /v1");
    assert_eq!(machine.unread(10), b"GET /v1");
    // The commit ended the peek: the pipelined request's frame starts afresh.
    assert_eq!(machine.peek_off(10), 0);
    assert!(machine.invariants_hold());
}

/// C5: a request whose bytes arrive one small read at a time is handed to the handler one
/// new segment per call, each call holding at least one byte the handler has not peeked; a
/// call over bytes it already peeked is refused, and the engine's loss and a daemon image's
/// restore start the frame afresh.
#[test]
fn c5_small_reads_hand_each_byte_once() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Take { listener: 1 });
    machine.take(recorded::accept(1, 4));
    let _ = drain(&mut machine);

    let request = b"POST /v1 HTTP/1.1\r\n";
    let mut frame = Vec::new();
    for (at, byte) in request.iter().enumerate() {
        machine.take(Input::Read {
            connection: 4,
            bytes: vec![*byte],
        });
        machine.take(Input::AcceptStart {
            connection: 4,
            len: at + 1,
        });
        let Output::Call(call) = only(&mut machine) else {
            panic!("an accept start is answered with a call");
        };
        assert_eq!((call.offset(), call.peek_off()), (0, at));
        assert_eq!(call.bytes(), &[*byte]);
        frame.truncate(call.peek_off());
        frame.extend_from_slice(call.bytes());
        assert_eq!(frame.as_slice(), machine.unread(4));
        machine.take(call.need_more());
        assert!(drain(&mut machine).is_empty());
        assert_eq!(machine.peek_off(4), at + 1);

        // A second call over the bytes the handler peeked hands it nothing new.
        machine.take(Input::AcceptStart {
            connection: 4,
            len: at + 1,
        });
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionError::EmptyAccept(4))]
        );
    }

    // Coalesced reads while the handler peeks: one call hands every byte that arrived since.
    machine.take(Input::Read {
        connection: 4,
        bytes: b"Hos".to_vec(),
    });
    machine.take(Input::Read {
        connection: 4,
        bytes: b"t:".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 4,
        len: request.len() + 5,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("an accept start is answered with a call");
    };
    assert_eq!(call.peek_off(), request.len());
    assert_eq!(call.bytes(), b"Host:");
    machine.take(call.need_more());

    // A lost engine's handler held the frame: the next generation's first call hands it whole.
    machine.take(Input::LoseEngine);
    machine.take(Input::RestartEngine);
    let _ = drain(&mut machine);
    assert_eq!(machine.peek_off(4), 0);
    machine.take(Input::AcceptStart {
        connection: 4,
        len: request.len() + 5,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("an accept start is answered with a call");
    };
    assert_eq!((call.generation(), call.peek_off()), (1, 0));
    assert_eq!(call.bytes(), machine.unread(4));
    machine.take(call.need_more());
    assert_eq!(machine.peek_off(4), request.len() + 5);

    // The next daemon image starts the frame afresh too: its handler is told to drop it.
    machine.take(Input::StopIntake);
    machine.take(Input::DaemonExecStart);
    let Some(Output::Handover(handover)) = drain(&mut machine).pop() else {
        panic!("an exec's start is answered with a handover");
    };
    let (mut next, adopted) =
        Connections::restore(machine.snapshot(&handover).expect("active handover"))
            .expect("valid snapshot");
    next.take(adopted.finished());
    let _ = drain(&mut next);
    assert_eq!(next.peek_off(4), 0);
    next.take(Input::AcceptStart {
        connection: 4,
        len: request.len() + 5,
    });
    let Output::Call(call) = only(&mut next) else {
        panic!("an accept start is answered with a call");
    };
    assert_eq!(call.peek_off(), 0);
    assert_eq!(call.bytes(), next.unread(4));
    assert!(next.invariants_hold());
}

/// C2: outbound bytes are written in order, and a write error closes the connection rather
/// than silently advancing `tx_off`.
#[test]
fn c2_outbound_order_and_write_error_closes_connection() {
    let mut machine = Connections::new([1]);
    machine.take(Input::Connect {
        address: "127.0.0.1:2379".to_owned(),
    });
    let Some(Output::Connect(dial)) = machine.next() else {
        panic!("the machine asked for no dial");
    };
    assert_eq!(dial.address(), "127.0.0.1:2379");
    machine.take(dial.established(7));
    assert_eq!(drain(&mut machine), vec![recorded::established(7)]);

    machine.take(Input::Respond {
        connection: 7,
        generation: 0,
        bytes: b"HTTP/1.1 200 OK\r\n\r\nhello".to_vec(),
    });
    assert_eq!(
        drain(&mut machine),
        vec![recorded::write(
            7,
            0,
            b"HTTP/1.1 200 OK\r\n\r\nhello".to_vec()
        )]
    );

    // Partial OS socket write flushes only the prefix and drains it from runtime `tx_buf`.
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
    assert_eq!(machine.tx_buf(7), b"hello");
    assert_eq!(machine.pending_write(7), b"hello");

    // SocketWrite error on the remaining 5 bytes must close and evict the connection.
    machine.take(recorded::write_error(7));
    assert_eq!(drain(&mut machine), vec![recorded::close(7)]);
    assert_eq!(machine.state(7), ConnState::Closed);
    assert_eq!(machine.live_count(), 0);
    assert!(machine.pending_write(7).is_empty());
    assert!(machine.invariants_hold());
}

/// C3: daemon `exec` preserves listeners, open connections, received bytes, and queued
/// outbound bytes, and refuses mutating operations mid-exec.
#[test]
fn c3_daemon_exec_preserves_listeners_connections_and_buffers() {
    let mut machine = Connections::new([1, 2]);
    machine.take(Input::Take { listener: 1 });
    machine.take(recorded::accept(1, 42));
    machine.take(Input::Read {
        connection: 42,
        bytes: b"POST /v1/chat/completions".to_vec(),
    });
    machine.take(Input::Respond {
        connection: 42,
        generation: 0,
        bytes: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
    });
    let _ = drain(&mut machine);

    machine.take(Input::StopIntake);

    machine.take(Input::DaemonExecStart);
    let mut started = drain(&mut machine);
    let Some(Output::Handover(handover)) = started.pop() else {
        panic!("an exec's start is answered with a handover");
    };
    assert!(started.is_empty());
    assert_eq!(handover.exec_count(), 1);

    // Operations while execing are refused without mutating state.
    machine.take(Input::Read {
        connection: 42,
        bytes: b"extra".to_vec(),
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::ExecInProgress)]
    );
    assert_eq!(machine.rx_buf(42), b"POST /v1/chat/completions");

    // Snapshot and restore in the new daemon image.
    let snapshot = machine.snapshot(&handover).expect("active handover");
    let (mut resumed, adopted) = Connections::restore(snapshot).expect("valid snapshot");
    assert!(resumed.execing());
    resumed.take(adopted.finished());
    assert_eq!(
        drain(&mut resumed),
        vec![
            Output::ExecFinished { exec_count: 1 },
            recorded::write(42, 0, b"HTTP/1.1 200 OK\r\n\r\n".to_vec()),
        ]
    );
    assert_eq!(resumed.listeners(), &BTreeSet::from([1, 2]));
    assert_eq!(resumed.state(42), ConnState::Open);
    assert_eq!(resumed.unread(42), b"POST /v1/chat/completions");
    assert_eq!(resumed.pending_write(42), b"HTTP/1.1 200 OK\r\n\r\n");
    assert!(resumed.invariants_hold());
}

/// C3 + stale commit rejection: losing the engine clears in-flight accepts, preserves all
/// daemon buffers and offsets, refuses stale commits/responses from the dead generation, and
/// allows the restarted engine generation to consume the remaining bytes exactly once.
#[test]
fn c3_engine_loss_preserves_bytes_and_rejects_stale_generation() {
    let mut machine = Connections::new([1]);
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
    // Start a second accept that is in flight when the engine dies.
    machine.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    let _ = drain(&mut machine);
    assert!(machine.accept_flight(9).is_some());

    // Engine dies mid-accept.
    machine.take(Input::LoseEngine);
    assert_eq!(
        drain(&mut machine),
        vec![Output::EngineLost { loss_count: 1 }]
    );
    assert!(machine.accept_flight(9).is_none());
    assert_eq!(machine.state(9), ConnState::Open);
    assert_eq!(machine.rx_off(9), 3);
    assert_eq!(machine.unread(9), b"def");

    // Stale commit while dead is rejected.
    machine.take(recorded::commit(9, 0, 3));
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::EngineNotAlive)]
    );

    // Engine restarts at generation 1.
    machine.take(Input::RestartEngine);
    assert_eq!(
        drain(&mut machine),
        vec![Output::EngineRestarted { generation: 1 }]
    );

    // New engine starts accept on unread "def".
    machine.take(Input::AcceptStart {
        connection: 9,
        len: 3,
    });
    assert_eq!(
        drain(&mut machine),
        vec![recorded::call(9, 1, 3, 0, b"def".to_vec())]
    );

    // Stale commit and stale respond from generation 0 are refused; state is untouched.
    machine.take(recorded::commit(9, 0, 3));
    machine.take(Input::Respond {
        connection: 9,
        generation: 0,
        bytes: b"stale".to_vec(),
    });
    assert_eq!(
        drain(&mut machine),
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
    assert_eq!(machine.rx_off(9), 3);
    assert!(machine.tx_buf(9).is_empty());

    // Generation 1 commits cleanly.
    machine.take(recorded::commit(9, 1, 3));
    assert_eq!(
        drain(&mut machine),
        vec![recorded::delivered(9, 3, b"def".to_vec())]
    );
    assert_eq!(machine.rx_off(9), 6);
    assert!(machine.unread(9).is_empty());
    assert!(machine.invariants_hold());
}

/// Property test across interleaved lifecycle, exec, and multi-loss transitions verifying
/// C1 (`obs_delivered + unread == obs_read` and `rx_off == obs_delivered.len()`),
/// C2 (`obs_written + pending_write == obs_responded` and `tx_off == obs_written.len()`),
/// C3 (`SurvivalAction` listener/live-connection/buffer preservation), and deterministic
/// `machine::replay`.
#[test]
fn c1_c2_c3_properties_and_deterministic_replay() {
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
            Input::Take { listener: 2 },
            recorded::accept(2, 2),
            Input::Read {
                connection: 1,
                bytes: b"part1-".to_vec(),
            },
            Input::AcceptStart {
                connection: 1,
                len: 6,
            },
            recorded::need_more(1, 0),
            Input::StopIntake,
            Input::DaemonExecStart,
            recorded::exec_finish(1),
            Input::AcceptStart {
                connection: 1,
                len: 6,
            },
            recorded::commit(1, 0, 4),
            Input::Read {
                connection: 1,
                bytes: b"part2".to_vec(),
            },
            Input::Respond {
                connection: 1,
                generation: 0,
                bytes: b"resp1".to_vec(),
            },
            recorded::written(1, 0, 2),
            Input::AcceptStart {
                connection: 1,
                len: 7,
            },
            Input::LoseEngine,
            recorded::commit(1, 0, 7),
            Input::RestartEngine,
            Input::AcceptStart {
                connection: 1,
                len: 7,
            },
            recorded::commit(1, 0, 7),
            recorded::commit(1, 1, 7),
            Input::Respond {
                connection: 1,
                generation: 1,
                bytes: b"-resp2".to_vec(),
            },
            Input::StopIntake,
            Input::DaemonExecStart,
            recorded::exec_finish(2),
            recorded::written(1, 2, 9),
            Input::Respond {
                connection: 2,
                generation: 1,
                bytes: b"boom".to_vec(),
            },
            recorded::write_error(2),
            Input::Close { connection: 1 },
        ]
    };

    for input in make_inputs() {
        let pre_execing = machine.execing();
        let pre_alive = machine.engine_alive();
        let pre_listeners = machine.listeners().clone();
        let pre_c1 = (
            machine.state(1),
            machine.rx_buf(1).to_vec(),
            machine.rx_off(1),
            machine.tx_buf(1).to_vec(),
            machine.tx_off(1),
        );
        let pre_c2 = (
            machine.state(2),
            machine.rx_buf(2).to_vec(),
            machine.rx_off(2),
            machine.tx_buf(2).to_vec(),
            machine.tx_off(2),
        );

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
                Output::Delivered(delivered) => {
                    obs_delivered
                        .entry(delivered.connection())
                        .or_default()
                        .extend_from_slice(delivered.bytes());
                }
                Output::Flushed {
                    connection, bytes, ..
                } => {
                    obs_written
                        .entry(*connection)
                        .or_default()
                        .extend_from_slice(bytes);
                }
                _ => {}
            }
        }

        // C1 & C2 invariants hold after every single step.
        assert!(machine.invariants_hold());
        for c in [1, 2] {
            if machine.state(c) == ConnState::Open {
                let del = obs_delivered.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                let read = obs_read.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                assert_eq!(machine.rx_off(c), del.len(), "C1 rx_off on conn {c}");
                let mut rx_rebuilt = del.to_vec();
                rx_rebuilt.extend_from_slice(machine.unread(c));
                assert_eq!(rx_rebuilt, read, "C1 stream on conn {c}");

                let wr = obs_written.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                let resp = obs_responded.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                assert_eq!(machine.tx_off(c), wr.len(), "C2 tx_off on conn {c}");
                let mut tx_rebuilt = wr.to_vec();
                tx_rebuilt.extend_from_slice(machine.pending_write(c));
                assert_eq!(tx_rebuilt, resp, "C2 stream on conn {c}");
            }
        }

        // C3_ListenersKept & C3_Survival hold across every transition.
        assert_eq!(machine.listeners(), &initial_listeners);
        if machine.execing() != pre_execing || machine.engine_alive() != pre_alive {
            assert_eq!(machine.listeners(), &pre_listeners);
            assert_eq!(
                (
                    machine.state(1),
                    machine.rx_buf(1).to_vec(),
                    machine.rx_off(1),
                    machine.tx_buf(1).to_vec(),
                    machine.tx_off(1),
                ),
                pre_c1
            );
            assert_eq!(
                (
                    machine.state(2),
                    machine.rx_buf(2).to_vec(),
                    machine.rx_off(2),
                    machine.tx_buf(2).to_vec(),
                    machine.tx_off(2),
                ),
                pre_c2
            );
        }

        expected_outputs.push(outputs);
    }

    assert_eq!(obs_delivered[&1], b"part1-part2");
    assert_eq!(obs_written[&1], b"resp1-resp2");
    assert_eq!(machine.state(2), ConnState::Closed);
    assert_eq!(machine.state(1), ConnState::Closed);
    assert_eq!(machine.live_count(), 0);
    assert!(machine.open_connections().is_empty());

    // Deterministic replay produces identical outputs at every step.
    let mut replayed = Connections::new(initial_listeners);
    let trace: Vec<_> = make_inputs().into_iter().zip(expected_outputs).collect();
    assert_eq!(replay(&mut replayed, trace), Ok(()));
}

/// Opening, transferring data, and closing many connections drains runtime `rx_buf`/`tx_buf` on
/// commit/write, evicts closed connections so live state stays O(live connections), coalesces
/// closed IDs into bounded ranges, rejects reuse of closed IDs, and keeps `ConnectionsCheckpoint`
/// bounded to live state.
#[test]
fn bounded_memory_drains_buffers_and_evicts_closed_connections() {
    let mut machine = Connections::new([1]);
    let req_payload = vec![b'A'; 4096];
    let resp_payload = vec![b'B'; 4096];

    // 1. Keep one long-lived connection open across many pipelined commits/writes.
    machine.take(Input::Take { listener: 1 });
    machine.take(recorded::accept(1, 1));
    let _ = drain(&mut machine);

    for round in 0..64usize {
        let tail_marker = [b'T'; 16];
        let mut inbound = req_payload.clone();
        inbound.extend_from_slice(&tail_marker);
        machine.take(Input::Read {
            connection: 1,
            bytes: inbound,
        });
        let unread_len = machine.unread(1).len();
        machine.take(Input::AcceptStart {
            connection: 1,
            len: unread_len,
        });
        // Commit everything except the trailing 16-byte pipelined marker.
        let to_commit = unread_len - tail_marker.len();
        machine.take(recorded::commit(1, 0, to_commit));
        let _ = drain(&mut machine);
        assert_eq!(machine.rx_buf(1).len(), tail_marker.len());
        assert_eq!(machine.unread(1), &tail_marker);

        // Respond and flush all but 8 bytes on round 0, then flush remainder next round.
        machine.take(Input::Respond {
            connection: 1,
            generation: 0,
            bytes: resp_payload.clone(),
        });
        let pending = machine.pending_write(1).len();
        let to_flush = if round == 0 { pending - 8 } else { pending };
        machine.take(recorded::written(1, machine.tx_off(1), to_flush));
        let _ = drain(&mut machine);
        let expected_pending = if round == 0 { 8 } else { 0 };
        assert_eq!(machine.tx_buf(1).len(), expected_pending);
        assert_eq!(machine.pending_write(1).len(), expected_pending);
    }

    // Snapshot during live traffic holds only connection 1 and its 16-byte unread tail.
    let handover = hand_over(&mut machine);
    let snap_live = machine.snapshot(&handover).expect("active handover");
    assert_eq!(snap_live.connections.len(), 1);
    assert_eq!(snap_live.connections[&1].rx_buf.len(), 16);
    assert_eq!(snap_live.connections[&1].tx_buf.len(), 0);
    assert!(snap_live.connections[&1].rx_off > 64 * 4096);
    assert_eq!(snap_live.connections[&1].tx_off, 64 * 4096);
    machine.take(handover.failed());
    machine.take(Input::ResumeIntake);
    let _ = drain(&mut machine);

    // Close connection 1.
    machine.take(Input::Close { connection: 1 });
    let _ = drain(&mut machine);
    assert_eq!(machine.live_count(), 0);

    // 2. Open, transfer 4 KiB each direction, and close 1,000 more connections (IDs 2..=1001).
    for cid in 2u64..=1001 {
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, cid));
        machine.take(Input::Read {
            connection: cid,
            bytes: req_payload.clone(),
        });
        machine.take(Input::AcceptStart {
            connection: cid,
            len: req_payload.len(),
        });
        machine.take(recorded::commit(cid, 0, req_payload.len()));
        assert!(machine.rx_buf(cid).is_empty());

        machine.take(Input::Respond {
            connection: cid,
            generation: 0,
            bytes: resp_payload.clone(),
        });
        machine.take(recorded::written(
            cid,
            machine.tx_off(cid),
            resp_payload.len(),
        ));
        assert!(machine.tx_buf(cid).is_empty());

        machine.take(Input::Close { connection: cid });
        let _ = drain(&mut machine);
    }

    // Runtime connection table is completely empty, closed IDs coalesced to 1 range in snapshot.
    assert_eq!(machine.live_count(), 0);
    assert!(machine.open_connections().is_empty());
    let handover = hand_over(&mut machine);
    let snap_after = machine.snapshot(&handover).expect("active handover");
    assert!(snap_after.connections.is_empty());
    assert_eq!(snap_after.closed, vec![(1, 1001)]);
    machine.take(handover.failed());
    machine.take(Input::ResumeIntake);
    let _ = drain(&mut machine);
    assert!(machine.invariants_hold());

    // Closed IDs still report `Closed` and refuse reuse (`ConnectionAlreadyUsed`).
    for cid in [1u64, 500, 1001] {
        assert_eq!(machine.state(cid), ConnState::Closed);
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, cid));
        assert_eq!(
            drain(&mut machine),
            vec![
                recorded::grant(1),
                Output::Fault(ConnectionError::ConnectionAlreadyUsed(cid)),
            ]
        );
    }
    assert_eq!(machine.state(1002), ConnState::Unused);
}

/// `PartialEq` and `Debug` on `Connections` observe C4 intake/take/dial state.
#[test]
fn partial_eq_and_debug_observe_intake_take_and_dial_state() {
    let base = Connections::new([1]);

    let mut stopped = Connections::new([1]);
    stopped.take(Input::StopIntake);
    assert_ne!(base, stopped);
    assert!(format!("{stopped:?}").contains("intake_open: false"));

    let mut taking = Connections::new([1]);
    taking.take(Input::Take { listener: 1 });
    let _ = drain(&mut taking);
    assert_ne!(base, taking);
    assert!(format!("{taking:?}").contains("taking: 1"));

    let mut dialing = Connections::new([1]);
    dialing.take(Input::Connect {
        address: "peer:80".to_owned(),
    });
    let _ = drain(&mut dialing);
    assert_ne!(base, dialing);
    assert!(format!("{dialing:?}").contains("dialing: 1"));
}

/// `SocketWrite::wrote` advances its internal cursor across partial writes in O(1) while preserving
/// logical equality and failing closed on out-of-range write counts.
#[test]
fn write_cursor_advances_across_partial_writes() {
    let mut machine = Connections::new([1]);
    open(&mut machine, 1, 7);
    machine.take(Input::Respond {
        connection: 7,
        generation: 0,
        bytes: b"abcdef".to_vec(),
    });
    let Output::Write(w0) = only(&mut machine) else {
        panic!("expected write");
    };
    assert_eq!((w0.offset(), w0.bytes()), (0, b"abcdef".as_slice()));

    let (in1, rest1) = w0.wrote(2);
    let w1 = rest1.expect("4 bytes remain");
    assert_eq!((w1.offset(), w1.bytes()), (2, b"cdef".as_slice()));
    assert_eq!(Output::Write(w1), recorded::write(7, 2, b"cdef".to_vec()));
    machine.take(in1);

    let Output::Write(w1_fresh) = recorded::write(7, 2, b"cdef".to_vec()) else {
        panic!("expected write");
    };
    let (in2, rest2) = w1_fresh.wrote(4);
    assert!(rest2.is_none());
    machine.take(in2);
    assert_eq!(machine.tx_off(7), 6);
    assert!(machine.pending_write(7).is_empty());
    assert!(machine.invariants_hold());
}

#[test]
#[should_panic(expected = "remaining")]
fn write_wrote_panics_when_count_exceeds_remaining() {
    let Output::Write(w) = recorded::write(1, 0, b"abc".to_vec()) else {
        panic!("expected write");
    };
    let _ = w.wrote(4);
}

#[test]
fn restore_rejects_malformed_closed_ranges_fail_closed() {
    let snap = ConnectionsCheckpoint {
        listeners: vec![1],
        connections: BTreeMap::new(),
        closed: vec![(5, 3)],
        exec_count: 1,
        engine_alive: true,
        engine_gen: 0,
        loss_count: 0,
    };
    assert!(matches!(
        Connections::restore(snap),
        Err(ConnectionError::CorruptSnapshot(_))
    ));
}

#[test]
fn restore_rejects_live_connection_overlapping_closed_range() {
    let snap = ConnectionsCheckpoint {
        listeners: vec![1],
        connections: BTreeMap::from([(
            3,
            ConnectionRecord {
                state: ConnState::Open,
                rx_buf: Vec::new(),
                rx_off: 0,
                tx_buf: Vec::new(),
                tx_off: 0,
            },
        )]),
        closed: vec![(1, 5)],
        exec_count: 1,
        engine_alive: true,
        engine_gen: 0,
        loss_count: 0,
    };
    assert!(matches!(
        Connections::restore(snap),
        Err(ConnectionError::CorruptSnapshot(_))
    ));
}

#[test]
fn restore_rejects_non_open_record_and_offset_overflow() {
    let non_open = ConnectionsCheckpoint {
        listeners: vec![1],
        connections: BTreeMap::from([(
            1,
            ConnectionRecord {
                state: ConnState::Closed,
                rx_buf: Vec::new(),
                rx_off: 0,
                tx_buf: Vec::new(),
                tx_off: 0,
            },
        )]),
        closed: Vec::new(),
        exec_count: 1,
        engine_alive: true,
        engine_gen: 0,
        loss_count: 0,
    };
    assert!(matches!(
        Connections::restore(non_open),
        Err(ConnectionError::CorruptSnapshot(_))
    ));

    let overflow = ConnectionsCheckpoint {
        listeners: vec![1],
        connections: BTreeMap::from([(
            1,
            ConnectionRecord {
                state: ConnState::Open,
                rx_buf: vec![1, 2],
                rx_off: usize::MAX,
                tx_buf: Vec::new(),
                tx_off: 0,
            },
        )]),
        closed: Vec::new(),
        exec_count: 1,
        engine_alive: true,
        engine_gen: 0,
        loss_count: 0,
    };
    assert!(matches!(
        Connections::restore(overflow),
        Err(ConnectionError::CorruptSnapshot(_))
    ));
}

#[test]
fn snapshot_fails_closed_when_not_execing_or_mismatched_exec_count() {
    let mut machine = Connections::new([1]);
    // Not execing even at exec_count == 0 must fail closed.
    assert_eq!(
        machine.snapshot(&recorded::handover_permit(0)),
        Err(ConnectionError::NotExecing)
    );

    let handover = hand_over(&mut machine);
    // Mismatched exec_count while execing must fail closed.
    assert_eq!(
        machine.snapshot(&recorded::handover_permit(99)),
        Err(ConnectionError::NotExecing)
    );
    assert!(machine.snapshot(&handover).is_ok());

    machine.take(handover.failed());
    let _ = drain(&mut machine);
    // Stale permit after cancel must fail closed.
    assert_eq!(
        machine.snapshot(&recorded::handover_permit(1)),
        Err(ConnectionError::NotExecing)
    );
}

#[test]
fn daemon_exec_rejects_in_flight_accept_and_blocks_accept_while_execing() {
    let mut machine = Connections::new([1]);
    open(&mut machine, 1, 7);
    machine.take(Input::Read {
        connection: 7,
        bytes: b"hello".to_vec(),
    });
    machine.take(Input::AcceptStart {
        connection: 7,
        len: 3,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("expected Call");
    };

    machine.take(Input::StopIntake);
    machine.take(Input::DaemonExecStart);
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::AcceptAlreadyInFlight(7))]
    );
    assert!(!machine.execing());

    // Settling the accept with NeedMore lets DaemonExecStart proceed and clears peek_off.
    machine.take(call.need_more());
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.peek_off(7), 3);

    machine.take(Input::DaemonExecStart);
    let Output::Handover(handover) = only(&mut machine) else {
        panic!("expected Checkpoint");
    };
    assert!(machine.execing());
    assert_eq!(machine.peek_off(7), 0);
    assert!(machine.accept_flight(7).is_none());

    // While execing, AcceptStart and AcceptNeedMore are both refused.
    machine.take(Input::AcceptStart {
        connection: 7,
        len: 3,
    });
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::ExecInProgress)]
    );
    machine.take(recorded::need_more(7, 0));
    assert_eq!(
        drain(&mut machine),
        vec![Output::Fault(ConnectionError::ExecInProgress)]
    );

    // Snapshot -> restore reproduces the exact post-DaemonExecStart state.
    let snap = machine.snapshot(&handover).expect("active handover");
    let (mut resumed, adopted) = Connections::restore(snap).expect("valid snapshot");
    assert_eq!(resumed.peek_off(7), 0);
    resumed.take(adopted.finished());
    assert_eq!(
        drain(&mut resumed),
        vec![Output::ExecFinished { exec_count: 1 }]
    );
    resumed.take(Input::AcceptStart {
        connection: 7,
        len: 5,
    });
    let Output::Call(resumed_call) = only(&mut resumed) else {
        panic!("expected Call after restore");
    };
    assert_eq!(resumed_call.peek_off(), 0);
    assert_eq!(resumed_call.bytes(), b"hello");
    assert!(resumed.invariants_hold());
}

/// Abandoning an in-flight `Handler::accept` call clears the flight without advancing `peek_off`,
/// so unread bytes (both from `peek_off == 0` and `peek_off > 0`) remain immediately re-offerable
/// if an exec cancels instead of replacing the daemon.
#[test]
fn accept_abandon_preserves_peek_off_and_allows_immediate_retry() {
    let mut machine = Connections::new(vec![1]);
    let conn = 9;
    open(&mut machine, 1, conn);
    machine.take(Input::Read {
        connection: conn,
        bytes: b"ab".to_vec(),
    });
    assert!(drain(&mut machine).is_empty());

    // Case 1: abandon with peek_off == 0 keeps peek_off == 0 and clears flight.
    machine.take(Input::AcceptStart {
        connection: conn,
        len: 2,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("expected Call");
    };
    assert_eq!(call.peek_off(), 0);
    assert_eq!(call.bytes(), b"ab");
    machine.take(call.abandon());
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.peek_off(conn), 0);
    assert!(machine.accept_flight(conn).is_none());

    // Re-offering the same 2 bytes succeeds immediately (would be refused if peek_off advanced).
    machine.take(Input::AcceptStart {
        connection: conn,
        len: 2,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("expected retry Call");
    };
    assert_eq!(call.peek_off(), 0);
    assert_eq!(call.bytes(), b"ab");
    machine.take(call.need_more());
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.peek_off(conn), 2);

    // Case 2: abandon with peek_off == 2 preserves peek_off == 2 (not 5).
    machine.take(Input::Read {
        connection: conn,
        bytes: b"cde".to_vec(),
    });
    assert!(drain(&mut machine).is_empty());
    machine.take(Input::AcceptStart {
        connection: conn,
        len: 5,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("expected second Call");
    };
    assert_eq!(call.peek_off(), 2);
    assert_eq!(call.bytes(), b"cde");
    machine.take(call.abandon());
    assert!(drain(&mut machine).is_empty());
    assert_eq!(machine.peek_off(conn), 2);
    assert!(machine.accept_flight(conn).is_none());

    // Re-offering up to 5 hands back only the unpeeked suffix "cde".
    machine.take(Input::AcceptStart {
        connection: conn,
        len: 5,
    });
    let Output::Call(call) = only(&mut machine) else {
        panic!("expected retry Call after peek_off > 0 abandon");
    };
    assert_eq!(call.peek_off(), 2);
    assert_eq!(call.bytes(), b"cde");
    machine.take(call.commit(5));
    let Output::Delivered(delivered) = only(&mut machine) else {
        panic!("expected Delivered");
    };
    assert_eq!(delivered.bytes(), b"abcde");
    assert!(machine.invariants_hold());
}
