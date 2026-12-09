use std::collections::{BTreeMap, BTreeSet};
use hlse_core::connections::{
    ConnId, ConnState, ConnectionFault, Connections, Input, ListenerId, Output, recorded,
};
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::violate as fail;

struct ConnSnap {
    state: ConnState,
    rx_buf: Vec<u8>,
    rx_off: usize,
    tx_buf: Vec<u8>,
    tx_off: usize,
}

fn snap_conns(m: &Connections, conns: &[ConnId]) -> Vec<(ConnId, ConnSnap)> {
    conns
        .iter()
        .map(|&c| {
            (
                c,
                ConnSnap {
                    state: m.state(c),
                    rx_buf: m.rx_buf(c).to_vec(),
                    rx_off: m.rx_off(c),
                    tx_buf: m.tx_buf(c).to_vec(),
                    tx_off: m.tx_off(c),
                },
            )
        })
        .collect()
}

fn step_and_check(
    m: &mut Connections,
    input: Input,
    init_listeners: &BTreeSet<ListenerId>,
    conns: &[ConnId],
    obs_read: &mut BTreeMap<ConnId, Vec<u8>>,
    obs_delivered: &mut BTreeMap<ConnId, Vec<u8>>,
    obs_responded: &mut BTreeMap<ConnId, Vec<u8>>,
    obs_written: &mut BTreeMap<ConnId, Vec<u8>>,
) -> Vec<Output> {
    // What each connection's handler holds of its frame (`peeked` in `Connections.tla`), kept
    // across steps like the observed streams.
    thread_local! {
        static PEEKED: std::cell::RefCell<BTreeMap<ConnId, Vec<u8>>> =
            std::cell::RefCell::new(BTreeMap::new());
    }
    let pre_execing = m.execing();
    let pre_alive = m.engine_alive();
    let pre_listeners = m.listeners();
    let pre_conns = snap_conns(m, conns);

    let read_rec = match &input {
        Input::Read { connection, bytes } => Some((*connection, bytes.clone())),
        _ => None,
    };
    let resp_rec = match &input {
        Input::Respond {
            connection, bytes, ..
        } => Some((*connection, bytes.clone())),
        _ => None,
    };

    m.take(input);
    let outs = drain(m);
    let refused = outs.iter().any(|o| matches!(o, Output::Fault(_)));

    if !refused {
        if let Some((cid, bytes)) = read_rec {
            obs_read.entry(cid).or_default().extend_from_slice(&bytes);
        }
        if let Some((cid, bytes)) = resp_rec {
            obs_responded
                .entry(cid)
                .or_default()
                .extend_from_slice(&bytes);
        }
    }

    for out in &outs {
        match out {
            Output::Call(call) => {
                // C5_NewBytes: every call hands at least one byte its handler has not peeked.
                if call.bytes().is_empty() {
                    fail("C5_NewBytes", "a call handed no byte its handler had not peeked");
                }
                // The handler keeps the first `peek_off` bytes it holds, then the segment.
                PEEKED.with(|peeked| {
                    let mut peeked = peeked.borrow_mut();
                    let held = peeked.entry(call.connection()).or_default();
                    held.truncate(call.peek_off());
                    held.extend_from_slice(call.bytes());
                });
            }
            Output::Close(close) => {
                PEEKED.with(|peeked| peeked.borrow_mut().remove(&close.connection()));
            }
            Output::Handover(_) | Output::EngineLost { .. } => {
                PEEKED.with(|peeked| peeked.borrow_mut().clear())
            }
            Output::Delivered(delivered) => {
                PEEKED.with(|peeked| peeked.borrow_mut().remove(&delivered.connection()));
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

    // C3_ListenersKept: listeners are never dropped.
    if m.listeners() != *init_listeners {
        fail("C3_ListenersKept", "active listeners changed");
    }

    // C3_Survival (SurvivalAction): exec and engine loss/restart preserve listeners,
    // connection states, and live unread/pending buffers & offsets.
    let recovery_edge = m.execing() != pre_execing || m.engine_alive() != pre_alive;
    if recovery_edge && m.listeners() != pre_listeners {
        fail("C3_Survival", "listeners changed across exec/engine-loss edge");
    }
    for (cid, pre) in &pre_conns {
        let rx_now = m.rx_buf(*cid);
        let tx_now = m.tx_buf(*cid);
        if recovery_edge {
            if m.state(*cid) != pre.state {
                fail("C3_Survival", "connection state changed across exec/engine-loss");
            }
            if rx_now != pre.rx_buf.as_slice() {
                fail("C3_Survival", "rx_buf changed across exec/engine-loss");
            }
            if m.rx_off(*cid) != pre.rx_off {
                fail("C3_Survival", "rx_off changed across exec/engine-loss");
            }
            if tx_now != pre.tx_buf.as_slice() {
                fail("C3_Survival", "tx_buf changed across exec/engine-loss");
            }
            if m.tx_off(*cid) != pre.tx_off {
                fail("C3_Survival", "tx_off changed across exec/engine-loss");
            }
        }
    }

    // C1_InboundOrder: for open connections, obs_delivered.len() == rx_off and
    // obs_delivered ++ rx_buf == obs_read.
    for &cid in conns {
        if m.state(cid) == ConnState::Open {
            let rx_off = m.rx_off(cid);
            let del = obs_delivered.get(&cid).map(Vec::as_slice).unwrap_or(&[]);
            let read = obs_read.get(&cid).map(Vec::as_slice).unwrap_or(&[]);
            let mut full = del.to_vec();
            full.extend_from_slice(m.rx_buf(cid));
            if del.len() != rx_off || full != read {
                fail(
                    "C1_InboundOrder",
                    "observed delivered stream diverged from rx_off / read stream",
                );
            }
        }
    }

    // C2_OutboundOrder: for open connections, obs_written.len() == tx_off and
    // obs_written ++ tx_buf == obs_responded.
    for &cid in conns {
        if m.state(cid) == ConnState::Open {
            let tx_off = m.tx_off(cid);
            let wr = obs_written.get(&cid).map(Vec::as_slice).unwrap_or(&[]);
            let resp = obs_responded.get(&cid).map(Vec::as_slice).unwrap_or(&[]);
            let mut full = wr.to_vec();
            full.extend_from_slice(m.tx_buf(cid));
            if wr.len() != tx_off || full != resp {
                fail(
                    "C2_OutboundOrder",
                    "observed written stream diverged from tx_off / responded stream",
                );
            }
        }
    }

    // C4_HandoverHoldsTaken: an exec holds the machine only with the intake stopped, every
    // take and dial settled, and no accept call or peek offset active.
    if m.execing()
        && (m.intake_open()
            || m.taking() != 0
            || m.dialing() != 0
            || conns
                .iter()
                .any(|&cid| m.accept_flight(cid).is_some() || m.peek_off(cid) != 0))
    {
        fail(
            "C4_HandoverHoldsTaken",
            "an exec holds the machine with intake open, take/dial outstanding, or accept/peek active",
        );
    }

    // C5_PeekedPrefix: what each open connection's handler holds is exactly its unread prefix,
    // and the machine counts as peeked no byte the handler does not hold.
    for &cid in conns {
        if m.state(cid) == ConnState::Open {
            let held = PEEKED.with(|peeked| peeked.borrow().get(&cid).cloned().unwrap_or_default());
            let unread = m.unread(cid);
            if m.peek_off(cid) > held.len()
                || held.len() > unread.len()
                || held.as_slice() != &unread[..held.len()]
            {
                fail(
                    "C5_PeekedPrefix",
                    "the handler's frame diverged from the unread prefix or its peek offset",
                );
            }
        }
    }

    if !m.invariants_hold() {
        fail("C1_InboundOrder", "Connections::invariants_hold returned false");
    }

    outs
}

fn main() {
    let init_listeners = BTreeSet::from([1u32, 2u32]);
    let conns = [1u64, 2u64];
    let mut m = Connections::new(init_listeners.iter().copied());
    let mut obs_read: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_delivered: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_responded: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
    let mut obs_written: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();

    // Accept conn 1 under a granted take and dial conn 2.
    step_and_check(
        &mut m,
        Input::Take { listener: 1 },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::accept(1, 1),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::Connect {
            address: "127.0.0.1:2379".to_owned(),
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::establish(2),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // Inbound read + partial AcceptNeedMore + AcceptCommit (covers SkipReadByte, DuplicateConsume).
    step_and_check(
        &mut m,
        Input::Read {
            connection: 1,
            bytes: b"abcdef".to_vec(),
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::AcceptStart {
            connection: 1,
            len: 3,
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::need_more(1, 0),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    // A call over the 3 bytes the handler peeked hands nothing new and is refused (covers
    // EmptyPeek); the next call offers one more byte and hands only it (covers ResendPeeked),
    // and its commit of the first 3 ends the peek (covers KeepPeekOffOnCommit).
    let empty = step_and_check(
        &mut m,
        Input::AcceptStart {
            connection: 1,
            len: 3,
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    if !matches!(empty.as_slice(), [Output::Fault(ConnectionFault::EmptyAccept(1))]) {
        fail("C5_NewBytes", "a call over the bytes the handler peeked was not refused");
    }
    step_and_check(
        &mut m,
        Input::AcceptStart {
            connection: 1,
            len: 4,
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::commit(1, 0, 3),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // Outbound respond + partial Written (covers SkipWriteByte, DuplicateWrite).
    step_and_check(
        &mut m,
        Input::Respond {
            connection: 1,
            generation: 0,
            bytes: b"hello".to_vec(),
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::written(1, 0, 2),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // A dial outstanding when the exec stops the intake: the exec starts only once the dial
    // settled (covers ExecWhileDialing).
    step_and_check(
        &mut m,
        Input::Connect {
            address: "127.0.0.1:4317".to_owned(),
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // Daemon exec with open connections, non-empty rx_buf/tx_buf, and rx_off > 0, tx_off > 0
    // (covers DropConnOnExec, DropBufOnExec, ResetTxOffOnExec).
    step_and_check(
        &mut m,
        Input::StopIntake,
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::DaemonExecStart,
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::dial_failed("127.0.0.1:4317".to_owned()),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    // An in-flight accept call when exec starts must refuse the exec until settled
    // (covers ExecWhileAcceptInFlight).
    step_and_check(
        &mut m,
        Input::AcceptStart {
            connection: 1,
            len: 3,
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::DaemonExecStart,
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::need_more(1, 0),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::DaemonExecStart,
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::exec_finish(1),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // The handler peeks unread "def", then the engine is lost
    // (covers DropBufOnLoss, ResetRxOffOnLoss, KeepPeekOffOnLoss).
    step_and_check(
        &mut m,
        Input::AcceptStart {
            connection: 1,
            len: 3,
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        recorded::need_more(1, 0),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::LoseEngine,
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::RestartEngine,
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // New engine (gen 1) starts accept on unread "def", then a stale commit from lost gen 0
    // arrives and MUST be refused without delivering or advancing rx_off (covers StaleAcceptCommit).
    step_and_check(
        &mut m,
        Input::AcceptStart {
            connection: 1,
            len: 3,
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    let rx_off_before_stale = m.rx_off(1);
    let stale_outs = step_and_check(
        &mut m,
        recorded::commit(1, 0, 3),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    if !matches!(
        stale_outs.as_slice(),
        [Output::Fault(ConnectionFault::StaleGeneration {
            connection: 1,
            expected: 1,
            found: 0,
        })]
    ) || m.rx_off(1) != rx_off_before_stale
    {
        fail(
            "C1_InboundOrder",
            "stale generation AcceptCommit was accepted instead of refused",
        );
    }

    // Current engine (gen 1) commits remaining "def" cleanly.
    step_and_check(
        &mut m,
        recorded::commit(1, 1, 3),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );

    // WriteError on conn 2 with pending outbound bytes must close conn 2 without silently
    // advancing tx_off (covers SilentWriteDrop).
    step_and_check(
        &mut m,
        Input::Respond {
            connection: 2,
            generation: 1,
            bytes: b"resp".to_vec(),
        },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    let we_outs = step_and_check(
        &mut m,
        recorded::write_error(2),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    if we_outs != vec![recorded::close(2)] || m.state(2) != ConnState::Closed {
        fail(
            "C2_OutboundOrder",
            "WriteError failed to close connection with pending outbound bytes",
        );
    }

    // Flush remaining outbound bytes on conn 1 and close cleanly.
    step_and_check(
        &mut m,
        recorded::written(1, 2, 3),
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
    step_and_check(
        &mut m,
        Input::Close { connection: 1 },
        &init_listeners,
        &conns,
        &mut obs_read,
        &mut obs_delivered,
        &mut obs_responded,
        &mut obs_written,
    );
}
