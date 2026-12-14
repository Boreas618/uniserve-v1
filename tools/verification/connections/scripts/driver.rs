use std::collections::{BTreeMap, BTreeSet};
use hlse_core::connections::{
    AcceptFlight, ConnId, ConnState, Connections, Input, ListenerId, Output, recorded,
};
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::{
    JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep, numbered_ids,
};

fn parse_bytes(arr: &[JsonValue], byte_ids: &BTreeMap<String, u8>) -> Vec<u8> {
    arr.iter()
        .map(|v| *byte_ids.get(v.as_str()).unwrap_or_else(|| {
            panic!("unknown TLA byte symbol {:?}", v)
        }))
        .collect()
}

fn parse_cstate(s: &str) -> ConnState {
    match s {
        "unused" => ConnState::Unused,
        "open" => ConnState::Open,
        "closed" => ConnState::Closed,
        other => panic!("unknown TLA cstate {other:?}"),
    }
}

fn assert_state_matches_tla(
    m: &Connections,
    st: &JsonValue,
    listener_ids: &BTreeMap<String, ListenerId>,
    conn_ids: &BTreeMap<String, ConnId>,
    byte_ids: &BTreeMap<String, u8>,
    obs_delivered: &BTreeMap<ConnId, Vec<u8>>,
    obs_written: &BTreeMap<ConnId, Vec<u8>>,
    obs_peeked: &BTreeMap<ConnId, Vec<u8>>,
    ctx: &str,
) {
    assert!(m.invariants_hold(), "{ctx}: Connections::invariants_hold failed");

    let exp_listeners: BTreeSet<ListenerId> = st
        .get("listeners")
        .as_tla_set()
        .iter()
        .map(|l| *listener_ids.get(l.as_str()).unwrap())
        .collect();
    assert_eq!(m.listeners(), exp_listeners, "{ctx}: listeners mismatch");

    assert_eq!(m.execing(), st.get("execing").as_bool(), "{ctx}: execing");
    assert_eq!(m.exec_count(), st.get("execCount").as_u64(), "{ctx}: exec_count");
    assert_eq!(m.intake_open(), st.get("intakeOpen").as_bool(), "{ctx}: intake_open");
    assert_eq!(m.taking(), st.get("taking").as_u64(), "{ctx}: taking");
    assert_eq!(m.dialing(), st.get("dialing").as_u64(), "{ctx}: dialing");
    assert_eq!(m.engine_alive(), st.get("engineAlive").as_bool(), "{ctx}: engine_alive");
    assert_eq!(m.engine_gen(), st.get("engineGen").as_u64(), "{ctx}: engine_gen");
    assert_eq!(m.loss_count(), st.get("lossCount").as_u64(), "{ctx}: loss_count");

    let mut exp_open: Vec<ConnId> = Vec::new();
    for (c_str, &cid) in conn_ids {
        let exp_state = parse_cstate(st.get("cstate").tla_fn_get(c_str).as_str());
        assert_eq!(m.state(cid), exp_state, "{ctx}: cstate[{c_str}]");
        if exp_state == ConnState::Open {
            exp_open.push(cid);
        }

        let exp_rx_buf = parse_bytes(st.get("rxBuf").tla_fn_get(c_str).as_arr(), byte_ids);
        let exp_rx_off = st.get("rxOff").tla_fn_get(c_str).as_usize();
        let exp_delivered = parse_bytes(st.get("delivered").tla_fn_get(c_str).as_arr(), byte_ids);
        assert_eq!(
            obs_delivered.get(&cid).map(Vec::as_slice).unwrap_or(&[]),
            exp_delivered.as_slice(),
            "{ctx}: observed Output::Delivered stream[{c_str}]"
        );

        let exp_tx_buf = parse_bytes(st.get("txBuf").tla_fn_get(c_str).as_arr(), byte_ids);
        let exp_tx_off = st.get("txOff").tla_fn_get(c_str).as_usize();
        let exp_written = parse_bytes(st.get("written").tla_fn_get(c_str).as_arr(), byte_ids);
        assert_eq!(
            obs_written.get(&cid).map(Vec::as_slice).unwrap_or(&[]),
            exp_written.as_slice(),
            "{ctx}: observed Output::Flushed stream[{c_str}]"
        );

        if exp_state == ConnState::Open {
            assert_eq!(m.rx_off(cid), exp_rx_off, "{ctx}: rx_off[{c_str}]");
            assert_eq!(m.rx_buf(cid), &exp_rx_buf[exp_rx_off..], "{ctx}: rx_buf[{c_str}]");
            assert_eq!(m.unread(cid), &exp_rx_buf[exp_rx_off..], "{ctx}: unread[{c_str}]");
            assert_eq!(m.tx_off(cid), exp_tx_off, "{ctx}: tx_off[{c_str}]");
            assert_eq!(m.tx_buf(cid), &exp_tx_buf[exp_tx_off..], "{ctx}: tx_buf[{c_str}]");
            assert_eq!(
                m.pending_write(cid),
                &exp_tx_buf[exp_tx_off..],
                "{ctx}: pending_write[{c_str}]"
            );
        } else {
            assert_eq!(m.rx_off(cid), 0, "{ctx}: evicted rx_off[{c_str}]");
            assert!(m.rx_buf(cid).is_empty(), "{ctx}: evicted rx_buf[{c_str}]");
            assert!(m.unread(cid).is_empty(), "{ctx}: evicted unread[{c_str}]");
            assert_eq!(m.tx_off(cid), 0, "{ctx}: evicted tx_off[{c_str}]");
            assert!(m.tx_buf(cid).is_empty(), "{ctx}: evicted tx_buf[{c_str}]");
            assert!(m.pending_write(cid).is_empty(), "{ctx}: evicted pending_write[{c_str}]");
        }

        // A call in flight began at the peek offset, which stays until it is answered.
        let exp_peek_off = st.get("peekOff").tla_fn_get(c_str).as_usize();
        assert_eq!(m.peek_off(cid), exp_peek_off, "{ctx}: peek_off[{c_str}]");
        let exp_peeked = parse_bytes(st.get("peeked").tla_fn_get(c_str).as_arr(), byte_ids);
        assert_eq!(
            obs_peeked.get(&cid).map(Vec::as_slice).unwrap_or(&[]),
            exp_peeked.as_slice(),
            "{ctx}: frame the Call segments handed[{c_str}]"
        );

        let fl_v = st.get("acceptFlight").tla_fn_get(c_str);
        let exp_flight = if fl_v.get("active").as_bool() {
            Some(AcceptFlight {
                generation: fl_v.get("gen").as_u64(),
                off: fl_v.get("off").as_usize(),
                peek_off: exp_peek_off,
                len: fl_v.get("len").as_usize(),
            })
        } else {
            None
        };
        assert_eq!(m.accept_flight(cid), exp_flight, "{ctx}: accept_flight[{c_str}]");
    }
    exp_open.sort();
    assert_eq!(m.open_connections(), exp_open, "{ctx}: open_connections");
    assert_eq!(m.live_count(), exp_open.len(), "{ctx}: live_count");
}

struct ConnectionsTraceState {
    listener_ids: BTreeMap<String, ListenerId>,
    conn_ids: BTreeMap<String, ConnId>,
    conn_by_id: Vec<(ConnId, String)>,
    m: Connections,
    obs_delivered: BTreeMap<ConnId, Vec<u8>>,
    obs_written: BTreeMap<ConnId, Vec<u8>>,
    obs_peeked: BTreeMap<ConnId, Vec<u8>>,
}

struct ConnectionsReplay {
    byte_ids: BTreeMap<String, u8>,
}

impl ConnectionsReplay {
    fn from_root(root: &JsonValue) -> Self {
        let mut all_bytes: BTreeSet<String> = BTreeSet::new();
        for tr in root.get("traces").as_arr() {
            for step in tr.as_arr() {
                let act = step.get("action").as_str();
                let args = step.get("args").as_arr();
                if matches!(act, "SocketRead" | "HandlerRespond") {
                    all_bytes.insert(args[1].as_str().to_owned());
                }
                let st = step.get("state");
                for field in ["rxBuf", "txBuf", "delivered", "written", "peeked"] {
                    for (_, seq_v) in st.get(field).as_tla_fn() {
                        for b in seq_v.as_arr() {
                            all_bytes.insert(b.as_str().to_owned());
                        }
                    }
                }
            }
        }
        Self {
            byte_ids: numbered_ids(all_bytes, 1),
        }
    }
}

impl TraceReplay for ConnectionsReplay {
    type State = ConnectionsTraceState;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        init_ctx: &str,
    ) -> Self::State {
        let init_st = steps[0].get("state");
        let listener_ids: BTreeMap<String, ListenerId> =
            numbered_ids(init_st.get("listeners").tla_str_set(), 1);
        let conn_ids: BTreeMap<String, ConnId> = numbered_ids(
            init_st.get("cstate").as_tla_fn().into_iter().map(|(k, _)| k),
            1,
        );
        let conn_by_id: Vec<(ConnId, String)> = conn_ids
            .iter()
            .map(|(s, &id)| (id, s.clone()))
            .collect::<BTreeMap<ConnId, String>>()
            .into_iter()
            .collect();

        let m = Connections::new(listener_ids.values().copied());
        let obs_delivered = BTreeMap::new();
        let obs_written = BTreeMap::new();
        let obs_peeked = BTreeMap::new();

        assert_state_matches_tla(
            &m,
            init_st,
            &listener_ids,
            &conn_ids,
            &self.byte_ids,
            &obs_delivered,
            &obs_written,
            &obs_peeked,
            init_ctx,
        );

        ConnectionsTraceState {
            listener_ids,
            conn_ids,
            conn_by_id,
            m,
            obs_delivered,
            obs_written,
            obs_peeked,
        }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let si = step.step_index;
        let prev_st = step.prev_state();
        let post_st = step.post_state();
        let act = step.action;
        let args = step.args();
        let ctx = step.context();
        let byte_ids = &self.byte_ids;
        let listener_ids = &state.listener_ids;
        let conn_ids = &state.conn_ids;
        let conn_by_id = &state.conn_by_id;
        let m = &mut state.m;
        let obs_delivered = &mut state.obs_delivered;
        let obs_written = &mut state.obs_written;
        let obs_peeked = &mut state.obs_peeked;

            let expected_out: Vec<Output> = match act {
                "Take" => {
                    let listener = *listener_ids.get(args[0].as_str()).unwrap();
                    m.take(Input::Take { listener });
                    vec![recorded::grant(listener)]
                }
                "Untake" => {
                    let listener = *listener_ids.get(args[0].as_str()).unwrap();
                    m.take(recorded::untake(listener));
                    vec![]
                }
                "StopIntake" => {
                    m.take(Input::StopIntake);
                    vec![]
                }
                "ResumeIntake" => {
                    m.take(Input::ResumeIntake);
                    vec![]
                }
                "Accept" => {
                    let listener = *listener_ids.get(args[0].as_str()).unwrap();
                    let connection = *conn_ids.get(args[1].as_str()).unwrap();
                    m.take(recorded::accept(listener, connection));
                    vec![recorded::accepted(listener, connection)]
                }
                "Connect" => {
                    let address = format!("peer-{si}");
                    m.take(Input::Connect {
                        address: address.clone(),
                    });
                    vec![recorded::dial(address)]
                }
                "Establish" => {
                    let connection = *conn_ids.get(args[0].as_str()).unwrap();
                    m.take(recorded::establish(connection));
                    vec![recorded::established(connection)]
                }
                "DialFailed" => {
                    m.take(recorded::dial_failed(format!("peer-{si}")));
                    vec![]
                }
                "SocketRead" => {
                    let connection = *conn_ids.get(args[0].as_str()).unwrap();
                    let b = *byte_ids.get(args[1].as_str()).unwrap();
                    m.take(Input::Read {
                        connection,
                        bytes: vec![b],
                    });
                    vec![]
                }
                "AcceptStart" => {
                    let c_str = args[0].as_str();
                    let connection = *conn_ids.get(c_str).unwrap();
                    let len = args[1].as_usize();
                    let generation = prev_st.get("engineGen").as_u64();
                    let offset = prev_st.get("rxOff").tla_fn_get(c_str).as_usize();
                    let peek_off = prev_st.get("peekOff").tla_fn_get(c_str).as_usize();
                    let prev_rx = parse_bytes(
                        prev_st.get("rxBuf").tla_fn_get(c_str).as_arr(),
                        &byte_ids,
                    );
                    m.take(Input::AcceptStart { connection, len });
                    vec![recorded::call(
                        connection,
                        generation,
                        offset,
                        peek_off,
                        prev_rx[offset + peek_off..offset + len].to_vec(),
                    )]
                }
                "AcceptNeedMore" => {
                    let connection = *conn_ids.get(args[0].as_str()).unwrap();
                    let generation = prev_st.get("engineGen").as_u64();
                    m.take(recorded::need_more(connection, generation));
                    vec![]
                }
                "AcceptAbandon" => {
                    let connection = *conn_ids.get(args[0].as_str()).unwrap();
                    let generation = prev_st.get("engineGen").as_u64();
                    m.take(recorded::abandon(connection, generation));
                    vec![]
                }
                "AcceptCommit" => {
                    let c_str = args[0].as_str();
                    let connection = *conn_ids.get(c_str).unwrap();
                    let fl = prev_st.get("acceptFlight").tla_fn_get(c_str);
                    let generation = fl.get("gen").as_u64();
                    let offset = fl.get("off").as_usize();
                    let consumed = args[1].as_usize();
                    let prev_rx = parse_bytes(
                        prev_st.get("rxBuf").tla_fn_get(c_str).as_arr(),
                        &byte_ids,
                    );
                    let chunk = prev_rx[offset..offset + consumed].to_vec();
                    m.take(recorded::commit(connection, generation, consumed));
                    vec![recorded::delivered(connection, offset, chunk)]
                }
                "HandlerRespond" => {
                    let c_str = args[0].as_str();
                    let connection = *conn_ids.get(c_str).unwrap();
                    let generation = prev_st.get("engineGen").as_u64();
                    let b = *byte_ids.get(args[1].as_str()).unwrap();
                    let offset = prev_st.get("txBuf").tla_fn_get(c_str).as_arr().len();
                    m.take(Input::Respond {
                        connection,
                        generation,
                        bytes: vec![b],
                    });
                    vec![recorded::write(connection, offset, vec![b])]
                }
                "SocketWrite" => {
                    let c_str = args[0].as_str();
                    let connection = *conn_ids.get(c_str).unwrap();
                    let count = args[1].as_usize();
                    let offset = prev_st.get("txOff").tla_fn_get(c_str).as_usize();
                    let prev_tx = parse_bytes(
                        prev_st.get("txBuf").tla_fn_get(c_str).as_arr(),
                        &byte_ids,
                    );
                    let chunk = prev_tx[offset..offset + count].to_vec();
                    m.take(recorded::written(connection, offset, count));
                    vec![Output::Flushed {
                        connection,
                        offset,
                        bytes: chunk,
                    }]
                }
                "WriteError" => {
                    let connection = *conn_ids.get(args[0].as_str()).unwrap();
                    m.take(recorded::write_error(connection));
                    vec![recorded::close(connection)]
                }
                "CloseConn" => {
                    let connection = *conn_ids.get(args[0].as_str()).unwrap();
                    m.take(Input::Close { connection });
                    vec![recorded::close(connection)]
                }
                "DaemonExecStart" => {
                    let exec_count = post_st.get("execCount").as_u64();
                    m.take(Input::DaemonExecStart);
                    vec![recorded::handover(exec_count)]
                }
                "DaemonExecFinish" | "DaemonExecCancel" => {
                    let exec_count = post_st.get("execCount").as_u64();
                    let mut exp = if act == "DaemonExecFinish" {
                        m.take(recorded::exec_finish(exec_count));
                        vec![Output::ExecFinished { exec_count }]
                    } else {
                        m.take(recorded::exec_cancel(exec_count));
                        vec![Output::ExecCancelled { exec_count }]
                    };
                    for (cid, c_str) in conn_by_id {
                        let st_name = post_st.get("cstate").tla_fn_get(c_str).as_str();
                        if st_name == "open" {
                            let tx_off = post_st.get("txOff").tla_fn_get(c_str).as_usize();
                            let tx_buf = parse_bytes(
                                post_st.get("txBuf").tla_fn_get(c_str).as_arr(),
                                &byte_ids,
                            );
                            if tx_off < tx_buf.len() {
                                exp.push(recorded::write(*cid, tx_off, tx_buf[tx_off..].to_vec()));
                            }
                        }
                    }
                    exp
                }
                "LoseEngine" => {
                    let loss_count = post_st.get("lossCount").as_u64();
                    m.take(Input::LoseEngine);
                    vec![Output::EngineLost { loss_count }]
                }
                "RestartEngine" => {
                    let generation = post_st.get("engineGen").as_u64();
                    m.take(Input::RestartEngine);
                    vec![Output::EngineRestarted { generation }]
                }
                other => panic!("{ctx}: unhandled Connections action {other:?}"),
            };

            let got_out = drain(m);
            assert_eq!(got_out, expected_out, "{ctx}: item-for-item Output mismatch");

            // The handler of a closed connection, a lost engine, or a daemon exec handover
            // holds no frame.
            match act {
                "CloseConn" | "WriteError" => {
                    obs_peeked.remove(conn_ids.get(args[0].as_str()).unwrap());
                }
                "DaemonExecStart" | "LoseEngine" => obs_peeked.clear(),
                _ => {}
            }
            for out in &got_out {
                match out {
                    Output::Call(call) => {
                        // The handler keeps the first `peek_off` bytes it holds, then the segment.
                        let held = obs_peeked.entry(call.connection()).or_default();
                        held.truncate(call.peek_off());
                        held.extend_from_slice(call.bytes());
                    }
                    Output::Delivered(delivered) => {
                        obs_delivered
                            .entry(delivered.connection())
                            .or_default()
                            .extend_from_slice(delivered.bytes());
                        obs_peeked.remove(&delivered.connection());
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

            assert_state_matches_tla(
                m,
                post_st,
                listener_ids,
                conn_ids,
                byte_ids,
                obs_delivered,
                obs_written,
                obs_peeked,
                &ctx,
            );
            StepAction::Continue
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JsonValue::parse(&raw).expect("parse JSON");
    let replay = ConnectionsReplay::from_root(&root);
    let report = ReplayDriver::new(replay).run(&root);
    println!("{}", report.summary_line("connections"));
}
