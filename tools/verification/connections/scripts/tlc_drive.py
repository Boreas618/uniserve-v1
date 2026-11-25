#!/usr/bin/env python3
# ruff: noqa: E501
"""Bidirectional TLC -> Rust replay driver for `Connections`.

Generates genuine TLA+ behaviours from `Connections.tla` via `tlc_sim.simulate`
on `MC_Stream`, `MC_Recovery`, and `MC_MultiRecovery`, compiles a Rust driver
directly against the shipped Verus-verified `core/src/connections.rs`,
drives `Connections` through `Machine::take` and `drain(&mut m)` for every TLA+
action, and asserts item-for-item identical `Vec<Output>`, full post-state
agreement, and `m.invariants_hold()` at every step.

Usage:
    tlc_drive.py [--seed S] [--deps-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIF_DIR = HERE.parents[1]
sys.path = [str(VERIF_DIR)] + [
    p for p in sys.path if Path(p or ".").resolve() != HERE
]

import rust_hazards as shared_rust_hazards  # noqa: E402
import tlc_drive as shared_tlc_drive  # noqa: E402

CONNECTIONS_DRIVER_RS = (
    shared_tlc_drive.RUST_JSON_PARSER
    + r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::connections::{
    AcceptFlight, ConnId, ConnState, Connections, Input, ListenerId, Output, recorded,
};
use evoserve_core::machine::{Machine, drain};

fn parse_bytes(arr: &[JVal], byte_ids: &BTreeMap<String, u8>) -> Vec<u8> {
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
    st: &JVal,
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

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();

    // Collect all byte symbols appearing across all traces for deterministic byte IDs.
    let mut all_bytes: BTreeSet<String> = BTreeSet::new();
    for tr in traces {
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
    let byte_ids: BTreeMap<String, u8> = all_bytes
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, (i + 1) as u8))
        .collect();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let init_st = steps[0].get("state");

        let mut listener_syms: Vec<String> = init_st
            .get("listeners")
            .as_tla_set()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        listener_syms.sort();
        let listener_ids: BTreeMap<String, ListenerId> = listener_syms
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), (i + 1) as ListenerId))
            .collect();

        let mut conn_syms: Vec<String> = init_st
            .get("cstate")
            .as_tla_fn()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        conn_syms.sort();
        let conn_ids: BTreeMap<String, ConnId> = conn_syms
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), (i + 1) as ConnId))
            .collect();
        let conn_by_id: Vec<(ConnId, String)> = conn_ids
            .iter()
            .map(|(s, &id)| (id, s.clone()))
            .collect::<BTreeMap<ConnId, String>>()
            .into_iter()
            .collect();

        let mut m = Connections::new(listener_ids.values().copied());
        let mut obs_delivered: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
        let mut obs_written: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
        let mut obs_peeked: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();

        assert_state_matches_tla(
            &m,
            init_st,
            &listener_ids,
            &conn_ids,
            &byte_ids,
            &obs_delivered,
            &obs_written,
            &obs_peeked,
            &format!("{cfg_name} trace#{ti} Init"),
        );

        for si in 1..steps.len() {
            let step = &steps[si];
            let prev_st = steps[si - 1].get("state");
            let post_st = step.get("state");
            let act = step.get("action").as_str();
            let args = step.get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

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
                    for (cid, c_str) in &conn_by_id {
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

            let got_out = drain(&mut m);
            assert_eq!(got_out, expected_out, "{ctx}: item-for-item Output mismatch");

            // The handler of a closed connection or of a lost engine holds no frame.
            match act {
                "CloseConn" | "WriteError" => {
                    obs_peeked.remove(conn_ids.get(args[0].as_str()).unwrap());
                }
                "LoseEngine" => obs_peeked.clear(),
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
                &m,
                post_st,
                &listener_ids,
                &conn_ids,
                &byte_ids,
                &obs_delivered,
                &obs_written,
                &obs_peeked,
                &ctx,
            );
        }
    }

    println!(
        "ok    tlc->rust connections {cfg_name}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}
"""
)

CONNECTIONS_REPLAY = shared_tlc_drive.ReplaySpec(
    name="connections",
    model_dir="tools/verification/connections",
    configs=(
        ("MC_Stream", 25, 35),
        ("MC_Recovery", 30, 40),
        ("MC_MultiRecovery", 30, 40),
    ),
    roots=("connections",),
    driver_rs=CONNECTIONS_DRIVER_RS,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Drive shipped Rust Connections machine from TLC behaviours."
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deps-dir", type=Path, default=None)
    args = ap.parse_args()

    deps_tuple = shared_rust_hazards.find_compatible_verus_deps(args.deps_dir)
    return shared_tlc_drive.run_replay_model(
        CONNECTIONS_REPLAY, deps_tuple, args.seed
    )


if __name__ == "__main__":
    raise SystemExit(main())
