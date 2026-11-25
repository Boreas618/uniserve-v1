#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard verification runner for `Connections`.

Copies the shipped `core/src/{collections,handles,fault,machine,
connections}.rs` into a temporary directory, verifies the unmutated baseline
satisfies C1 to C5, then applies each of the 16 surgical 1-guard mutations
matching `Connections.tla` hazards to fresh temp copies and asserts every
mutated build fails with the expected `VIOLATED:<Property>` marker.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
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

CONNECTIONS_HARNESS_RS = r"""
use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::connections::{
    ConnId, ConnState, ConnectionFault, Connections, Input, ListenerId, Output, recorded,
};
use evoserve_core::machine::{Machine, drain};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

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
            Output::EngineLost { .. } => PEEKED.with(|peeked| peeked.borrow_mut().clear()),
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

    // C4_HandoverHoldsTaken: an exec holds the machine only with the intake stopped and every
    // take and dial settled.
    if m.execing() && (m.intake_open() || m.taking() != 0 || m.dialing() != 0) {
        fail(
            "C4_HandoverHoldsTaken",
            "an exec holds the machine with the intake open or a take or dial outstanding",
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
"""

CONNECTIONS_MODEL = shared_rust_hazards.ModelSpec(
    name="connections",
    roots=("connections",),
    harness_rs=CONNECTIONS_HARNESS_RS,
    hazards=(
        shared_rust_hazards.HazardSpec(
            name="SkipReadByte",
            expected_prop="C1_InboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        self.outputs.push_back(Output::Delivered(Delivered {
            connection,
            offset: flight.off,
            bytes: chunk,
        }));""",
                    new="        let _ = chunk;",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="DuplicateConsume",
            expected_prop="C1_InboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        let chunk = take_prefix(&mut entry.1.rx_buf, consumed);
        entry.1.rx_off = flight.off + consumed;""",
                    new="""        let chunk = clone_bytes(vstd::slice::slice_subrange(entry.1.rx_buf.as_slice(), 0, consumed));""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="SkipWriteByte",
            expected_prop="C2_OutboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        self.outputs.push_back(Output::Flushed {
            connection,
            offset,
            bytes: chunk,
        });""",
                    new="        let _ = (offset, chunk);",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="DuplicateWrite",
            expected_prop="C2_OutboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        let chunk = take_prefix(&mut entry.1.tx_buf, count);
        entry.1.tx_off = offset + count;""",
                    new="""        let chunk = clone_bytes(vstd::slice::slice_subrange(entry.1.tx_buf.as_slice(), 0, count));""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="SilentWriteDrop",
            expected_prop="C2_OutboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        // C2: never silently drop unwritten outbound bytes; close and evict the connection instead.
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let ghost old_del = self.ghost_rx_delivered@[connection];
        let ghost old_wr = self.ghost_tx_written@[connection];
        let (_, _old_rec) = conn_remove_at(&mut self.connections, c_idx);
        let ghost closed_hist = GhostClosedRecord {
            rx_buf: old_del + _old_rec.rx_buf@,
            rx_off: _old_rec.rx_off,
            tx_buf: old_wr + _old_rec.tx_buf@,
            tx_off: _old_rec.tx_off,
        };
        range_insert(&mut self.closed_ranges, connection);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.remove(connection));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.remove(connection));
        self.ghost_closed = Ghost(self.ghost_closed@.insert(connection, closed_hist));
        flight_remove(&mut self.accept_flight, connection);
        self.outputs.push_back(Output::Close(Close { connection }));""",
                    new="""        // C2: mutated (SilentWriteDrop) — silently drop pending tx_buf and advance tx_off instead of closing.
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        let dropped = entry.1.tx_buf.len();
        entry.1.tx_buf.clear();
        entry.1.tx_off = entry.1.tx_off + dropped;
        self.connections.set(c_idx, entry);
        let _ = connection;""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="DropConnOnExec",
            expected_prop="C3_Survival",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        // C3: preserve every listener, connection, rx_buf/rx_off, and tx_buf/tx_off verbatim.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);""",
                    new="""        // C3: mutated (DropConnOnExec) — evict open connections on daemon exec.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);
        while !self.connections.is_empty() {
            let (cid, _) = self.connections.remove(0);
            range_insert(&mut self.closed_ranges, cid);
        }""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="DropBufOnExec",
            expected_prop="C3_Survival|C1_InboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        // C3: preserve every listener, connection, rx_buf/rx_off, and tx_buf/tx_off verbatim.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);""",
                    new="""        // C3: mutated (DropBufOnExec) — drop rx_buf on daemon exec.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);
        let mut i: usize = 0;
        while i < self.connections.len() {
            self.connections[i].1.rx_buf.clear();
            self.connections[i].1.rx_off = 0;
            i += 1;
        }""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="ResetTxOffOnExec",
            expected_prop="C3_Survival|C2_OutboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        // C3: preserve every listener, connection, rx_buf/rx_off, and tx_buf/tx_off verbatim.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);""",
                    new="""        // C3: mutated (ResetTxOffOnExec) — reset tx_off on daemon exec.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);
        let mut i: usize = 0;
        while i < self.connections.len() {
            self.connections[i].1.tx_off = 0;
            i += 1;
        }""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="DropBufOnLoss",
            expected_prop="C3_Survival|C1_InboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        // C3: drop all engine in-flight accept state, preserve every daemon-held buffer and offset.
        self.engine_alive = false;
        self.loss_count = self.loss_count.saturating_add(1);
        self.accept_flight.clear();""",
                    new="""        // C3: mutated (DropBufOnLoss) — drop rx_buf on engine loss.
        self.engine_alive = false;
        self.loss_count = self.loss_count.saturating_add(1);
        self.accept_flight.clear();
        let mut i: usize = 0;
        while i < self.connections.len() {
            self.connections[i].1.rx_buf.clear();
            self.connections[i].1.rx_off = 0;
            i += 1;
        }""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="ResetRxOffOnLoss",
            expected_prop="C3_Survival|C1_InboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        // C3: drop all engine in-flight accept state, preserve every daemon-held buffer and offset.
        self.engine_alive = false;
        self.loss_count = self.loss_count.saturating_add(1);
        self.accept_flight.clear();""",
                    new="""        // C3: mutated (ResetRxOffOnLoss) — reset rx_off on engine loss.
        self.engine_alive = false;
        self.loss_count = self.loss_count.saturating_add(1);
        self.accept_flight.clear();
        let mut i: usize = 0;
        while i < self.connections.len() {
            self.connections[i].1.rx_off = 0;
            i += 1;
        }""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="StaleAcceptCommit",
            expected_prop="C1_InboundOrder",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        if generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        let Ok(f_idx) = flight_search(&self.accept_flight, connection) else {""",
                    new="""        if false && generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        let Ok(f_idx) = flight_search(&self.accept_flight, connection) else {""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="ResendPeeked",
            expected_prop="C5_PeekedPrefix",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        let bytes = clone_bytes(vstd::slice::slice_subrange(
            self.connections[idx].1.rx_buf.as_slice(),
            peek_off,
            len,
        ));""",
                    new="""        let bytes = clone_bytes(vstd::slice::slice_subrange(
            self.connections[idx].1.rx_buf.as_slice(),
            0,
            len,
        ));""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="EmptyPeek",
            expected_prop="C5_NewBytes",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        if len <= peek_off {""",
                    new="""        if len < peek_off {""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="KeepPeekOffOnCommit",
            expected_prop="C5_PeekedPrefix",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        flight_remove(&mut self.accept_flight, connection);
        let ghost old_rec = self.connections@[c_idx as int].1;""",
                    new="""        flight_upsert(&mut self.accept_flight, connection, AcceptFlight {
            generation: flight.generation,
            off: flight.off,
            peek_off: flight.len,
            len: flight.len,
        });
        let ghost old_rec = self.connections@[c_idx as int].1;""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="KeepPeekOffOnLoss",
            expected_prop="C5_PeekedPrefix",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        self.accept_flight.clear();
        self.outputs.push_back(Output::EngineLost {""",
                    new="""        let mut i: usize = 0;
        while i < self.accept_flight.len() {
            if self.accept_flight[i].1.peek_off < self.accept_flight[i].1.len {
                self.accept_flight.remove(i);
            } else {
                i += 1;
            }
        }
        self.outputs.push_back(Output::EngineLost {""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="ExecWhileDialing",
            expected_prop="C4_HandoverHoldsTaken",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections.rs",
                    old="""        if self.intake_open || self.taking != 0 || self.dialing != 0 {""",
                    new="""        if self.intake_open || self.taking != 0 {""",
                ),
            ),
        ),
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Rust-side hazard checks for evoserve_core::connections."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_rust_hazards.find_compatible_verus_deps(args.deps_dir)
    return shared_rust_hazards.run_model(
        CONNECTIONS_MODEL, deps_tuple, args.workers
    )


if __name__ == "__main__":
    raise SystemExit(main())
