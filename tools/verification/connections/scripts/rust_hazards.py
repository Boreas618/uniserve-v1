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

import hazards_lib as shared_rust_hazards  # noqa: E402

CONNECTIONS_HARNESS_RS = (HERE / "harness.rs").read_text()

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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
                    old="""        // C2: never silently drop unwritten outbound bytes; close and evict the connection instead.
        self.close_open_at(c_idx, connection);""",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
                    old="""        if generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        let Ok(f_idx) = entries_search(&self.accept_flight, connection) else {""",
                    new="""        if false && generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = entries_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        let Ok(f_idx) = entries_search(&self.accept_flight, connection) else {""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="ResendPeeked",
            expected_prop="C5_PeekedPrefix",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
                    old="""        let _ = entries_remove_at(&mut self.accept_flight, f_idx);
        let ghost old_rec = self.connections@[c_idx as int].1;""",
                    new="""        self.accept_flight.set(f_idx, (connection, AcceptFlight {
            generation: flight.generation,
            off: flight.off,
            peek_off: flight.len,
            len: flight.len,
        }));
        let ghost old_rec = self.connections@[c_idx as int].1;""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="KeepPeekOffOnLoss",
            expected_prop="C5_PeekedPrefix",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections/handlers.rs",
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
                    rel_path="core/src/connections/handlers.rs",
                    old="""        if self.intake_open || self.taking != 0 || self.dialing != 0 {""",
                    new="""        if self.intake_open || self.taking != 0 {""",
                ),
            ),
        ),
        shared_rust_hazards.HazardSpec(
            name="ExecWhileAcceptInFlight",
            expected_prop="C4_HandoverHoldsTaken",
            mutations=(
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections/handlers.rs",
                    old="""        if let Some(cid) = self.find_active_accept_flight() {
            self.fault(ConnectionFault::AcceptAlreadyInFlight(cid));
            return;
        }""",
                    new="""        if false && self.find_active_accept_flight().is_some() {
            return;
        }""",
                ),
                shared_rust_hazards.Mutation(
                    rel_path="core/src/connections/handlers.rs",
                    old="""        self.exec_count = self.exec_count.saturating_add(1);
        self.accept_flight.clear();""",
                    new="""        self.exec_count = self.exec_count.saturating_add(1);""",
                ),
            ),
        ),
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Rust-side hazard checks for hlse_core::connections."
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
