#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard verification runner for `BufferPool` (`core/src/buffer_pool/`).

Covers the 12 hazards listed in `tools/verification/buffer-pool/scripts/suite.sh`:
  - H1  (`TaskIsolation`): Detach prematurely drops in-flight import write blocks
  - H3  (`CopyIsolation`): Failed copy Finish settles without waiting for stamps
  - H4  (`Exactness`): Store reports Stored before any host copy has run
  - H5  (`CopyIsolation|FreeUnheld`): Detach drops in-flight worker copies while running
  - H6  (`TaskFinality`): Tier task deadline never fires in `tick()`
  - H7  (`WriteIsolation|ReadIsolation`): Owner lookup ignores session/client ownership
  - H8  (`WriteIsolation|ReadIsolation`): Release/Detach gives blocks up before stamp reached
  - H10 (`WriteIsolation|SharedUnwritten`): Commit publishes shared block before stamp reached
  - H11 (`Exactness`): Evict claims key evicted while leaving it cached
  - H12 (`NoLeak`): Evicted block leaves cache without giving its page back to the allocator
  - H13 (`CopyFinality`): Worker copy give-up (`Finish { ok: false }`) is refused
  - H14 (`ReadIsolation`): Replicate hands pages to reader before crossing copies to its memory

The harness drives the pool as a Storage Server does: a KV class of one page a block in each
session's arena, `Grow` for a step's blocks, and an allocator that answers every question with
the lowest free pages of the arena and takes freed pages back.

Every hazard applies a surgical 1-guard mutation to a temporary copy of shipped
`core/src/buffer_pool/*.rs` (verified verbatim against shipped source;
workspace files are NEVER touched). Compiles ONLY `(collections, handles, fault,
key, sha256, storage, machine, buffer_pool)` via `rustc --edition=2024 -C panic=abort`
(WITHOUT `--cfg feature="serde"`) against cached `vstd`/`verus_builtin`/
`verus_builtin_macros` rlibs, reusing `tools/verification/rust_hazards.py`.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
sys.path = [str(VERIF_DIR)] + [
    p for p in sys.path if Path(p or ".").resolve() != HERE
]

import hazards_lib as shared_hazards  # noqa: E402

BUFFER_POOL_HARNESS_RS = (HERE / "harness.rs").read_text()

BUFFER_POOL_MODEL = shared_hazards.ModelSpec(
    name="buffer-pool",
    roots=("buffer_pool",),
    harness_rs=BUFFER_POOL_HARNESS_RS,
    hazards=(
        shared_hazards.HazardSpec(
            name="H1",
            expected_prop="TaskIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/owners.rs",
                    old="            self.disown_block(writes[wi]);\n            wi = wi + 1;",
                    new="            self.disown_block(writes[wi]);\n            self.reclaim(writes[wi]);\n            wi = wi + 1;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H3",
            expected_prop="CopyIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="        self.defer(\n            queue.0,\n            after,\n            Deferred::Finish {",
                    new="        self.defer(\n            queue.0,\n            if ok { after } else { Vec::new() },\n            Deferred::Finish {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H4",
            expected_prop="Exactness",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="""        self.hold_copies((queue, id), copies);
        Ok(Some(Completion::Copy {
            group,
            keys: stated,
            from,
            to,
            encodings: None,
            parts: written,
        }))""",
                    new="""        self.hold_copies((queue, id), copies);
        Ok(Some(Completion::Stored { keys: stated }))""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H5",
            expected_prop="CopyIsolation|FreeUnheld",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/owners.rs",
                    old="""        self.orphan(queue.0, owner);
        let ghost pre_rem_gh = self._ghost_held@;""",
                    new="""        self.orphan(queue.0, owner);
        let mut drop_tasks: Vec<(QueueId, crate::storage::RequestId)> = Vec::new();
        for (&task, list) in self.workload.copies.iter() {
            if task.0.0 == queue.0
                && list.iter().any(|c| matches!(c.to, Target::Owner { owner: t, .. } if t.0 == owner.0))
            {
                drop_tasks.push(task);
            }
        }
        for task in drop_tasks {
            if let Some(list) = self.copies_remove(task) {
                for cp in list {
                    self.drop_copy(queue.0, cp);
                }
            }
        }
        let ghost pre_rem_gh = self._ghost_held@;""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H6",
            expected_prop="TaskFinality",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/tasks.rs",
                    old="""                        if t <= now {
                            due.push((t, (task.0, task.1.0)));
                        }""",
                    new="""                        if false && t <= now {
                            due.push((t, (task.0, task.1.0)));
                        }""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H7",
            expected_prop="WriteIsolation|ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/workload.rs",
                    old="        self.owners.find(&(client, owner))",
                    new="        let _ = client;\n        (0..self.owners.len()).find(|&i| self.owners.key_at(i).1.0 == owner.0)",
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/owners.rs",
                    old="        let res = self.workload.owners.remove(&(client, owner));",
                    new="        let _ = client;\n        let res = self.workload.owners_find(client, owner).and_then(|i| { let k = *self.workload.owners.key_at(i); self.workload.owners.remove(&k) });",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H8",
            expected_prop="WriteIsolation|ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/owners.rs",
                    old="""            if let Some(gidx) = self.workload.groups_find(client, group) {
                if self.workload.groups.val_at(gidx).completed < stamp {""",
                    new="""            if let Some(gidx) = self.workload.groups_find(client, group) {
                if false && self.workload.groups.val_at(gidx).completed < stamp {""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H10",
            expected_prop="WriteIsolation|SharedUnwritten",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/workload.rs",
                    old="                        self.defer(queue.0, after, commit);",
                    new="                        self.defer(queue.0, Vec::new(), commit);",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H11",
            expected_prop="Exactness",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/maintenance.rs",
                    old="            if self.evict_in(key, regions[ri]) {",
                    new="            if true { let _ = regions[ri];",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H12",
            expected_prop="NoLeak",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/cache.rs",
                    old="        self.set_block_cached(left, None);\n        self.reclaim(left);",
                    new="        self.set_block_cached(left, None);\n        let _ = left;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H13",
            expected_prop="CopyFinality",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="        if !run_by_worker || waits {",
                    new="        if !run_by_worker || waits || !ok {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H14",
            expected_prop="ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/tasks.rs",
                    old="        if targets.is_empty() {",
                    new="        if true || targets.is_empty() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="StaleCarriedAfterLease",
            expected_prop="NoStaleCarryReuse",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="                            if (prev.0 != lessee.0 || prev.1 != lessee.1) && self.topology.sessions_find(prev.0).is_some() {",
                    new="                            if false && (prev.0 != lessee.0 || prev.1 != lessee.1) && self.topology.sessions_find(prev.0).is_some() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="UncappedSharedResizePastPeerMapped",
            expected_prop="ActiveWriterCapExact",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="""            let mut eff_wanted = match peer_cap {
                Some(cap) if cap < wanted => cap,
                _ => wanted,
            };""",
                    new="""            let _ = peer_cap;
            let mut eff_wanted = wanted;""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DeadlockedDrainedLenderCap",
            expected_prop="DrainedLenderUnblocksSuccessor",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="""        if peer_epoch < caller_epoch
            && self.session_has_lend(peer)
            && !self.session_has_unlent_owner(peer)""",
                    new="""        if false
            && peer_epoch < caller_epoch
            && self.session_has_lend(peer)
            && !self.session_has_unlent_owner(peer)""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="ReclaimBelowReach",
            expected_prop="TailReclaimSafe",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/state.rs",
                    old="""    if target_bytes >= running_reach_bytes {
        target_bytes
    } else {
        running_reach_bytes
    }""",
                    new="""    let _ = running_reach_bytes;
    target_bytes""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="ReclaimRwBeforeRoUnpinned",
            expected_prop="TailReclaimSafe",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/state.rs",
                    old="""    let a_ro = a.retained && a.releasable_bytes > 0;
    let b_ro = b.retained && b.releasable_bytes > 0;
    if a_ro != b_ro {
        a_ro""",
                    new="""    let a_ro = a.retained && a.releasable_bytes > 0;
    let b_ro = b.retained && b.releasable_bytes > 0;
    if a_ro != b_ro {
        !a_ro""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DeadlockedWriteArenaBound",
            expected_prop="TailReclaimSafe",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/state.rs",
                    old="""    retained
        || (!has_retained_releasable
            && (running_reach_bytes == 0 || target_bytes > running_reach_bytes))""",
                    new="""    let _ = (retained, has_retained_releasable, running_reach_bytes, target_bytes);
    true""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="UpcallBeforeResized",
            expected_prop="ResizeBeforeUpcall",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/machine.rs",
                    old="        if let Some((queue, id, completion)) = self.next_completion() {\n"
                    "            return Some(Output::Completion {\n"
                    "                queue,\n"
                    "                id,\n"
                    "                completion,\n"
                    "            });\n"
                    "        }",
                    new="        if let Some(asked) = self.outbox.asked.pop_front() {\n"
                    "            return Some(asked);\n"
                    "        }\n"
                    "        if let Some((queue, id, completion)) = self.next_completion() {\n"
                    "            return Some(Output::Completion {\n"
                    "                queue,\n"
                    "                id,\n"
                    "                completion,\n"
                    "            });\n"
                    "        }",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="CrossSessionDedupLeak",
            expected_prop="SessionScopedImportDedup",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/handoffs.rs",
                    old="        let res = self.imported_sources.find(key);",
                    new="        let res = (0..self.imported_sources.len()).find(|&i| {\n"
                    "            let k = self.imported_sources.key_at(i);\n"
                    "            k.group == key.group\n"
                    "                && k.class == key.class\n"
                    "                && k.source_client == key.source_client\n"
                    "                && k.source_uid == key.source_uid\n"
                    "        });",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="UnfinishedImportDedup",
            expected_prop="CompletedOnly",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/lends.rs",
                    old="        if !ok {\n            return Some(Completion::Failed);\n        }",
                    new="        if false && !ok {\n            return Some(Completion::Failed);\n        }",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="LeakedImportDedupOnClose",
            expected_prop="NoLeakOnClose",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="        self.clear_imported_for_client(client);",
                    new="        let _ = client;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DualMutableQuotaIgnored",
            expected_prop="DualMutableUnsegmented",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="        let end = if medium_eq(stated.tier, Medium::Host) || grant_full {",
                    new="        let end = if medium_eq(stated.tier, Medium::Host) {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="ForeignDualMutablePin",
            expected_prop="DualMutablePrivate",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/cache.rs",
                    old="                && !self.block_in_foreign_dual_mutable(client, bid)",
                    new="                && true",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="StaleDualMutableTakeover",
            expected_prop="DualMutableTakeoverPurge",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="        if prev_client != queue.0 {\n"
                    "            self.purge_dual_mutable_on_takeover(ledger, arena_ids.as_slice());\n"
                    "        }",
                    new="        let _ = (prev_client, &arena_ids);",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="HardFaultWipesRetainedImmutable",
            expected_prop="HardFaultPreservesRetainedImmutable",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="                if contains_u8(retained_ro.as_slice(), region) {",
                    new="                if false && contains_u8(retained_ro.as_slice(), region) {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="HardFaultOrphanedImmutableNotRetired",
            expected_prop="HardFaultPreservesRetainedImmutable",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="        if by_epoch.is_none() {",
                    new="        if false && by_epoch.is_none() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DualMutableSameRegionAdmit",
            expected_prop="DualMutableRegionPrivate",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="                if Self::is_open_dual_mutable(open, stated) {\n"
                    "                    if held.is_some() {",
                    new="                if Self::is_open_dual_mutable(open, stated) {\n"
                    "                    if false && held.is_some() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DualMutableSharedLedger",
            expected_prop="DualMutableLedgerIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="                    if Self::is_open_dual_mutable(open, stated_idx) {\n"
                    "                        private_rw.push(entry);\n"
                    "                    } else {",
                    new="                    if false && Self::is_open_dual_mutable(open, stated_idx) {\n"
                    "                        private_rw.push(entry);\n"
                    "                    } else {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DualMutablePublishedEvictedOnRwClose",
            expected_prop="DualMutablePublishedSurvivesRwClose",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/maintenance.rs",
                    old="                                self.block_has_page_in(id, region as u32)\n"
                    "                                    || (blk_region == region\n"
                    "                                        && !self.block_published_elsewhere(id, region as u32))",
                    new="                                self.block_has_page_in(id, region as u32)\n"
                    "                                    || blk_region == region",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DuplicateCrossLedgerPublishOrphansRo",
            expected_prop="DualArenaCrossLedgerNoOrphan",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="                            if self.refresh_unpublished_after_compaction(\n"
                    "                                bid,\n"
                    "                                dst as u32,\n"
                    "                                &moved_indices,\n"
                    "                                q,\n"
                    "                            ) {\n"
                    "                                refreshed_in_place = true;\n"
                    "                            } else {\n"
                    "                                self.remove_unpublished_for_block_pages(bid, dst as u32, num_pages);\n"
                    "                            }",
                    new="                            let _ = (bid, dst, &moved_indices, q, num_pages);",
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="                    if self.paging.ledgers.val_at(ro_lidx).has_external_publish_for_page(src) {",
                    new="                    if false && self.paging.ledgers.val_at(ro_lidx).has_external_publish_for_page(src) {",
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="            self.cancel_external_publish_in(ro_ledger, from);",
                    new="            let _ = (ro_ledger, from);",
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="                if let Location::Page(q) = to {\n"
                    "                    let mut rel: Vec<Page> = Vec::new();\n"
                    "                    rel.push(q);\n"
                    "                    let _ = self.ledger_take(\n"
                    "                        ro_ledger,\n"
                    "                        arena::Input::Release { block: set, pages: rel, after: Vec::new() },\n"
                    "                    );\n"
                    "                }",
                    new="                let _ = (ro_ledger, set, to);",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="RetryUnpublishedRacesRwCompaction",
            expected_prop="DualArenaPublishCompactionExclusion",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="                    if rw_moving {",
                    new="                    if false && rw_moving {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="LoadSkipsDualPublish",
            expected_prop="HostLoadRelocatesToImmutable",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="                if key.is_some()\n"
                    "                    && !cp.fill\n"
                    "                    && matches!(held, Held::Shared(_))\n"
                    "                    && self.topology.made_by(client).is_none()\n"
                    "                {",
                    new="                if false\n"
                    "                    && key.is_some()\n"
                    "                    && !cp.fill\n"
                    "                    && matches!(held, Held::Shared(_))\n"
                    "                    && self.topology.made_by(client).is_none()\n"
                    "                {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="StrandedUnheldImportedOnShortage",
            expected_prop="ShortageReclaimsUnheldImported",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/pages.rs",
                    old="            self.evict_client_imported_in_region(s_client, s_region);",
                    new="            let _ = (s_client, s_region);",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="DualMutableSkippedByOwners",
            expected_prop="MinimalCopyDualArenaPartition",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/lends.rs",
                    old="                        let needs_copy = committed\n"
                    "                            && !self.block_readable_in_place(\n"
                    "                                client,\n"
                    "                                in_place.as_slice(),\n"
                    "                                c as u8,\n"
                    "                                held,\n"
                    "                            );",
                    new="                        let needs_copy = committed && in_place.is_empty();",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="CrossReprCommitRefusesImported",
            expected_prop="CrossReprPrefixCommitToCache",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/lends.rs",
                    old="        let bid = match table_get(self.workload.owners.val_at(oidx).tables[class as usize].as_slice(), at) {\n"
                    "            Some(Held::Private(_)) => return Ok(None),\n"
                    "            Some(Held::Shared(id)) => id,\n"
                    "            None => return Err(Cause::Position),\n"
                    "        };",
                    new="        let bid = match table_get(self.workload.owners.val_at(oidx).tables[class as usize].as_slice(), at) {\n"
                    "            Some(Held::Private(_)) => return Ok(None),\n"
                    "            Some(Held::Shared(_)) => return Err(Cause::Position),\n"
                    "            None => return Err(Cause::Position),\n"
                    "        };",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="SnapshotDuringPendingMaintenance",
            expected_prop="SnapshotRequiresQuiescentMaintenance",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/image.rs",
                    old="        if self.has_pending_maintenance() {",
                    new="        if false && self.has_pending_maintenance() {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="CloseLeavesStaleMaintenance",
            expected_prop="CloseDropsClientMaintenance",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/sessions.rs",
                    old="        self.maintenance_remove_client(client);",
                    new="        let _ = client;",
                ),
            ),
        ),
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Rust-side hazard checks for BufferPool."
    )
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    return shared_hazards.run_model(BUFFER_POOL_MODEL, deps_tuple, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
