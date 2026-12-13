//! Transfer Server task and handover specification (`DeviceStorage.tla` `Submit`, `StartChunk`,
//! `EndChunk`, `TsReport`, `Handover`).
//!
//! The Transfer Server's process liveness (`ts.{up, conn, alive}`) and copy-task table (`tasks`)
//! live in `backends/storage-server/src/{server/transfers.rs, transfer/threads.rs}`, not inside the
//! `DeviceStorage` ledger machine. Keeping them in this dedicated specification module preserves
//! the full `DeviceStorage.tla` S3/S4/S6/Handover proofs and Verus `SPEC_HAZARDS` without forcing
//! `DeviceStorage::spec_view()` or `image_state()` to fabricate Transfer Server process or task
//! state.

use vstd::prelude::*;

use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// Transfer Server task lifecycle matching `task[t].st` in `DeviceStorage.tla`.
pub enum SpecTaskState {
    Free,
    Run,
    Lost,
    Done,
    Orphan,
}

/// Transfer Server task record matching `task[t]` in `DeviceStorage.tla`.
pub ghost struct SpecTask {
    pub st: SpecTaskState,
    pub owner_proc: Option<ProcId>,
    pub owner_head: Option<HeadId>,
    pub prio: nat,
    pub regions: Set<(TensorKey, LocationId)>,
    pub cancel: bool,
    pub deadline: bool,
    pub left: nat,
    pub inflight: bool,
    pub reaped: bool,
}

/// Transfer Server process record matching `ts` in `DeviceStorage.tla`.
pub ghost struct SpecTs {
    pub up: bool,
    pub conn: bool,
    pub alive: bool,
    pub res: Map<(LocationId, ItemId), nat>,
}

/// Joint specification state composing the ledger (`DeviceStorageSpec`) with the Transfer Server's
/// external process lifecycle and copy-task table (`ts`, `tasks`).
pub ghost struct SpecTransfer {
    pub storage: DeviceStorageSpec,
    pub ts: SpecTs,
    pub tasks: Map<u64, SpecTask>,
}

impl SpecTransfer {
    /// `Copying(t)` in `DeviceStorage.tla`.
    pub open spec fn task_copying(self, t: u64) -> bool {
        self.tasks.contains_key(t)
            && (self.tasks[t].st == SpecTaskState::Run
                || (self.tasks[t].st == SpecTaskState::Lost && !self.tasks[t].reaped))
    }

    /// `Queued(t)` in `DeviceStorage.tla`.
    pub open spec fn task_queued(self, t: u64) -> bool {
        self.task_copying(t) && !self.tasks[t].cancel && self.tasks[t].left > 0
    }

    /// S4 Task end (`TaskEnd` in `StorageSafety.tla`).
    pub open spec fn task_end(self) -> bool {
        forall|t: u64|
            #[trigger] self.tasks.contains_key(t) && self.tasks[t].st == SpecTaskState::Done
                ==> !self.tasks[t].inflight
    }

    /// S3 Transfer Server reservation liveness (`ReservedLive` in `StorageSafety.tla`).
    pub open spec fn ts_reserved_live(self) -> bool {
        forall|slot: (LocationId, ItemId)|
            #[trigger] self.ts.res.contains_key(slot) && self.ts.res[slot] > 0 ==> self.ts.conn
    }

    /// `TaskInv` in `StorageInductive.tla`.
    pub open spec fn task_inv(self) -> bool {
        &&& (!self.ts.up ==> !self.ts.alive)
        &&& (!self.ts.alive ==> forall|t: u64| #[trigger] self.tasks.contains_key(t) ==> !self.tasks[t].inflight)
        &&& forall|t: u64| #[trigger] self.tasks.contains_key(t) ==> {
            let tk = self.tasks[t];
            &&& (tk.st == SpecTaskState::Run ==> !tk.reaped)
            &&& ((tk.st == SpecTaskState::Free || tk.st == SpecTaskState::Done
                || tk.st == SpecTaskState::Orphan || tk.reaped) ==> !tk.inflight)
            &&& (tk.inflight ==> tk.left > 0)
        }
    }

    /// Inductive invariant of the joint ledger + Transfer Server state.
    pub open spec fn inv(self) -> bool {
        &&& self.storage.spec_inv()
        &&& self.ts.res == self.storage.ts_res
        &&& self.task_inv()
        &&& self.ts_reserved_live()
    }
}

/// S2 Task submission scoping (`ScopedStep` task clause in `StorageSafety.tla`).
pub open spec fn spec_transfer_scoped_step(pre: SpecTransfer, post: SpecTransfer) -> bool {
    forall|t: u64|
        post.tasks.contains_key(t)
        && (!pre.tasks.contains_key(t) || pre.tasks[t].st == SpecTaskState::Free)
        && post.tasks[t].st == SpecTaskState::Run
            ==> match post.tasks[t].owner_proc {
                Some(p) => pre.storage.is_current(p),
                None => true,
            }
}

/// S3 `HandsOver` in `StorageSafety.tla`: handover preserves all carried ledger state.
pub open spec fn spec_transfer_hands_over_step(pre: SpecTransfer, post: SpecTransfer) -> bool {
    spec_handover(pre, post) ==> same_carried(pre.storage, post.storage)
}

/// S6 `PriorityStep` in `StorageSafety.tla`: only a highest-priority queued task starts a chunk.
pub open spec fn spec_priority_order_step(pre: SpecTransfer, post: SpecTransfer) -> bool {
    forall|t: u64|
        post.tasks.contains_key(t)
        && !(pre.tasks.contains_key(t) && pre.tasks[t].inflight)
        && post.tasks[t].inflight ==>
            forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[t].prio
}

/// `Submit` task action (`DeviceStorage.tla` `Submit`) for S2/S4/S6 specification coverage.
pub open spec fn spec_submit_task(
    pre: SpecTransfer,
    post: SpecTransfer,
    task_id: u64,
    owner_proc: Option<ProcId>,
    owner_head: Option<HeadId>,
    regions: Set<(TensorKey, LocationId)>,
    prio: nat,
    deadline: bool,
    chunks: nat,
) -> bool {
    &&& pre.ts.conn
    &&& (!pre.tasks.contains_key(task_id) || pre.tasks[task_id].st == SpecTaskState::Free)
    &&& match (owner_proc, owner_head) {
        (Some(p), None) => pre.storage.is_connected(p) && pre.storage.is_current(p),
        (None, Some(h)) => pre.storage.heads.contains_key(h) && pre.storage.heads[h].1,
        _ => false,
    }
    &&& post.storage == pre.storage
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask {
            st: SpecTaskState::Run,
            owner_proc,
            owner_head,
            prio,
            regions,
            cancel: false,
            deadline,
            left: chunks,
            inflight: false,
            reaped: false,
        },
    )
}

/// `StartChunk(t)` (`DeviceStorage.tla`) enforcing S6 `PriorityOrder`.
pub open spec fn spec_start_chunk(
    pre: SpecTransfer,
    post: SpecTransfer,
    task_id: u64,
) -> bool {
    &&& pre.ts.alive
    &&& pre.task_queued(task_id)
    &&& !pre.tasks[task_id].inflight
    &&& forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[task_id].prio
    &&& post.storage == pre.storage
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask { inflight: true, ..pre.tasks[task_id] },
    )
}

/// `EndChunk(t)` (`DeviceStorage.tla`).
pub open spec fn spec_end_chunk(
    pre: SpecTransfer,
    post: SpecTransfer,
    task_id: u64,
) -> bool {
    &&& pre.ts.alive
    &&& pre.tasks.contains_key(task_id)
    &&& pre.tasks[task_id].inflight
    &&& post.storage == pre.storage
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask {
            inflight: false,
            left: (pre.tasks[task_id].left - 1) as nat,
            ..pre.tasks[task_id]
        },
    )
}

/// `TsReport(t)` (`DeviceStorage.tla`) enforcing S4 `TaskEnd`.
pub open spec fn spec_ts_report(
    pre: SpecTransfer,
    post: SpecTransfer,
    task_id: u64,
) -> bool {
    &&& pre.ts.conn && pre.ts.alive
    &&& pre.tasks.contains_key(task_id)
    &&& pre.tasks[task_id].st == SpecTaskState::Run
    &&& !pre.tasks[task_id].inflight
    &&& post.storage == pre.storage
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask { st: SpecTaskState::Done, ..pre.tasks[task_id] },
    )
}

/// `Handover` (`DeviceStorage.tla`) enforcing S3 `HandsOver`, `ReservedLive`, and `TaskFinality`.
pub open spec fn spec_handover(
    pre: SpecTransfer,
    post: SpecTransfer,
) -> bool {
    &&& forall|p: ProcId| #[trigger] pre.storage.procs.contains_key(p) ==> pre.storage.procs[p].shoot != RevocationState::Killing
    &&& forall|t: u64| #[trigger] pre.tasks.contains_key(t) ==>
        (pre.tasks[t].st == SpecTaskState::Free || pre.tasks[t].st == SpecTaskState::Done)
    &&& spec_ts_reset(pre.storage, post.storage)
    &&& post.ts == SpecTs { up: false, conn: false, alive: false, res: Map::empty() }
    &&& post.tasks == pre.tasks
}

/// Inductive step preservation for all Transfer Server task and handover actions, enforcing S2
/// (`Scoped`), S3 (`HandsOver` / `ReservedLive`), S4 (`TaskEnd`), S6 (`PriorityOrder`), and
/// `TaskFinality`.
pub proof fn lemma_transfer_step_preserves(
    pre: SpecTransfer,
    post: SpecTransfer,
)
    requires
        pre.inv(),
        (exists|t: u64, op: Option<ProcId>, oh: Option<HeadId>, reg: Set<(TensorKey, LocationId)>, pr: nat, dl: bool, ch: nat|
            spec_submit_task(pre, post, t, op, oh, reg, pr, dl, ch))
        || (exists|t: u64| spec_start_chunk(pre, post, t))
        || (exists|t: u64| spec_end_chunk(pre, post, t))
        || (exists|t: u64| spec_ts_report(pre, post, t))
        || spec_handover(pre, post),
    ensures
        post.inv(),
        post.task_end(),
        spec_transfer_scoped_step(pre, post),
        spec_transfer_hands_over_step(pre, post),
        spec_priority_order_step(pre, post),
{
    if spec_handover(pre, post) {
        lemma_step_ts_reserve_or_reset_preserves(pre.storage, post.storage);
    }
    assert(post.task_inv());
    assert(post.ts_reserved_live());
    assert(post.task_end());
}

} // verus!
