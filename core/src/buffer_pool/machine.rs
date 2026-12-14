//! `Machine` implementation for [`BufferPool`].
//!
//! Every event reaching a buffer pool (a queue-pair request, a group's `completed` word, the
//! monotonic clock, a task progress/end report or the loss of its executor, a session
//! open/close, an update commit/rollback, a segment grant/withdrawal, a hold/borrow lifecycle
//! event, the answer to a revocation) is one variant of [`Input`]. Every action the pool asks its
//! backend to perform (a queue-pair completion, a task start/stop, a handoff span event, the
//! revocation of a borrow whose connection closed, a question to a queue pair's allocator, a move
//! to carry out, places the allocator learns are free, or a synchronous control response) leaves
//! in order via [`Machine::next`]. A revocation is a value only the pool makes ([`Revoke`]), and
//! its answer only consuming it makes ([`Revoked`]); so are the allocator's questions
//! ([`Allocate`], [`Migrate`]) and a move ([`Move`]), whose answer or end only consuming them
//! makes ([`Reply`]).
//!
//! The machine's steps are stated over [`PoolView`], the pool's abstraction: the design model's
//! state ([`BufferPool::spec_view`]) and every output queued and not yet taken.
//! [`BufferPool::spec_step`] is [`spec_take`], the abstract machine's step for one input, over
//! the views before and after it; it constrains the outputs the step produces.

use vstd::prelude::*;

use crate::key::Key;
use crate::machine::Machine;
use crate::storage::{
    Completion, GroupId, HostAttachment, Lender, Open, OwnerId, Page, Request, RequestId, Segment,
};

use super::arena::{Allocate, Migrate, Move};
#[cfg(verus_keep_ghost)]
use super::bridge::{
    spec_kv_conserved, spec_p2_integrity_except_pins, spec_p2_pins_except_validity,
};
use super::pages::Reply;
use super::spec::SpecPoolState;
#[cfg(verus_keep_ghost)]
use super::spec::{spec_p1_isolation, spec_p5_trial_visibility, spec_p9_host_isolation};
use super::{BufferPool, ClientId, LentBlocks, NamedPage, QueueId, Reserved, Revoke, Revoked};
#[cfg(verus_keep_ghost)]
use super::{completions_of_others, seq_extends};

verus! {

/// Handoff span event produced by [`BufferPool`] for its backend to emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanEvent {
    Begin { trace: u64, bytes: u64 },
    End { trace: u64 },
}

/// Every input that reaches [`BufferPool`] as a [`Machine`].
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// Admit a session opening with layout `open`.
    Admit { client: ClientId, open: Open },
    /// Close session `client` and advance closing-region eviction by up to `budget` entries
    /// inline ([`BufferPool::end_budgeted`]; remaining entries drain via [`Input::StepMaintenance`]).
    Close { client: ClientId, budget: usize },
    /// Take one queue-pair request with inline maintenance work bounded by `budget`
    /// ([`BufferPool::take_budgeted`]; remaining entries drain via [`Input::StepMaintenance`]).
    Request {
        queue: QueueId,
        id: RequestId,
        request: Request,
        budget: usize,
    },
    /// Advance queued bounded maintenance work (`List`, shrinking `SetTarget`, batch `Evict`,
    /// `CloseRegion`, `RollBackSweep`, `CommitUpdate`) by up to `budget.max(1)` entries
    /// ([`BufferPool::step_maintenance`]).
    StepMaintenance { budget: usize },
    /// Advance a group's `completed` sequence word.
    Advance {
        client: ClientId,
        group: GroupId,
        completed: u64,
    },
    /// Advance the host monotonic clock (`now` in nanoseconds).
    Tick(u64),
    /// Report one key of an active task completed with `tokens` tokens.
    Done {
        queue: QueueId,
        request: RequestId,
        tokens: u16,
    },
    /// Report an active task finished (`ok` indicates whether every copy succeeded).
    Ended {
        queue: QueueId,
        request: RequestId,
        ok: bool,
    },
    /// Report that the executor of an active task was lost before it reported the task's end
    /// ([`BufferPool::lost`]): the task failed, and holds its blocks until `Ended`.
    Lost { queue: QueueId, request: RequestId },
    /// Publish copies produced by trial epoch `epoch`.
    CommitUpdate(u64),
    /// Roll back trial epoch `epoch` and advance its unshared copy sweep by up to `budget`
    /// entries inline ([`BufferPool::roll_back_budgeted`]; remaining entries drain via
    /// [`Input::StepMaintenance`]).
    RollBack { epoch: u64, budget: usize },
    /// Hold host copies for KV-program holder `holder`.
    Hold { holder: u64, keys: Vec<Key> },
    /// Release all host copies held by `holder`.
    ReleaseHolds(u64),
    /// Grant `region` the run of consecutive segments `segments`, each with its units, the
    /// first from unit `first`: all of them, or none. `by_epoch` is the epoch the grant is made
    /// on behalf of, whose open sessions' mapped caps rise; `None` raises every open session's
    /// ([`BufferPool::grant_segments`]).
    GrantSegments {
        region: u8,
        first: u32,
        segments: Vec<(Segment, u32)>,
        by_epoch: Option<u64>,
    },
    /// Withdraw `segment` from `region` on behalf of epoch `by_epoch`, or of no epoch
    /// ([`BufferPool::withdraw_segment`]).
    WithdrawSegment {
        region: u8,
        segment: Segment,
        by_epoch: Option<u64>,
    },
    /// Borrow lent blocks of `(client, owner)` for peer connection `peer`.
    Borrow {
        peer: u64,
        client: ClientId,
        owner: OwnerId,
    },
    /// Start a single-borrow cross-host streaming follow of running owner `(client, owner)`
    /// for peer connection `peer` ([`BufferPool::borrow_follow`]).
    BorrowFollow {
        peer: u64,
        client: ClientId,
        owner: OwnerId,
    },
    /// Notify a receiver-side remote follow `(queue, request)` that its remote lender committed
    /// the blocks `positions`: `(class, position, positions)`, each block's position in the
    /// lender's table and the request positions one lent block of its class covers
    /// ([`BufferPool::follow_remote_batch`]).
    FollowBatch {
        queue: QueueId,
        request: RequestId,
        positions: Vec<(u8, u32, u32)>,
    },
    /// Notify a receiver-side remote follow `(queue, request)` that its remote lender ended
    /// streaming (lent, detached, closed, or disconnected).
    FollowEnded {
        queue: QueueId,
        request: RequestId,
    },
    /// Return a lend of `(client, owner)`.
    GiveBack { client: ClientId, owner: OwnerId },
    /// Transfer the lend of `(client, owner)`, which lies in host memory as a whole, to the
    /// session `to` that imports it ([`BufferPool::transfer_lend`]).
    TransferLend {
        client: ClientId,
        owner: OwnerId,
        to: ClientId,
    },
    /// The importer returns the lend of `(client, owner)` transferred to it: the transfer ends and
    /// its blocks are released ([`BufferPool::end_transfer`]). A trace's give-back of a lend that
    /// no longer stands is this step ([`BufferPool::return_lend`]).
    ReturnTransfer { client: ClientId, owner: OwnerId },
    /// Peer `peer` returned its borrow of one lend on the connection that holds it.
    ReleaseBorrows {
        peer: u64,
        lend: (ClientId, OwnerId),
    },
    /// The connection of peer `peer` closed: each of its borrows is held by its revocation,
    /// which [`Output::Revoke`] asks for ([`BufferPool::borrower_gone`]).
    BorrowerGone { peer: u64 },
    /// The answer to a revocation the pool asked ([`BufferPool::revoked`]).
    Revoked(Revoked),
    /// An allocator's answer to a question the pool asked, or the end of a move, made by consuming
    /// the token ([`Allocate::answer`], [`Migrate::answer`], [`Move::finished`]).
    Reply(Reply),
    /// Retire host region `region`, which no open session names, advancing eviction by up to
    /// `budget` entries inline ([`BufferPool::retire_region_budgeted`]).
    RetireRegion { region: u8, budget: usize },
    /// Attach a host region to open session `client` ([`BufferPool::attach_host`]).
    AttachHost {
        client: ClientId,
        attach: HostAttachment,
    },
    /// Detach host region `region` from open session `client`, advancing eviction by up to
    /// `budget` entries inline ([`BufferPool::detach_host_budgeted`]).
    DetachHost {
        client: ClientId,
        region: u8,
        budget: usize,
    },
    /// Reserve `units` free units of host region `region` for open session `client`
    /// ([`BufferPool::reserve_host`]).
    ReserveHost {
        client: ClientId,
        region: u8,
        units: u32,
    },
    /// Grow host region `region` of open session `client` by `units` units from its address
    /// range ([`BufferPool::grow_host`]).
    GrowHost {
        client: ClientId,
        region: u8,
        units: u32,
    },
    /// End host reservation `reservation` of session `client` ([`BufferPool::end_reservation`]).
    EndReservation { client: ClientId, reservation: u64 },
    /// Add `[offset, offset + bytes)` to memory space `space`'s free quota
    /// ([`BufferPool::grant`]).
    Grant { space: u8, offset: u64, bytes: u64 },
    /// Remove `[offset, offset + bytes)` from memory space `space`'s free quota
    /// ([`BufferPool::withdraw`]).
    Withdraw { space: u8, offset: u64, bytes: u64 },
    /// Bound tasks started from now on by `transfer_ns` and `put_ns` in nanoseconds
    /// ([`BufferPool::set_deadlines_ns`]).
    SetDeadlines { transfer_ns: u64, put_ns: u64 },
}

/// Every output [`BufferPool`] produces through [`Machine::next`].
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// Queue-pair completion ready to write back.
    Completion {
        queue: QueueId,
        id: RequestId,
        completion: Completion,
    },
    /// Transfer/connector task to start.
    StartTask { queue: QueueId, request: RequestId },
    /// Transfer/connector task to cancel/stop.
    StopTask { queue: QueueId, request: RequestId },
    /// Handoff span observation event.
    Span(SpanEvent),
    /// Result of [`Input::Admit`].
    Admitted(Result<Vec<(u8, u32)>, String>),
    /// Result of [`Input::AttachHost`].
    HostAttached(Result<(u8, u32), String>),
    /// Result of [`Input::DetachHost`].
    HostDetached { retired: bool, unnamed: bool },
    /// Result of [`Input::ReserveHost`].
    HostReserved(Result<Reserved, String>),
    /// Result of [`Input::GrowHost`].
    HostGrown(u32),
    /// Result of [`Input::EndReservation`].
    ReservationEnded(Option<u32>),
    /// Result of [`Input::GrantSegments`] or [`Input::WithdrawSegment`].
    Segment(Result<(), String>),
    /// Places held by [`Input::Hold`].
    Held(Vec<(Key, Page)>),
    /// Blocks borrowed by [`Input::Borrow`].
    Borrowed(Option<LentBlocks>),
    /// Revoke what may still read the blocks of a borrow whose connection closed, then answer
    /// with [`Revoke::revoked`] ([`Input::BorrowerGone`]).
    Revoke(Revoke),
    /// Boolean result of [`Input::Tick`], [`Input::ReleaseHolds`], [`Input::GiveBack`],
    /// [`Input::ReleaseBorrows`], [`Input::Revoked`], or [`Input::RetireRegion`] (whether the region is
    /// retired).
    Changed(bool),
    /// The question `allocate` to the allocator of [`Allocate::owner`], which the backend holds
    /// until its answer ([`Completion::Upcall`] on the queue pair).
    Allocate(Allocate),
    /// The question `migrate` to the allocator of [`Migrate::owner`] ([`Completion::Upcall`]).
    Migrate(Migrate),
    /// A move to carry out, which the backend holds until its end ([`Completion::Move`]).
    Move(Move),
    /// Places the allocator of queue pair `queue` learns are free ([`Completion::Freed`]) because
    /// previously held blocks or pages were released.
    Freed { queue: QueueId, pages: Vec<Page> },
    /// Places of the allocator of queue pair `queue` whose blocks another queue pair's tables
    /// name, which no move may leave (`fixed`), or which may move again (`!fixed`)
    /// ([`Completion::Fixed`]). It reaches the allocator before any question that follows it.
    Fixed { queue: QueueId, pages: Vec<Page>, fixed: bool },
    /// Values a ledger refused of the allocator of queue pair `queue`: offsets and moves that
    /// break its invariants, and answers or ends of nothing it asked
    /// (`hlse_allocator_refusals_total`).
    Refused { queue: QueueId, count: u64 },
    /// The active-writer peer cap on `region` for open session `client` rose or disappeared
    /// (because a peer closed, finished lending every live owner, or granted segments).
    RegionCapLifted {
        client: ClientId,
        region: u8,
        cap_units: Option<u32>,
    },
    /// Receiver-side prompt asking the backend to open a single-borrow cross-host follow stream
    /// to `lender` for follow request `(queue, request)`.
    FollowRemote {
        queue: QueueId,
        request: RequestId,
        lender: Lender,
    },
    /// Receiver-side prompt asking the backend to end and return the single cross-host follow
    /// borrow for `(queue, request)`.
    StopFollowRemote {
        queue: QueueId,
        request: RequestId,
    },
    /// Lender-side streaming update pushing newly committed blocks to peer connection `peer`
    /// under its existing borrow of `(client, owner)`.
    FollowBatch {
        peer: u64,
        client: ClientId,
        owner: OwnerId,
        blocks: Vec<(u8, u32, Vec<NamedPage>)>,
    },
    /// Lender-side streaming end notification telling peer connection `peer` that `(client, owner)`
    /// will commit no more blocks under this follow stream (the borrow remains held until return
    /// or revocation).
    FollowEnded {
        peer: u64,
        client: ClientId,
        owner: OwnerId,
    },
}

/// The abstraction of a [`BufferPool`] that its machine steps are stated over.
///
/// `kv` is the pool in the terms of the design model `KvCore` ([`BufferPool::spec_view`]); the
/// queues are every output produced and not yet taken by [`Machine::next`], each in the order
/// `next` gives it: `next` takes the completions first, then the tasks to start, the tasks to
/// stop, the span events, the allocators' questions, moves, freed places and refusals, and the
/// control responses.
pub ghost struct PoolView {
    pub kv: SpecPoolState,
    /// How many regions the pool numbers.
    pub regions: nat,
    pub completions: Seq<(QueueId, RequestId, Completion)>,
    pub started: Seq<(QueueId, RequestId)>,
    pub stopped: Seq<(QueueId, RequestId)>,
    pub spans: Seq<SpanEvent>,
    pub asked: Seq<Output>,
    pub responses: Seq<Output>,
}

impl BufferPool {
    /// The abstraction function: the pool's [`PoolView`].
    pub open(crate) spec fn view(&self) -> PoolView {
        PoolView {
            kv: self.spec_view(),
            regions: self.num_regions_spec(),
            completions: self.outbox.completions.view(),
            started: self.outbox.started.view(),
            stopped: self.outbox.stopped.view(),
            spans: self.outbox.spans.view(),
            asked: self.outbox.asked.view(),
            responses: self.outbox.responses_out.view(),
        }
    }
}

/// The tasks to start and to stop and the span events queued before a step stay queued, in
/// order, with whatever the step adds after them.
pub open spec fn spec_tasks_kept(pre: PoolView, post: PoolView) -> bool {
    &&& seq_extends(pre.started, post.started)
    &&& seq_extends(pre.stopped, post.stopped)
    &&& seq_extends(pre.spans, post.spans)
    &&& seq_extends(pre.asked, post.asked)
}

/// The step queues one control response, which `answers` describes, after those already queued.
pub open spec fn spec_responds(pre: PoolView, post: PoolView, answers: spec_fn(Output) -> bool) -> bool {
    &&& post.responses.len() == pre.responses.len() + 1
    &&& post.responses.drop_last() == pre.responses
    &&& answers(post.responses.last())
}

/// The step queues revocations alone after the control responses already queued.
pub open spec fn spec_revokes(pre: Seq<Output>, post: Seq<Output>) -> bool {
    &&& seq_extends(pre, post)
    &&& forall|i: int| pre.len() <= i < post.len() ==> #[trigger] post[i] is Revoke
}

/// One step of the abstract machine for `input`, from `pre` to `post`.
///
/// - **Outputs.** A step retracts no output: every completion already queued stays queued in
///   order with any new ones after it, except that closing a session drops its own undelivered
///   completions (its queue pairs are gone); the same holds for the tasks to start and to stop,
///   the span events, and the allocators' questions, moves, freed places and refusals. A control
///   input (`Admit`, `AttachHost`, `DetachHost`, `Tick`, `Hold`, `ReleaseHolds`, `GrantSegments`,
///   `WithdrawSegment`, `Borrow`, `GiveBack`, `ReleaseBorrows`, `Revoked`, `RetireRegion`) queues exactly one
///   control response, of its own kind, after those already queued; `BorrowerGone` queues one
///   revocation for each borrow of the closed connection, and nothing else; every other input
///   queues none.
/// - **Capacity.** After every step the design model's conservation holds of the pool: free and
///   held units lie in their regions and are disjoint, each region's free word counts its free
///   units, its capacity counts its member units, and its free and held units fit in it.
/// - **Isolation and integrity.** After every step the design model's P1 holds of the pool: a
///   free unit has no holder, a private unit has one private holder and is neither cached nor
///   pinned, and no two owners share a slot. So does its P2 apart from the validity of pins: a
///   cached unit belongs to one key, is held, never private, and valid (a device unit in some
///   memory), and every pin names a cached unit of an owner whose group exists.
/// - **Trial visibility.** After every step the design model's P5 holds of the pool: an owner
///   pins a device copy that an epoch on trial made only while its session is that epoch.
/// - **Host isolation.** After every step the design model's P9 holds of the pool: only a lent
///   owner's table names a block in host memory, so no step's kernel reads a swapped-out block.
/// - **Clock and regions.** `Tick(now)` sets the clock to `now`; every other input leaves it.
///   Only `Admit` numbers new regions.
#[verifier::opaque]
pub open spec fn spec_take(pre: PoolView, post: PoolView, input: Input) -> bool {
    &&& spec_kv_conserved(post.kv)
    &&& spec_p1_isolation(post.kv)
    &&& spec_p2_integrity_except_pins(post.kv)
    &&& spec_p2_pins_except_validity(post.kv)
    &&& spec_p5_trial_visibility(post.kv)
    &&& spec_p9_host_isolation(post.kv)
    &&& spec_tasks_kept(pre, post)
    &&& match input {
        Input::Close { client, .. } => seq_extends(
            completions_of_others(pre.completions, client),
            post.completions,
        ),
        _ => seq_extends(pre.completions, post.completions),
    }
    &&& match input {
        Input::Admit { .. } => spec_responds(pre, post, |o: Output| o is Admitted),
        Input::AttachHost { .. } => spec_responds(pre, post, |o: Output| o is HostAttached),
        Input::DetachHost { .. } => spec_responds(pre, post, |o: Output| o is HostDetached),
        Input::ReserveHost { .. } => spec_responds(pre, post, |o: Output| o is HostReserved),
        Input::GrowHost { .. } => spec_responds(pre, post, |o: Output| o is HostGrown),
        Input::EndReservation { .. } => {
            spec_responds(pre, post, |o: Output| o is ReservationEnded)
        }
        Input::Tick(_)
        | Input::ReleaseHolds(_)
        | Input::GiveBack { .. }
        | Input::TransferLend { .. }
        | Input::ReturnTransfer { .. }
        | Input::ReleaseBorrows { .. }
        | Input::Revoked(_)
        | Input::RetireRegion { .. }
        | Input::Withdraw { .. } => spec_responds(pre, post, |o: Output| o is Changed),
        Input::BorrowerGone { .. } => spec_revokes(pre.responses, post.responses),
        Input::Hold { .. } => spec_responds(pre, post, |o: Output| o is Held),
        Input::GrantSegments { .. } | Input::WithdrawSegment { .. } => spec_responds(
            pre,
            post,
            |o: Output| o is Segment,
        ),
        Input::Borrow { .. } | Input::BorrowFollow { .. } => {
            spec_responds(pre, post, |o: Output| o is Borrowed)
        }
        Input::Close { .. }
        | Input::Request { .. }
        | Input::StepMaintenance { .. }
        | Input::Advance { .. }
        | Input::Done { .. }
        | Input::Ended { .. }
        | Input::Lost { .. }
        | Input::CommitUpdate(_)
        | Input::RollBack { .. }
        | Input::FollowBatch { .. }
        | Input::FollowEnded { .. }
        | Input::Reply(_)
        | Input::Grant { .. }
        | Input::SetDeadlines { .. } => post.responses == pre.responses,
    }
    &&& match input {
        Input::Tick(now) => post.kv.now == now && post.regions == pre.regions,
        Input::Admit { .. } | Input::AttachHost { .. } => {
            post.kv.now == pre.kv.now && post.regions >= pre.regions
        }
        _ => post.kv.now == pre.kv.now && post.regions == pre.regions,
    }
}

impl BufferPool {
    /// Queues the control response to the input being taken, after those already queued.
    fn respond(&mut self, response: Output)
        requires
            old(self).inv(),
        ensures
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self).store == old(self).store,
            final(self).workload == old(self).workload,
            final(self).handoffs == old(self).handoffs,
            final(self).paging == old(self).paging,
            final(self).spec_view() == old(self).spec_view(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).outbox.completions.view() == old(self).outbox.completions.view(),
            final(self).outbox.started.view() == old(self).outbox.started.view(),
            final(self).outbox.stopped.view() == old(self).outbox.stopped.view(),
            final(self).outbox.spans.view() == old(self).outbox.spans.view(),
            final(self).outbox.asked.view() == old(self).outbox.asked.view(),
            final(self).outbox.responses_out.view().len() == old(self).outbox.responses_out.view().len() + 1,
            final(self).outbox.responses_out.view().drop_last() == old(self).outbox.responses_out.view(),
            final(self).outbox.responses_out.view().last() == response,
    {
        let ghost queued = self.outbox.responses_out.view();
        self.outbox.responses_out.push_back(response);
        proof {
            assert(self.outbox.responses_out.view().drop_last() =~= queued);
        }
    }

    /// Queues the revocations `asked`, in the order the pool asked them, after the outputs
    /// already queued; nothing else changes.
    fn ask_revocations(&mut self, asked: Vec<Revoke>)
        requires
            old(self).inv(),
        ensures
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self).store == old(self).store,
            final(self).workload == old(self).workload,
            final(self).handoffs == old(self).handoffs,
            final(self).paging == old(self).paging,
            final(self).spec_view() == old(self).spec_view(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).outbox.completions.view() == old(self).outbox.completions.view(),
            final(self).outbox.started.view() == old(self).outbox.started.view(),
            final(self).outbox.stopped.view() == old(self).outbox.stopped.view(),
            final(self).outbox.spans.view() == old(self).outbox.spans.view(),
            final(self).outbox.asked.view() == old(self).outbox.asked.view(),
            spec_revokes(old(self).outbox.responses_out.view(), final(self).outbox.responses_out.view()),
    {
        let mut asked = asked;
        let mut reversed: Vec<Revoke> = Vec::new();
        while asked.len() > 0
            decreases asked@.len(),
        {
            if let Some(revoke) = asked.pop() {
                reversed.push(revoke);
            }
        }
        while reversed.len() > 0
            invariant
                self._ghost_closing@ == old(self)._ghost_closing@,
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.store == old(self).store,
                self.workload == old(self).workload,
                self.handoffs == old(self).handoffs,
                self.paging == old(self).paging,
                self.spec_view() == old(self).spec_view(),
                self.num_regions_spec() == old(self).num_regions_spec(),
                self.outbox.completions.view() == old(self).outbox.completions.view(),
                self.outbox.started.view() == old(self).outbox.started.view(),
                self.outbox.stopped.view() == old(self).outbox.stopped.view(),
                self.outbox.spans.view() == old(self).outbox.spans.view(),
                self.outbox.asked.view() == old(self).outbox.asked.view(),
                spec_revokes(old(self).outbox.responses_out.view(), self.outbox.responses_out.view()),
            decreases reversed@.len(),
        {
            if let Some(revoke) = reversed.pop() {
                let ghost before = self.outbox.responses_out.view();
                self.respond(Output::Revoke(revoke));
                proof {
                    let first = old(self).outbox.responses_out.view();
                    let after = self.outbox.responses_out.view();
                    assert forall|i: int| 0 <= i < before.len() implies #[trigger] after[i]
                        == before[i] by {
                        assert(after.drop_last()[i] == after[i]);
                    }
                    assert forall|i: int| first.len() <= i < after.len() implies #[trigger] after[i]
                        is Revoke by {
                        if i < before.len() {
                            assert(after[i] == before[i]);
                        }
                    }
                    assert forall|i: int| 0 <= i < first.len() implies #[trigger] after[i]
                        == first[i] by {
                        assert(after[i] == before[i]);
                    }
                }
            }
        }
    }
}

/// Concrete state-transition frame proved directly from [`BufferPool`]'s executable methods
/// for cross-host disconnect, revocation, normal borrow return, clock tick, executor loss, and
/// lend return.
#[verifier::opaque]
pub open(crate) spec fn spec_step_frame(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
) -> bool {
    match input {
        Input::BorrowerGone { .. } => super::borrower_gone_frame(pre, post),
        Input::Revoked(answer) => {
            &&& answer.spec_key().0 < super::lends::REVOKING ==> super::borrow_released_frame(
                pre,
                post,
                (
                    (answer.spec_key().0 + super::lends::REVOKING) as u64,
                    answer.spec_key().1,
                    answer.spec_key().2,
                ),
            )
            &&& answer.spec_key().0 >= super::lends::REVOKING
                ==> super::borrows_unchanged_frame(pre, post)
        }
        Input::ReleaseBorrows { peer, lend } => {
            &&& peer < super::lends::REVOKING && peer & super::lends::TRANSFERRED == 0
                ==> super::borrow_released_frame(pre, post, (peer, lend.0, lend.1))
            &&& peer >= super::lends::REVOKING || peer & super::lends::TRANSFERRED != 0
                ==> super::borrows_unchanged_frame(pre, post)
        }
        Input::Close { client, .. } => {
            &&& !post.topology.sessions.dom_spec().contains(client)
            &&& !super::client_is_placing(post.paging.placing, client)
        }
        Input::Tick(_)
        | Input::Lost { .. }
        | Input::GiveBack { .. }
        | Input::StepMaintenance { .. } => {
            &&& super::borrows_preserved(pre, post)
            &&& super::live_copies_preserved(pre, post)
        }
        _ => true,
    }
}

/// Outbox-only updates (`respond`, `ask_revocations`) leave `store`, `workload`, `handoffs`,
/// and `paging` untouched and therefore preserve `spec_step_frame` for every input other than
/// `Close` (which never emits via `respond` or `ask_revocations`).
proof fn lemma_outbox_preserves_step_frame(
    pre: BufferPool,
    mid: BufferPool,
    post: BufferPool,
    input: Input,
)
    requires
        !(input is Close),
        post.store == mid.store,
        post.workload == mid.workload,
        post.handoffs == mid.handoffs,
        post.paging == mid.paging,
        spec_step_frame(pre, mid, input),
    ensures
        spec_step_frame(pre, post, input),
{
    reveal(spec_step_frame);
}

/// Every non-framed `Input` trivially satisfies `spec_step_frame`.
proof fn lemma_other_input_step_frame(pre: BufferPool, post: BufferPool, input: Input)
    requires
        !(input is BorrowerGone
            || input is Revoked
            || input is ReleaseBorrows
            || input is Close
            || input is Tick
            || input is Lost
            || input is GiveBack
            || input is StepMaintenance),
    ensures
        spec_step_frame(pre, post, input),
{
    reveal(spec_step_frame);
}

/// Establishing `spec_step_frame` from each framed `BufferPool` method's postcondition without
/// unfolding frame quantifiers across `BufferPool::take`'s 27-way dispatch.
proof fn lemma_framed_input_step_frame(pre: BufferPool, post: BufferPool, input: Input)
    requires
        match input {
            Input::BorrowerGone { .. } => super::borrower_gone_frame(pre, post),
            Input::Revoked(answer) => {
                &&& answer.spec_key().0 < super::lends::REVOKING ==> super::borrow_released_frame(
                    pre,
                    post,
                    (
                        (answer.spec_key().0 + super::lends::REVOKING) as u64,
                        answer.spec_key().1,
                        answer.spec_key().2,
                    ),
                )
                &&& answer.spec_key().0 >= super::lends::REVOKING
                    ==> super::borrows_unchanged_frame(pre, post)
            }
            Input::ReleaseBorrows { peer, lend } => {
                &&& peer < super::lends::REVOKING && peer & super::lends::TRANSFERRED == 0
                    ==> super::borrow_released_frame(pre, post, (peer, lend.0, lend.1))
                &&& peer >= super::lends::REVOKING || peer & super::lends::TRANSFERRED != 0
                    ==> super::borrows_unchanged_frame(pre, post)
            }
            Input::Close { client, .. } => {
                &&& !post.topology.sessions.dom_spec().contains(client)
                &&& !super::client_is_placing(post.paging.placing, client)
            }
            Input::Tick(_)
            | Input::Lost { .. }
            | Input::GiveBack { .. }
            | Input::StepMaintenance { .. } => {
                &&& super::borrows_preserved(pre, post)
                &&& super::live_copies_preserved(pre, post)
            }
            _ => true,
        },
    ensures
        spec_step_frame(pre, post, input),
{
    reveal(spec_step_frame);
}

impl Machine for BufferPool {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        BufferPool::safe_inv(self)
    }

    /// The step of the abstract machine ([`spec_take`]) over the pool's abstraction
    /// ([`BufferPool::view`]), together with the executable concrete state-transition frame
    /// ([`spec_step_frame`]), between pools that hold the representation invariant.
    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        &&& BufferPool::safe_inv(&pre)
        &&& BufferPool::safe_inv(&post)
        &&& spec_take(pre.view(), post.view(), input)
        &&& spec_step_frame(pre, post, input)
    }

    fn take(&mut self, input: Input) {
        let ghost pre_pool = *self;
        let ghost orig_input = input;
        match input {
            Input::Admit { client, open } => {
                let result = self.admit(client, &open);
                self.respond(Output::Admitted(result));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Close { client, budget } => {
                // The lends transferred to the session end with it ([`BufferPool::end`]).
                self.end_budgeted(client, budget);
                proof { lemma_framed_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Request {
                queue,
                id,
                request,
                budget,
            } => {
                self.take_budgeted(queue, id, request, budget);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::StepMaintenance { budget } => {
                let _ = self.step_maintenance(budget);
                proof { lemma_framed_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Advance {
                client,
                group,
                completed,
            } => {
                self.advance(client, group, completed);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Tick(now) => {
                let changed = self.tick(now);
                let ghost mid = *self;
                proof { lemma_framed_input_step_frame(pre_pool, mid, orig_input); }
                self.respond(Output::Changed(changed));
                proof { lemma_outbox_preserves_step_frame(pre_pool, mid, *self, orig_input); }
            }
            Input::Done {
                queue,
                request,
                tokens,
            } => {
                self.done((queue, request), tokens);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Ended { queue, request, ok } => {
                self.ended((queue, request), ok);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Lost { queue, request } => {
                self.lost((queue, request));
                proof { lemma_framed_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::CommitUpdate(epoch) => {
                self.commit_update(epoch);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::RollBack { epoch, budget } => {
                self.roll_back_budgeted(epoch, budget);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Hold { holder, keys } => {
                let places = self.hold(holder, keys.as_slice());
                self.respond(Output::Held(places));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::ReleaseHolds(holder) => {
                let changed = self.release_holds(holder);
                self.respond(Output::Changed(changed));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::GrantSegments {
                region,
                first,
                segments,
                by_epoch,
            } => {
                let result = self.grant_segments(region, first, segments.as_slice(), by_epoch);
                self.respond(Output::Segment(result));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::WithdrawSegment {
                region,
                segment,
                by_epoch,
            } => {
                let result = self.withdraw_segment(region, segment, by_epoch);
                self.respond(Output::Segment(result));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Borrow {
                peer,
                client,
                owner,
            } => {
                let lent = self.borrow(peer, client, owner);
                self.respond(Output::Borrowed(lent));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::BorrowFollow {
                peer,
                client,
                owner,
            } => {
                let lent = self.borrow_follow(peer, client, owner);
                self.respond(Output::Borrowed(lent));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::FollowBatch {
                queue,
                request,
                positions,
            } => {
                self.follow_remote_batch((queue, request), positions);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::FollowEnded { queue, request } => {
                self.follow_remote_ended((queue, request));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::GiveBack { client, owner } => {
                let changed = self.give_back(client, owner);
                let ghost mid = *self;
                proof { lemma_framed_input_step_frame(pre_pool, mid, orig_input); }
                self.respond(Output::Changed(changed));
                proof { lemma_outbox_preserves_step_frame(pre_pool, mid, *self, orig_input); }
            }
            Input::TransferLend { client, owner, to } => {
                let changed = self.transfer_lend(client, owner, to);
                self.respond(Output::Changed(changed));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::ReturnTransfer { client, owner } => {
                let changed = self.end_transfer(client, owner);
                self.respond(Output::Changed(changed));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::ReleaseBorrows { peer, lend } => {
                let changed = self.release_borrows(peer, lend);
                let ghost mid = *self;
                proof { lemma_framed_input_step_frame(pre_pool, mid, orig_input); }
                self.respond(Output::Changed(changed));
                proof { lemma_outbox_preserves_step_frame(pre_pool, mid, *self, orig_input); }
            }
            Input::BorrowerGone { peer } => {
                let asked = self.borrower_gone(peer);
                let ghost mid = *self;
                proof { lemma_framed_input_step_frame(pre_pool, mid, orig_input); }
                self.ask_revocations(asked);
                proof { lemma_outbox_preserves_step_frame(pre_pool, mid, *self, orig_input); }
            }
            Input::Revoked(answer) => {
                let released = self.revoked(answer);
                let ghost mid = *self;
                proof { lemma_framed_input_step_frame(pre_pool, mid, orig_input); }
                self.respond(Output::Changed(released));
                proof { lemma_outbox_preserves_step_frame(pre_pool, mid, *self, orig_input); }
            }
            Input::Reply(answer) => {
                self.answered(answer);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::RetireRegion { region, budget } => {
                let retired = self.retire_region_budgeted(region, budget);
                self.respond(Output::Changed(retired));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::AttachHost { client, attach } => {
                let result = self.attach_host(client, &attach);
                self.respond(Output::HostAttached(result));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::DetachHost {
                client,
                region,
                budget,
            } => {
                let (retired, unnamed) = self.detach_host_budgeted(client, region, budget);
                self.respond(Output::HostDetached { retired, unnamed });
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::ReserveHost {
                client,
                region,
                units,
            } => {
                let result = self.reserve_host(client, region, units);
                self.respond(Output::HostReserved(result));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::GrowHost {
                client,
                region,
                units,
            } => {
                let grown = self.grow_host(client, region, units);
                self.respond(Output::HostGrown(grown));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::EndReservation {
                client,
                reservation,
            } => {
                let left = self.end_reservation(client, reservation);
                self.respond(Output::ReservationEnded(left));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Grant {
                space,
                offset,
                bytes,
            } => {
                self.grant(space, offset, bytes);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::Withdraw {
                space,
                offset,
                bytes,
            } => {
                let ok = self.withdraw(space, offset, bytes);
                self.respond(Output::Changed(ok));
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
            Input::SetDeadlines {
                transfer_ns,
                put_ns,
            } => {
                self.set_deadlines_ns(transfer_ns, put_ns);
                proof { lemma_other_input_step_frame(pre_pool, *self, orig_input); }
            }
        }
        proof {
            // The design model's capacity conservation, isolation (P1), integrity (P2) apart from
            // the validity of pins, trial visibility (P5) and host isolation (P9), from the
            // representation invariant.
            self.lemma_inv_refines_spec_conservation();
            self.lemma_inv_refines_spec_isolation();
            self.lemma_inv_refines_spec_pins_except_validity();
            self.lemma_inv_refines_spec_visibility();
            self.lemma_inv_refines_spec_host_isolation();
            reveal(spec_take);
        }
    }

    #[verifier::spinoff_prover]
    fn next(&mut self) -> Option<Output> {
        if let Some((queue, id, completion)) = self.next_completion() {
            return Some(Output::Completion {
                queue,
                id,
                completion,
            });
        }
        if let Some((queue, request)) = self.next_started() {
            return Some(Output::StartTask { queue, request });
        }
        if let Some((queue, request)) = self.next_stopped() {
            return Some(Output::StopTask { queue, request });
        }
        if let Some(span) = self.next_span() {
            return Some(Output::Span(span));
        }
        if let Some(asked) = self.outbox.asked.pop_front() {
            return Some(asked);
        }
        self.outbox.responses_out.pop_front()
    }
}

} // verus!
