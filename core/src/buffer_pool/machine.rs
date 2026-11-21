//! `Machine` implementation for [`BufferPool`].
//!
//! Every event reaching a buffer pool (a queue-pair request, a group's `completed` word, the
//! monotonic clock, a task progress/end report or the loss of its executor, a session
//! open/close, an update commit/rollback, a segment grant/withdrawal, a hold/borrow lifecycle
//! event) is one variant of [`Input`]. Every action the pool asks its backend to perform (a
//! queue-pair completion, a task start/stop, a handoff span event, or a synchronous control
//! response) leaves in order via [`Machine::next`].

use vstd::prelude::*;

use crate::key::Key;
use crate::machine::Machine;
use crate::storage::{Completion, GroupId, Open, OwnerId, Request, RequestId, Run, Segment};

use super::{BufferPool, ClientId, LentBlocks, QueueId};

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
    /// Close session `client`.
    Close(ClientId),
    /// Take one queue-pair request.
    Request {
        queue: QueueId,
        id: RequestId,
        request: Request,
    },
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
    /// Roll back trial epoch `epoch` and sweep its unshared copies.
    RollBack(u64),
    /// Hold host copies for KV-program holder `holder`.
    Hold { holder: u64, keys: Vec<Key> },
    /// Release all host copies held by `holder`.
    ReleaseHolds(u64),
    /// Grant segment `segment` at `[first, first + units)` to `region`.
    GrantSegment {
        region: u8,
        segment: Segment,
        first: u32,
        units: u32,
    },
    /// Withdraw `segment` from `region`.
    WithdrawSegment { region: u8, segment: Segment },
    /// Borrow lent blocks of `(client, owner)` for peer connection `peer`.
    Borrow {
        peer: u64,
        client: ClientId,
        owner: OwnerId,
    },
    /// Return a lend of `(client, owner)`.
    GiveBack { client: ClientId, owner: OwnerId },
    /// Release peer `peer`'s borrows of one lend or all lends.
    ReleaseBorrows {
        peer: u64,
        lend: Option<(ClientId, OwnerId)>,
    },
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
    /// Result of [`Input::GrantSegment`] or [`Input::WithdrawSegment`].
    Segment(Result<(), String>),
    /// Runs held by [`Input::Hold`].
    Held(Vec<(Key, Run)>),
    /// Blocks borrowed by [`Input::Borrow`].
    Borrowed(Option<LentBlocks>),
    /// Boolean result of [`Input::Tick`], [`Input::ReleaseHolds`], [`Input::GiveBack`], or
    /// [`Input::ReleaseBorrows`].
    Changed(bool),
}

impl Machine for BufferPool {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        BufferPool::inv(self)
    }

    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        &&& pre.inv()
        &&& post.inv()
        &&& match input {
            Input::Tick(now) => {
                post.now_spec() == now && post.num_regions_spec() == pre.num_regions_spec()
            }
            Input::Admit {.. } => {
                post.now_spec() == pre.now_spec()
                    && post.num_regions_spec() >= pre.num_regions_spec()
            }
            Input::Close(_)
            | Input::Request {.. }
            | Input::Advance {.. }
            | Input::Done {.. }
            | Input::Ended {.. }
            | Input::Lost {.. }
            | Input::CommitUpdate(_)
            | Input::RollBack(_)
            | Input::Hold {.. }
            | Input::ReleaseHolds(_)
            | Input::GrantSegment {.. }
            | Input::WithdrawSegment {.. }
            | Input::Borrow {.. }
            | Input::GiveBack {.. }
            | Input::ReleaseBorrows {.. } => {
                post.now_spec() == pre.now_spec()
                    && post.num_regions_spec() == pre.num_regions_spec()
            }
        }
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Admit { client, open } => {
                let result = self.admit(client, &open);
                self.responses_out.push_back(Output::Admitted(result));
            }
            Input::Close(client) => self.close(client),
            Input::Request { queue, id, request } => BufferPool::take(self, queue, id, request),
            Input::Advance {
                client,
                group,
                completed,
            } => self.advance(client, group, completed),
            Input::Tick(now) => {
                let changed = self.tick(now);
                self.responses_out.push_back(Output::Changed(changed));
            }
            Input::Done {
                queue,
                request,
                tokens,
            } => self.done((queue, request), tokens),
            Input::Ended { queue, request, ok } => self.ended((queue, request), ok),
            Input::Lost { queue, request } => self.lost((queue, request)),
            Input::CommitUpdate(epoch) => self.commit_update(epoch),
            Input::RollBack(epoch) => self.roll_back(epoch),
            Input::Hold { holder, keys } => {
                let runs = self.hold(holder, keys.as_slice());
                self.responses_out.push_back(Output::Held(runs));
            }
            Input::ReleaseHolds(holder) => {
                let changed = self.release_holds(holder);
                self.responses_out.push_back(Output::Changed(changed));
            }
            Input::GrantSegment {
                region,
                segment,
                first,
                units,
            } => {
                let result = self.grant_segment(region, segment, first, units);
                self.responses_out.push_back(Output::Segment(result));
            }
            Input::WithdrawSegment { region, segment } => {
                let result = self.withdraw_segment(region, segment);
                self.responses_out.push_back(Output::Segment(result));
            }
            Input::Borrow {
                peer,
                client,
                owner,
            } => {
                let lent = self.borrow(peer, client, owner);
                self.responses_out.push_back(Output::Borrowed(lent));
            }
            Input::GiveBack { client, owner } => {
                let changed = self.give_back(client, owner);
                self.responses_out.push_back(Output::Changed(changed));
            }
            Input::ReleaseBorrows { peer, lend } => {
                let changed = self.release_borrows(peer, lend);
                self.responses_out.push_back(Output::Changed(changed));
            }
        }
    }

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
        self.responses_out.pop_front()
    }
}

} // verus!

impl Clone for Input {
    fn clone(&self) -> Self {
        match self {
            Self::Admit { client, open } => Self::Admit {
                client: *client,
                open: open.clone(),
            },
            Self::Close(c) => Self::Close(*c),
            Self::Request { queue, id, request } => Self::Request {
                queue: *queue,
                id: *id,
                request: request.clone(),
            },
            Self::Advance {
                client,
                group,
                completed,
            } => Self::Advance {
                client: *client,
                group: *group,
                completed: *completed,
            },
            Self::Tick(n) => Self::Tick(*n),
            Self::Done {
                queue,
                request,
                tokens,
            } => Self::Done {
                queue: *queue,
                request: *request,
                tokens: *tokens,
            },
            Self::Ended { queue, request, ok } => Self::Ended {
                queue: *queue,
                request: *request,
                ok: *ok,
            },
            Self::Lost { queue, request } => Self::Lost {
                queue: *queue,
                request: *request,
            },
            Self::CommitUpdate(e) => Self::CommitUpdate(*e),
            Self::RollBack(e) => Self::RollBack(*e),
            Self::Hold { holder, keys } => Self::Hold {
                holder: *holder,
                keys: keys.clone(),
            },
            Self::ReleaseHolds(h) => Self::ReleaseHolds(*h),
            Self::GrantSegment {
                region,
                segment,
                first,
                units,
            } => Self::GrantSegment {
                region: *region,
                segment: *segment,
                first: *first,
                units: *units,
            },
            Self::WithdrawSegment { region, segment } => Self::WithdrawSegment {
                region: *region,
                segment: *segment,
            },
            Self::Borrow {
                peer,
                client,
                owner,
            } => Self::Borrow {
                peer: *peer,
                client: *client,
                owner: *owner,
            },
            Self::GiveBack { client, owner } => Self::GiveBack {
                client: *client,
                owner: *owner,
            },
            Self::ReleaseBorrows { peer, lend } => Self::ReleaseBorrows {
                peer: *peer,
                lend: *lend,
            },
        }
    }
}

impl Clone for Output {
    fn clone(&self) -> Self {
        match self {
            Self::Completion {
                queue,
                id,
                completion,
            } => Self::Completion {
                queue: *queue,
                id: *id,
                completion: completion.clone(),
            },
            Self::StartTask { queue, request } => Self::StartTask {
                queue: *queue,
                request: *request,
            },
            Self::StopTask { queue, request } => Self::StopTask {
                queue: *queue,
                request: *request,
            },
            Self::Span(s) => Self::Span(*s),
            Self::Admitted(r) => Self::Admitted(r.clone()),
            Self::Segment(r) => Self::Segment(r.clone()),
            Self::Held(v) => Self::Held(v.clone()),
            Self::Borrowed(v) => Self::Borrowed(v.clone()),
            Self::Changed(b) => Self::Changed(*b),
        }
    }
}
