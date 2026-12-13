//! Data-plane token map for what the buffer pool asked its queue pairs' allocators and workers
//! and has not heard back yet.
//!
//! All open-question and lease-displaced reply legality state lives inside the Verus-verified
//! [`PoolGate`](hlse_core::PoolGate) `Machine`. This module holds only the uncloneable effect
//! tokens (`Allocate`, `Migrate`, `Move`) emitted by [`BufferPool`] until their reply consumes
//! them, a lease takeover drops them via [`PoolGateOutput::DropQuestionToken`], or their session
//! closes.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::Machine;
use hlse_core::pool_gate::{PoolGate, PoolGateInput, PoolGateOutput, QuestionOutcome};
use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, Request};

use super::{Allocate, BufferPool, ClientId, Input, Migrate, Move, Output, QueueId};

/// A held uncloneable allocator question token.
#[derive(Debug)]
enum Question {
    Allocate(Allocate),
    Migrate(Migrate),
}

/// Extracts the unique arena targeted by `Completion::Upcall`, returning `None` if the upcall is
/// untagged and spans multiple arenas or carries no demands.
fn upcall_arena(stated: &Completion) -> Option<u32> {
    let Completion::Upcall { arena, demands, .. } = stated else {
        return None;
    };
    (*arena).or_else(|| {
        let first = demands.first()?.arena;
        demands
            .iter()
            .all(|demand| demand.arena == first)
            .then_some(first)
    })
}

/// Pure data-plane map of uncloneable question and move tokens held for a deployment's pool.
#[derive(Debug, Default)]
pub(crate) struct Outstanding {
    questions: BTreeMap<(QueueId, u64), Question>,
    moves: BTreeMap<(QueueId, u64), Move>,
}

/// The names of the questions a pool's ledgers have open and of the moves they have in flight,
/// each by the queue pair that answers it and its number, in order ([`BufferPool::outstanding`]):
/// what a pool waits for its allocators and workers to answer. A handover's predecessor states
/// them at its boundary, and its successor serves the pool only when its replayed pool waits for
/// the same ones, so that no question one process holds open is unknown to the other.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct Awaited {
    questions: Vec<(QueueId, u64)>,
    moves: Vec<(QueueId, u64)>,
}

impl Awaited {
    /// What `pool` waits for its allocators and workers to answer.
    pub(crate) fn of(pool: &BufferPool) -> Self {
        let mut awaited = Self::default();
        for token in pool.outstanding() {
            match token {
                Output::Allocate(question) => {
                    awaited.questions.push((question.owner(), question.id()));
                }
                Output::Migrate(question) => {
                    awaited.questions.push((question.owner(), question.id()));
                }
                Output::Move(moved) => awaited.moves.push((moved.owner(), moved.id())),
                _ => {}
            }
        }
        awaited.questions.sort_unstable();
        awaited.moves.sort_unstable();
        awaited
    }

    /// What `self` waits for and `other` does not, and what `other` waits for and `self` does
    /// not, as an operator reads it; `None` when both wait for the same questions and moves.
    pub(crate) fn difference(&self, other: &Self) -> Option<String> {
        let apart = |ours: &[(QueueId, u64)], theirs: &[(QueueId, u64)]| -> Vec<(QueueId, u64)> {
            let theirs: BTreeSet<_> = theirs.iter().collect();
            ours.iter()
                .filter(|name| !theirs.contains(name))
                .copied()
                .collect()
        };
        let questions = (
            apart(&self.questions, &other.questions),
            apart(&other.questions, &self.questions),
        );
        let moves = (
            apart(&self.moves, &other.moves),
            apart(&other.moves, &self.moves),
        );
        if questions.0.is_empty()
            && questions.1.is_empty()
            && moves.0.is_empty()
            && moves.1.is_empty()
        {
            return None;
        }
        Some(format!(
            "questions only here {:?}, only there {:?}; moves only here {:?}, only there {:?}",
            questions.0, questions.1, moves.0, moves.1
        ))
    }
}

/// Classification of a consumed reply token for per-kind polling latency accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplyKind {
    Answered,
    Migrated,
    Moved,
}

/// Result of resolving an incoming `Request::Reply` or `Request::Moved` through [`PoolGate`] and
/// [`Outstanding`].
pub(crate) enum ReplyOutcome {
    /// Consumed a live held token and produced a [`BufferPool`] input.
    Accepted(ReplyKind, Input),
    /// Late reply to a question legitimately displaced by a `Request::Lease` takeover on another
    /// queue pair; consumed once by [`PoolGate`] and dropped without protocol refusal.
    Displaced,
    /// Reply named no live or displaced token on this queue pair (forged, duplicate, or wrong
    /// queue).
    Unknown,
}

impl Outstanding {
    /// Stores an allocator question or move token and registers any allocator question with
    /// `gate`, returning the completion to state under request number 0. Non-allocator outputs are
    /// returned untouched.
    pub(crate) fn take(
        &mut self,
        gate: &mut PoolGate,
        output: Output,
    ) -> Result<(QueueId, Completion), Box<Output>> {
        match output {
            Output::Allocate(question) => {
                let (queue, id, stated) = (question.owner(), question.id(), question.stated());
                let arena = upcall_arena(&stated);
                self.questions
                    .insert((queue, id), Question::Allocate(question));
                gate.take(PoolGateInput::OpenQuestion {
                    queue,
                    question: id,
                    arena,
                });
                Ok((queue, stated))
            }
            Output::Migrate(question) => {
                let (queue, id, stated) = (question.owner(), question.id(), question.stated());
                let arena = upcall_arena(&stated);
                self.questions
                    .insert((queue, id), Question::Migrate(question));
                gate.take(PoolGateInput::OpenQuestion {
                    queue,
                    question: id,
                    arena,
                });
                Ok((queue, stated))
            }
            Output::Move(moved) => {
                let (queue, stated) = (moved.owner(), moved.stated());
                self.moves.insert((queue, moved.id()), moved);
                Ok((queue, stated))
            }
            Output::Freed { queue, pages } => Ok((queue, Completion::Freed { pages })),
            Output::Fixed {
                queue,
                pages,
                fixed,
            } => Ok((queue, Completion::Fixed { pages, fixed })),
            other => Err(Box::new(other)),
        }
    }

    /// Holds the tokens of a pool resumed from an image (`BufferPool::resume`) and registers
    /// their open allocator questions with `gate`.
    pub(crate) fn resume(&mut self, gate: &mut PoolGate, tokens: Vec<Output>) {
        for token in tokens {
            let _ = self.take(gate, token);
        }
    }

    /// Whether `request` replies to a token: an allocator's answer or a move's end.
    pub(crate) fn replies(request: &Request) -> bool {
        matches!(request, Request::Reply { .. } | Request::Moved { .. })
    }

    /// The pool's input that a reply on queue pair `queue` makes by consuming the token it
    /// names: `None` when it names no live token held for that queue pair, or is no reply.
    pub(crate) fn reply(
        &mut self,
        gate: &mut PoolGate,
        queue: QueueId,
        request: Request,
    ) -> Option<Input> {
        match self.reply_outcome(gate, queue, request) {
            ReplyOutcome::Accepted(_, input) => Some(input),
            ReplyOutcome::Displaced | ReplyOutcome::Unknown => None,
        }
    }

    /// Resolves a scheduler reply through [`PoolGate`] and consumes the matching effect token.
    pub(crate) fn reply_outcome(
        &mut self,
        gate: &mut PoolGate,
        queue: QueueId,
        request: Request,
    ) -> ReplyOutcome {
        match request {
            Request::Reply {
                question,
                offsets,
                moves,
            } => {
                gate.take(PoolGateInput::ResolveQuestion { queue, question });
                let outcome = match gate.next() {
                    Some(PoolGateOutput::QuestionResolved { outcome }) => outcome,
                    other => {
                        unreachable!("ResolveQuestion always emits QuestionResolved, got {other:?}")
                    }
                };
                match outcome {
                    QuestionOutcome::Live => match self.questions.remove(&(queue, question)) {
                        Some(Question::Allocate(asked)) => {
                            ReplyOutcome::Accepted(ReplyKind::Answered, asked.answer(offsets))
                        }
                        Some(Question::Migrate(asked)) => {
                            ReplyOutcome::Accepted(ReplyKind::Migrated, asked.answer(moves))
                        }
                        None => ReplyOutcome::Unknown,
                    },
                    QuestionOutcome::Displaced => ReplyOutcome::Displaced,
                    QuestionOutcome::Unknown => ReplyOutcome::Unknown,
                }
            }
            Request::Moved { id, ok, after } => match self.moves.remove(&(queue, id)) {
                Some(moved) => ReplyOutcome::Accepted(ReplyKind::Moved, moved.finished(ok, after)),
                None => ReplyOutcome::Unknown,
            },
            _ => ReplyOutcome::Unknown,
        }
    }

    /// Drops the data-plane token for a question displaced by [`PoolGateInput::DisplaceQuestions`].
    pub(crate) fn drop_question(&mut self, queue: QueueId, question: u64) {
        self.questions.remove(&(queue, question));
    }

    /// Drops tokens of closed session `client`, notifies `gate`, and returns the inputs that end
    /// the session's unfinished moves.
    pub(crate) fn close(&mut self, gate: &mut PoolGate, client: ClientId) -> Vec<Input> {
        gate.take(PoolGateInput::CloseSession { client });
        self.questions.retain(|(queue, _), _| queue.0 != client);
        let (closed, kept): (BTreeMap<_, _>, BTreeMap<_, _>) = std::mem::take(&mut self.moves)
            .into_iter()
            .partition(|((queue, _), _)| queue.0 == client);
        self.moves = kept;
        closed
            .into_values()
            .map(|moved| moved.finished(false, Vec::new()))
            .collect()
    }
}
