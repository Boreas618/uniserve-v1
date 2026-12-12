//! What the buffer pool asked its queue pairs' allocators and has not heard back.
//!
//! The pool gives its backend each question to a queue pair's allocator (`allocate`, `migrate`)
//! and each move to carry out as a token only the pool makes ([`Allocate`], [`Migrate`],
//! [`Move`]). The backend states the token to the queue pair's scheduler as a completion under
//! request number 0 (`Completion::Upcall`, `Completion::Move`) and holds it here until the
//! scheduler replies (`Request::Reply`, `Request::Moved`). A reply becomes an input of the pool
//! only by consuming the token it names on its own queue pair; a reply that names no token held
//! for that queue pair (forged, answered already, or another queue pair's) makes none, and the
//! pool never sees it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, Request};

use super::{Allocate, BufferPool, ClientId, Input, Migrate, Move, Output, QueueId};

/// A question to an allocator.
#[derive(Debug)]
enum Question {
    Allocate(Allocate),
    Migrate(Migrate),
}

/// A held allocator question together with the single arena it targets (`None` when the upcall is
/// untagged and either targets multiple arenas or carries no demands, so callers conservatively
/// treat it as blocking every arena on that queue until answered).
#[derive(Debug)]
struct HeldQuestion {
    question: Question,
    arena: Option<u32>,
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

/// The tokens of the questions and moves the pool asked and no reply consumed yet, by queue pair
/// and number.
#[derive(Debug, Default)]
pub(crate) struct Outstanding {
    questions: BTreeMap<(QueueId, u64), HeldQuestion>,
    /// Question IDs displaced from a previous lessee by a legitimate `Request::Lease` takeover,
    /// kept until either that lessee's already-in-flight `Request::Reply` arrives (absorbed once
    /// without counting as a protocol refusal) or the lessee's session closes.
    displaced_questions: BTreeSet<(QueueId, u64)>,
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

/// Result of resolving an incoming `Request::Reply` or `Request::Moved` against [`Outstanding`].
pub(crate) enum ReplyOutcome {
    /// Consumed a live held token and produced a [`BufferPool`] input.
    Accepted(ReplyKind, Input),
    /// Late reply to a question legitimately displaced by a `Request::Lease` takeover on another
    /// queue pair; consumed once and dropped without protocol refusal.
    Displaced,
    /// Reply named no live or displaced token on this queue pair (forged, duplicate, or wrong
    /// queue).
    Unknown,
}

impl Outstanding {
    /// Takes an output the pool gave for a queue pair's allocator and returns the completion
    /// that states it to that queue pair, under request number 0: a question or a move, whose
    /// token is held until its reply, places the allocator learns are free, or places whose
    /// fixity it learns. Any other output
    /// is returned as it is, boxed.
    pub(crate) fn take(&mut self, output: Output) -> Result<(QueueId, Completion), Box<Output>> {
        match output {
            Output::Allocate(question) => {
                let (queue, stated) = (question.owner(), question.stated());
                let arena = upcall_arena(&stated);
                self.questions.insert(
                    (queue, question.id()),
                    HeldQuestion {
                        question: Question::Allocate(question),
                        arena,
                    },
                );
                Ok((queue, stated))
            }
            Output::Migrate(question) => {
                let (queue, stated) = (question.owner(), question.stated());
                let arena = upcall_arena(&stated);
                self.questions.insert(
                    (queue, question.id()),
                    HeldQuestion {
                        question: Question::Migrate(question),
                        arena,
                    },
                );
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

    /// Holds the tokens of a pool resumed from an image (`BufferPool::resume`): their
    /// completions were stated before the image was made, so none is stated again.
    pub(crate) fn resume(&mut self, tokens: Vec<Output>) {
        for token in tokens {
            let _ = self.take(token);
        }
    }

    /// Whether `request` replies to a token: an allocator's answer or a move's end.
    pub(crate) fn replies(request: &Request) -> bool {
        matches!(request, Request::Reply { .. } | Request::Moved { .. })
    }

    /// The pool's input that a reply on queue pair `queue` makes by consuming the token it
    /// names: `None` when it names no token held for that queue pair, or is no reply.
    ///
    /// An answer gives the token's question what it asks for: `offsets` to `allocate`, `moves`
    /// to `migrate`.
    pub(crate) fn reply(&mut self, queue: QueueId, request: Request) -> Option<Input> {
        match self.reply_outcome(queue, request) {
            ReplyOutcome::Accepted(_, input) => Some(input),
            ReplyOutcome::Displaced | ReplyOutcome::Unknown => None,
        }
    }

    /// Resolves a scheduler reply against live and lease-displaced tokens, distinguishing a
    /// legitimate late reply from a displaced lessee ([`ReplyOutcome::Displaced`]) from an
    /// unrecognized or duplicate reply ([`ReplyOutcome::Unknown`]).
    pub(crate) fn reply_outcome(&mut self, queue: QueueId, request: Request) -> ReplyOutcome {
        match request {
            Request::Reply {
                question,
                offsets,
                moves,
            } => {
                if let Some(held) = self.questions.remove(&(queue, question)) {
                    match held.question {
                        Question::Allocate(asked) => {
                            ReplyOutcome::Accepted(ReplyKind::Answered, asked.answer(offsets))
                        }
                        Question::Migrate(asked) => {
                            ReplyOutcome::Accepted(ReplyKind::Migrated, asked.answer(moves))
                        }
                    }
                } else if self.displaced_questions.remove(&(queue, question)) {
                    ReplyOutcome::Displaced
                } else {
                    ReplyOutcome::Unknown
                }
            }
            Request::Moved { id, ok, after } => match self.moves.remove(&(queue, id)) {
                Some(moved) => ReplyOutcome::Accepted(ReplyKind::Moved, moved.finished(ok, after)),
                None => ReplyOutcome::Unknown,
            },
            _ => ReplyOutcome::Unknown,
        }
    }

    /// The questions displaced by a lease takeover whose late reply is still absorbed: no state of
    /// the pool, so a handover passes it at its boundary ([`Outstanding::absorb_displaced`]).
    pub(crate) fn displaced(&self) -> Vec<(QueueId, u64)> {
        self.displaced_questions.iter().copied().collect()
    }

    /// Takes over the displaced questions a handover's predecessor held: they include every
    /// question a lease displaced in the log the successor replayed, which it displaced alike.
    pub(crate) fn absorb_displaced(&mut self, displaced: Vec<(QueueId, u64)>) {
        self.displaced_questions.extend(displaced);
    }

    /// Whether `queue` currently has an unanswered allocator upcall targeting `arena` (or an
    /// untagged multi-arena/empty upcall conservatively covering every arena on `queue`).
    pub(crate) fn has_open_question_for(&self, queue: QueueId, arena: u32) -> bool {
        self.questions
            .range((queue, 0)..=(queue, u64::MAX))
            .any(|(_, held)| held.arena.is_none() || held.arena == Some(arena))
    }

    /// Drops held questions for `arena` belonging to queues other than `new_lessee` after
    /// `Request::Lease { arena }` transfers ownership of the arena's ledger to `new_lessee`
    /// (`Arenas::lease` resets the previous lessee's open question to `Question::Idle`), recording
    /// each displaced `(queue, question)` so an already-in-flight reply from the displaced lessee
    /// is absorbed cleanly once instead of counted as a protocol refusal. The pool's thread and a
    /// handover's replay both call it from `crate::buffer_pool::log::take`, once the pool states
    /// `new_lessee` as the ledger's lessee.
    pub(crate) fn clear_other_lessee_questions(&mut self, new_lessee: QueueId, arena: u32) {
        self.questions.retain(|&(queue, question), held| {
            let keep = queue == new_lessee || (held.arena.is_some() && held.arena != Some(arena));
            if !keep {
                self.displaced_questions.insert((queue, question));
            }
            keep
        });
    }

    /// The session `client` closed, and every batch of its groups ended with it (the pool's
    /// close states them ended): its questions go unanswered, and each of its moves ends
    /// unfinished, its source kept and its destination free. Returns the inputs that end them.
    pub(crate) fn close(&mut self, client: ClientId) -> Vec<Input> {
        self.questions.retain(|(queue, _), _| queue.0 != client);
        self.displaced_questions
            .retain(|(queue, _)| queue.0 != client);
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
