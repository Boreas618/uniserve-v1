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

use std::collections::BTreeMap;

use storage::runtime::{Completion, Request};

use super::{Allocate, ClientId, Input, Migrate, Move, Output, QueueId};

/// A question to an allocator.
#[derive(Debug)]
enum Question {
    Allocate(Allocate),
    Migrate(Migrate),
}

/// The tokens of the questions and moves the pool asked and no reply consumed yet, by queue pair
/// and number.
#[derive(Debug, Default)]
pub(crate) struct Outstanding {
    questions: BTreeMap<(QueueId, u64), Question>,
    moves: BTreeMap<(QueueId, u64), Move>,
}

/// Classification of a consumed reply token for per-kind polling latency accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplyKind {
    Answered,
    Migrated,
    Moved,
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
                self.questions
                    .insert((queue, question.id()), Question::Allocate(question));
                Ok((queue, stated))
            }
            Output::Migrate(question) => {
                let (queue, stated) = (question.owner(), question.stated());
                self.questions
                    .insert((queue, question.id()), Question::Migrate(question));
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
        self.reply_with_kind(queue, request).map(|(_, input)| input)
    }

    /// Like [`Self::reply`], also returning the consumed token's [`ReplyKind`] for latency
    /// accounting.
    pub(crate) fn reply_with_kind(
        &mut self,
        queue: QueueId,
        request: Request,
    ) -> Option<(ReplyKind, Input)> {
        match request {
            Request::Reply {
                question,
                offsets,
                moves,
            } => match self.questions.remove(&(queue, question))? {
                Question::Allocate(asked) => Some((ReplyKind::Answered, asked.answer(offsets))),
                Question::Migrate(asked) => Some((ReplyKind::Migrated, asked.answer(moves))),
            },
            Request::Moved { id, ok, after } => Some((
                ReplyKind::Moved,
                self.moves.remove(&(queue, id))?.finished(ok, after),
            )),
            _ => None,
        }
    }

    /// The session `client` closed, and every batch of its groups ended with it (the pool's
    /// close states them ended): its questions go unanswered, and each of its moves ends
    /// unfinished, its source kept and its destination free. Returns the inputs that end them.
    pub(crate) fn close(&mut self, client: ClientId) -> Vec<Input> {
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
