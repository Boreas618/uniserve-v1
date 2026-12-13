//! A buffer pool's input log: how a pool is carried from one process to another while it serves.
//!
//! The buffer pool is deterministic in its inputs (`super::trace`), so a pool is passed on as a
//! snapshot and the inputs its thread acted on since: the successor restores the snapshot's image
//! and acts on the same inputs in the same order ([`replay`]), reaching the predecessor's pool
//! without the predecessor stopping while the image is copied. The pool's thread records each
//! input into the pool's [`Log`] at the place its trace records it, the thread's entry into the
//! pool, so the log holds exactly what the pool acted on; the records are those of the trace
//! ([`super::trace::Input`]), written and read by the same build.
//!
//! What the successor holds once the log is replayed is the predecessor's pool at the boundary,
//! the point at which the log was closed ([`Log::close`]), aligned as follows:
//! - The clock: a tick that passed no deadline is recorded only before the input that follows it,
//!   as the trace records it; the pool was told it all the same, so closing the log records the
//!   tick still pending.
//! - The deadlines (`BufferPool::set_deadlines`) are no input: both processes set the pool's
//!   deadlines from the same settings before the log is replayed, and a change of them between
//!   the snapshot and the boundary is a change of the main loop's settings, which keeps the
//!   boundary from being placed.
//! - The tokens of what the pool asked its queue pairs' allocators are kept ([`Held`]): they are
//!   in the snapshot's image, and the replay takes what the logged inputs asked and answered.
//!   The thread and the replay change the pool and the tokens by the same functions ([`take`],
//!   [`grant`], [`withdraw`]), so a logged input changes the successor's pool as it changed the
//!   predecessor's: a request that passes a lease displaces the previous lessee's questions in
//!   both. Which questions were displaced before the snapshot is no state of the pool, so the
//!   boundary passes it. A replayed `Open`, grant or withdrawal answers as the predecessor's pool
//!   answered it, or the replay fails and no successor serves the pool.
//! - What the pool's inputs caused outside the pool happened once, in the predecessor: the
//!   completions written to the queue pairs' rings, the tasks started and stopped, the host
//!   regions it retired. The replay discards them ([`discard_effects`]).
//! - What the pool's thread holds beside the pool is the predecessor's, passed at the boundary
//!   rather than replayed: each queue pair's last-read `completed` values, its pending records
//!   and whether it broke, the session number the next `Open` takes, the regions retiring, the
//!   segment granters and the leases seen, and the queue pairs' descriptors. A queue pair an
//!   `Open` of the log created in the successor is not opened there; the predecessor's is
//!   taken over once it made its last ring operation.

use std::collections::VecDeque;
use std::io;

use storage::protocol::Segment;
use storage::runtime::{Completion, Request};

use super::outstanding::Outstanding;
use super::trace::{Input, TICK, frame, frames};
use super::{BufferPool, Input as PoolInput, Output as PoolOutput, QueueId, Revoke};
use hlse_core::Machine;
use hlse_core::pool_gate::{PoolGate, PoolGateInput, PoolGateOutput};

/// What the buffer pool's thread holds for a pool between its inputs, as a replay holds it:
/// the revocations the pool asked and no input answered yet, the verified question/displacement
/// gate ([`PoolGate`]), the data-plane tokens of what it asked its queue pairs' allocators
/// ([`Outstanding`]), and the completions under request number 0 that stated them, in order,
/// until the replay takes them.
#[derive(Default)]
pub(crate) struct Held {
    pub(crate) revoking: Vec<Revoke>,
    pub(crate) gate: PoolGate,
    pub(crate) outstanding: Outstanding,
    pub(crate) asked: VecDeque<(QueueId, Completion)>,
}

impl Held {
    /// Takes what the pool asked its allocators as the thread takes it: each token held, each
    /// completion that states one kept in order.
    fn take_asked(&mut self, pool: &mut BufferPool) {
        while let Some(output) = pool.next_asked() {
            if let Ok(stated) = self.outstanding.take(&mut self.gate, output) {
                self.asked.push_back(stated);
            }
        }
    }
}

/// The pool takes `input` as the buffer pool's thread gives it, and the verified [`PoolGate`]
/// plus data-plane allocator tokens follow it: a `Request::Lease { arena }` that passed the lease
/// of the ledger holding `arena` to its queue pair displaces the other queue pairs' open questions
/// for that arena via [`PoolGateInput::DisplaceQuestions`] and drops their displaced tokens from
/// `outstanding`. The thread and the replay take every request through this function.
pub(crate) fn take(
    pool: &mut BufferPool,
    gate: &mut PoolGate,
    outstanding: &mut Outstanding,
    input: PoolInput,
) {
    let lease = match &input {
        PoolInput::Request {
            queue,
            request: Request::Lease { arena },
            ..
        } => Some((*queue, *arena)),
        _ => None,
    };
    Machine::take(pool, input);
    // The pool refuses a lease without changing its lessee, so the lessee it states now tells
    // whether the lease passed.
    if let Some((queue, arena)) = lease
        && pool.lessee_of(arena) == Some(queue)
    {
        gate.take(PoolGateInput::DisplaceQuestions {
            new_lessee: queue,
            arena,
        });
        while let Some(output) = gate.next() {
            match output {
                PoolGateOutput::DropQuestionToken { queue, question } => {
                    outstanding.drop_question(queue, question);
                }
                other => {
                    unreachable!("DisplaceQuestions only emits DropQuestionToken, got {other:?}")
                }
            }
        }
    }
}

/// Drives `pool` through its verified [`Machine::take`] entry and returns any single synchronous
/// control response queued for the input, leaving `responses_out` empty so no later control call
/// can observe a stale response.
pub(crate) fn step(pool: &mut BufferPool, input: PoolInput) -> Option<PoolOutput> {
    Machine::take(pool, input);
    pool.next_response()
}

/// Drives `PoolInput::BorrowerGone` through [`Machine::take`] and drains every queued
/// [`PoolOutput::Revoke`] response in order.
pub(crate) fn step_borrower_gone(pool: &mut BufferPool, peer: u64) -> Vec<Revoke> {
    Machine::take(pool, PoolInput::BorrowerGone { peer });
    let mut asked = Vec::new();
    while let Some(output) = pool.next_response() {
        match output {
            PoolOutput::Revoke(revoke) => asked.push(revoke),
            other => unreachable!("BorrowerGone only responds with Revoke, got {other:?}"),
        }
    }
    asked
}

/// Grants the region named `region` the run `run` from unit `first` on behalf of epoch
/// `by_epoch` (`PoolInput::GrantSegments`), as the thread grants it and a replay acts on its
/// record: the pool's response, or a refusal for a region the pool does not name.
pub(crate) fn grant(
    pool: &mut BufferPool,
    region: &str,
    first: u32,
    run: &[(Segment, u32)],
    by_epoch: Option<u64>,
) -> Result<(), String> {
    let Some(number) = pool.region_number(region) else {
        return Err(format!("no region {region}"));
    };
    match step(
        pool,
        PoolInput::GrantSegments {
            region: number,
            first,
            segments: run.to_vec(),
            by_epoch,
        },
    ) {
        Some(PoolOutput::Segment(result)) => result,
        other => unreachable!("GrantSegments always responds with Segment, got {other:?}"),
    }
}

/// Withdraws `segment` from the region named `region` on behalf of epoch `by_epoch`
/// (`PoolInput::WithdrawSegment`), as the thread withdraws it and a replay acts on its record:
/// the pool's response, or a refusal for a region the pool does not name.
pub(crate) fn withdraw(
    pool: &mut BufferPool,
    region: &str,
    segment: Segment,
    by_epoch: Option<u64>,
) -> Result<(), String> {
    let Some(number) = pool.region_number(region) else {
        return Err(format!("no region {region}"));
    };
    match step(
        pool,
        PoolInput::WithdrawSegment {
            region: number,
            segment,
            by_epoch,
        },
    ) {
        Some(PoolOutput::Segment(result)) => result,
        other => unreachable!("WithdrawSegment always responds with Segment, got {other:?}"),
    }
}

/// Acts on an input as the buffer pool's thread does: the replay's pool and
/// the enumeration's are driven by the same inputs the thread records. An
/// unreadable request is responded to by the thread and changes nothing. The revocations the
/// pool asked and that no input answered yet wait in `held`: an answer is made from the
/// revocation it answers, as the server makes it. So do the tokens of what the pool asked its
/// allocators, taken after every input: a reply consumes the token it names, and one that names
/// none changes nothing; a session that closes leaves its questions unanswered and ends its
/// moves unfinished.
///
/// Returns the pool's response to an input that has one (an `Open`, a grant, a
/// withdrawal): admitted, or refused and why, having changed nothing.
///
/// # Errors
///
/// Fails on an image that is not one, and on an answer to a revocation the pool did not ask.
pub(crate) fn apply(
    pool: &mut BufferPool,
    held: &mut Held,
    input: &Input,
) -> Result<Option<Result<(), String>>, String> {
    let response = act(pool, held, input)?;
    held.take_asked(pool);
    Ok(response)
}

fn act(
    pool: &mut BufferPool,
    held: &mut Held,
    input: &Input,
) -> Result<Option<Result<(), String>>, String> {
    let revoking = &mut held.revoking;
    match input {
        Input::Image(image) => {
            let (restored, outstanding) =
                super::serde_image::from_slice(image).map_err(|error| error.to_string())?;
            *pool = restored;
            held.gate.take(PoolGateInput::ResetQuestions);
            held.outstanding = Outstanding::default();
            held.revoking.clear();
            held.outstanding.resume(&mut held.gate, outstanding);
        }
        Input::Open(client, open, _) => {
            let admitted = match step(
                pool,
                PoolInput::Admit {
                    client: *client,
                    open: open.clone(),
                },
            ) {
                Some(PoolOutput::Admitted(result)) => result,
                other => unreachable!("Admit always responds with Admitted, got {other:?}"),
            };
            return Ok(Some(admitted.map(|_| ())));
        }
        Input::Close(client, budget) => {
            Machine::take(
                pool,
                PoolInput::Close {
                    client: *client,
                    budget: *budget,
                },
            );
            held.take_asked(pool);
            for ended in held.outstanding.close(&mut held.gate, *client) {
                Machine::take(pool, ended);
            }
        }
        Input::Request(queue, budget, record) => match Request::decode(record) {
            Ok((_, request)) if Outstanding::replies(&request) => {
                if let Some(reply) = held.outstanding.reply(&mut held.gate, *queue, request) {
                    Machine::take(pool, reply);
                }
            }
            Ok((id, request)) => take(
                pool,
                &mut held.gate,
                &mut held.outstanding,
                PoolInput::Request {
                    queue: *queue,
                    id,
                    request,
                    budget: *budget,
                },
            ),
            Err(_) => {}
        },
        Input::StepMaintenance(budget) => {
            Machine::take(pool, PoolInput::StepMaintenance { budget: *budget });
        }
        Input::Completed(client, group, value) => Machine::take(
            pool,
            PoolInput::Advance {
                client: *client,
                group: *group,
                completed: *value,
            },
        ),
        Input::Tick(now) => {
            let _ = step(pool, PoolInput::Tick(*now));
        }
        Input::Start(_) => {}
        Input::Done((queue, request), tokens) => {
            let _ = step(
                pool,
                PoolInput::Done {
                    queue: *queue,
                    request: *request,
                    tokens: *tokens,
                },
            );
        }
        Input::Ended((queue, request), ok) => {
            let _ = step(
                pool,
                PoolInput::Ended {
                    queue: *queue,
                    request: *request,
                    ok: *ok,
                },
            );
        }
        Input::Lost((queue, request)) => {
            let _ = step(
                pool,
                PoolInput::Lost {
                    queue: *queue,
                    request: *request,
                },
            );
        }
        Input::Publish(epoch) => {
            let _ = step(pool, PoolInput::CommitUpdate(*epoch));
        }
        Input::RollBack(epoch, budget) => {
            let _ = step(
                pool,
                PoolInput::RollBack {
                    epoch: *epoch,
                    budget: *budget,
                },
            );
        }
        Input::Hold(holder, keys) => {
            let _ = step(
                pool,
                PoolInput::Hold {
                    holder: *holder,
                    keys: keys.clone(),
                },
            );
        }
        Input::ReleaseHolds(holder) => {
            let _ = step(pool, PoolInput::ReleaseHolds(*holder));
        }
        Input::Grant(region, first, run, by_epoch, _) => {
            return Ok(Some(grant(pool, region, *first, run, *by_epoch)));
        }
        Input::Withdraw(region, segment, by_epoch, _) => {
            return Ok(Some(withdraw(pool, region, *segment, *by_epoch)));
        }
        Input::Borrow(peer, client, owner) => {
            let _ = step(
                pool,
                PoolInput::Borrow {
                    peer: *peer,
                    client: *client,
                    owner: *owner,
                },
            );
        }
        Input::BorrowFollow(peer, client, owner) => {
            let _ = step(
                pool,
                PoolInput::BorrowFollow {
                    peer: *peer,
                    client: *client,
                    owner: *owner,
                },
            );
        }
        Input::FollowRemoteBatch((queue, request), positions) => {
            let _ = step(
                pool,
                PoolInput::FollowBatch {
                    queue: *queue,
                    request: *request,
                    positions: positions.clone(),
                },
            );
        }
        Input::FollowRemoteEnded((queue, request)) => {
            let _ = step(
                pool,
                PoolInput::FollowEnded {
                    queue: *queue,
                    request: *request,
                },
            );
        }
        Input::GiveBack(client, owner) => {
            let input = if pool.has_transfer(*client, *owner) {
                PoolInput::ReturnTransfer {
                    client: *client,
                    owner: *owner,
                }
            } else {
                PoolInput::GiveBack {
                    client: *client,
                    owner: *owner,
                }
            };
            let _ = step(pool, input);
        }
        Input::TransferLend(client, owner, to) => {
            let _ = step(
                pool,
                PoolInput::TransferLend {
                    client: *client,
                    owner: *owner,
                    to: *to,
                },
            );
        }
        Input::ReleaseBorrows(peer, lend) => {
            let _ = step(
                pool,
                PoolInput::ReleaseBorrows {
                    peer: *peer,
                    lend: *lend,
                },
            );
        }
        Input::BorrowerGone(peer) => revoking.extend(step_borrower_gone(pool, *peer)),
        Input::Revoked(peer, lend) => {
            let asked = revoking
                .iter()
                .position(|revoke| revoke.peer() == *peer && revoke.lend() == *lend)
                .ok_or_else(|| {
                    format!(
                        "an answer to a revocation of the borrow of {}.{} by {peer} the pool did \
                         not ask",
                        lend.0, lend.1.0
                    )
                })?;
            let _ = step(pool, PoolInput::Revoked(revoking.remove(asked).revoked()));
        }
        // The server retires only a region the pool names.
        Input::RetireRegion(region, budget) => {
            if let Some(number) = pool.region_number(region) {
                let _ = step(
                    pool,
                    PoolInput::RetireRegion {
                        region: number,
                        budget: *budget,
                    },
                );
            }
        }
        Input::AttachHost(client, attach) => {
            match step(
                pool,
                PoolInput::AttachHost {
                    client: *client,
                    attach: attach.clone(),
                },
            ) {
                Some(PoolOutput::HostAttached(result)) => {
                    result?;
                }
                other => {
                    unreachable!("AttachHost always responds with HostAttached, got {other:?}")
                }
            }
        }
        Input::DetachHost(client, region, budget) => {
            if let Some(number) = pool.region_number(region) {
                let _ = step(
                    pool,
                    PoolInput::DetachHost {
                        client: *client,
                        region: number,
                        budget: *budget,
                    },
                );
            }
        }
        // The server reserves and grows only a region the pool names.
        Input::ReserveHost(client, region, units) => {
            if let Some(number) = pool.region_number(region) {
                match step(
                    pool,
                    PoolInput::ReserveHost {
                        client: *client,
                        region: number,
                        units: *units,
                    },
                ) {
                    Some(PoolOutput::HostReserved(result)) => {
                        result?;
                    }
                    other => {
                        unreachable!("ReserveHost always responds with HostReserved, got {other:?}")
                    }
                }
            }
        }
        Input::GrowHost(client, region, units) => {
            if let Some(number) = pool.region_number(region) {
                let _ = step(
                    pool,
                    PoolInput::GrowHost {
                        client: *client,
                        region: number,
                        units: *units,
                    },
                );
            }
        }
        Input::EndReservation(client, reservation) => {
            let _ = step(
                pool,
                PoolInput::EndReservation {
                    client: *client,
                    reservation: *reservation,
                },
            );
        }
    }
    Ok(None)
}

/// The inputs a pool's thread acted on since the pool's snapshot, as the trace's records, in the
/// order the thread acted on them; taken in batches while the pool serves ([`Log::take`]) and
/// closed at the boundary ([`Log::close`]).
pub(crate) struct Log {
    records: Vec<u8>,
    /// The clock as the pool was last told it, and as the log last recorded it, in nanoseconds of
    /// the host's monotonic clock.
    clock: (u64, u64),
}

impl Log {
    /// The log of `pool` from its present state on: the snapshot taken with it is the image the
    /// log's records go on from.
    pub(crate) fn start(pool: &BufferPool) -> Self {
        Self {
            records: Vec::new(),
            clock: (pool.now(), pool.now()),
        }
    }

    /// Appends an input, after the clock when the pool was told a later time since the log last
    /// recorded it.
    ///
    /// # Errors
    ///
    /// Fails when the input has no record (a field too long for one).
    pub(crate) fn record(&mut self, input: &Input) -> io::Result<()> {
        if let Input::Tick(now) = input {
            self.clock = (*now, *now);
        } else {
            self.pending_tick()?;
        }
        let (kind, body) = input.encode()?;
        frame(&mut self.records, kind, &body)?;
        Ok(())
    }

    /// The pool was told the time and no deadline passed: the log records it before the next
    /// input, or at the boundary.
    pub(crate) fn clock(&mut self, now: u64) {
        self.clock.0 = now;
    }

    /// The records appended since the last batch was taken.
    pub(crate) fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.records)
    }

    /// Closes the log at the boundary: the tick the pool was told and no input followed is
    /// recorded, and the records since the last batch are returned.
    ///
    /// # Errors
    ///
    /// Fails as [`Log::record`] does.
    pub(crate) fn close(mut self) -> io::Result<Vec<u8>> {
        self.pending_tick()?;
        Ok(self.records)
    }

    fn pending_tick(&mut self) -> io::Result<()> {
        if self.clock.0 != self.clock.1 {
            self.clock.1 = self.clock.0;
            let (kind, body) = Input::Tick(self.clock.0).encode()?;
            debug_assert_eq!(kind, TICK);
            frame(&mut self.records, kind, &body)?;
        }
        Ok(())
    }
}

/// The successor's pool from a snapshot ([`Log::start`]) in image format `format`: the image
/// restored, with the tokens of what its ledgers asked held as the thread holds them, and its
/// deadlines set from the settings both processes serve with, `limits` in nanoseconds
/// ([`super::limits`]).
///
/// # Errors
///
/// Fails on an unsupported format or an image that does not read as a pool's.
pub(crate) fn restore_format(
    image: &[u8],
    format: u32,
    limits: (u64, u64),
) -> Result<(BufferPool, Held), String> {
    let (mut pool, outstanding) = if super::FORMATS.speaks(format) {
        super::serde_image::from_slice(image).map_err(|error| error.to_string())?
    } else {
        return Err(format!(
            "the buffer pools' image is of format {format}; this build reads formats {}",
            super::FORMATS
        ));
    };
    Machine::take(
        &mut pool,
        PoolInput::SetDeadlines {
            transfer_ns: limits.0,
            put_ns: limits.1,
        },
    );
    let mut held = Held::default();
    held.outstanding.resume(&mut held.gate, outstanding);
    Ok((pool, held))
}

/// The successor's pool from a snapshot ([`Log::start`]) in this build's newest image format.
///
/// # Errors
///
/// Fails on an image that does not read as a pool's.
#[cfg(test)]
pub(crate) fn restore(image: &[u8], limits: (u64, u64)) -> Result<(BufferPool, Held), String> {
    restore_format(image, super::FORMATS.newest(), limits)
}

/// Acts on a batch of a pool's log (`records`, [`Log::take`] or [`Log::close`]) as the
/// predecessor's thread acted on it, and discards what the inputs caused outside the pool
/// ([`discard_effects`]). Returns how many inputs it replayed.
///
/// # Errors
///
/// Fails on a record that does not read as an input, where [`apply`] fails, and where the pool
/// answers an `Open`, a grant or a withdrawal otherwise than the predecessor's pool answered it:
/// the two pools differ from that input on.
pub(crate) fn replay(
    pool: &mut BufferPool,
    held: &mut Held,
    records: &[u8],
) -> Result<u64, String> {
    let mut replayed = 0;
    for (at, kind, body) in frames(records)? {
        let input = Input::decode(kind, body)
            .map_err(|error| format!("the logged input at byte {at}: {error}"))?;
        let response = apply(pool, held, &input)
            .map_err(|error| format!("the logged input at byte {at}: {error}"))?;
        if let (Some(recorded), Some(replayed)) = (input.response(), &response)
            && recorded != replayed
        {
            return Err(format!(
                "the logged input at byte {at}: the predecessor's pool answered {recorded:?}, \
                 the replayed pool {replayed:?}"
            ));
        }
        discard_effects(pool, held);
        replayed += 1;
    }
    Ok(replayed)
}

/// Discards what the pool's inputs caused outside the pool, which happened in the process that
/// first acted on them: the completions written to the queue pairs, the completions that stated
/// what the pool asked its allocators (their tokens stay in `held`), the tasks started and
/// stopped and the pool's spans.
pub(crate) fn discard_effects(pool: &mut BufferPool, held: &mut Held) {
    while pool.next_completion().is_some() {}
    held.asked.clear();
    while pool.next_started().is_some() {}
    while pool.next_stopped().is_some() {}
    while pool.next_span().is_some() {}
    while pool.next_response().is_some() {}
}
