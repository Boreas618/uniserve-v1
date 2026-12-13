//! The buffer pool's trace.
//!
//! The buffer pool is deterministic in its inputs, so the trace of its inputs
//! is the trace of everything it did. The buffer pool's thread appends every
//! input it acts on, in the order it acts, to a buffered file of its own per
//! deployment (`Trace`): the pool it starts from, as the pool's image (an
//! empty pool, or the pool a restart in place passed on); each session
//! opened with its `Open`, and each session closed; each request taken, with
//! its queue pair and its record as it arrived; each value of a `completed`
//! word it read and acted on; the clock, when a tick passed a deadline and
//! before any input that follows a change of the clock, since the clock sets
//! the deadlines of the tasks that start; each task passed to whoever runs
//! it, each key a task reports done, each task's end and each task whose
//! executor was lost before its end; and what else the
//! server tells the pool: an update committed or rolled
//! back, a KV program move's holds, a run of segments granted or a segment withdrawn. An `Open`,
//! a grant and a withdrawal are recorded with the pool's response to them,
//! admitted or refused with the refusal's text, which a replay holds its own
//! response to. A second file beside it keeps every completion the pool
//! produced, in the order it produced them.
//!
//! A record is a kind byte, the length of its body as a little-endian `u32`,
//! and the body: little-endian fields, a request or a completion as the
//! record of [`storage::runtime`] it arrived or left as, and an `Open` and a
//! pool's image in MessagePack. The replay reads it back (`super::replay`, with
//! the crate's `verification` feature); an exec's successor reads the same records from the
//! pool's log (`super::log`).

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use storage::protocol::{Key, Segment};
use storage::runtime::{Completion, GroupId, HostAttachment, Open, OwnerId, RequestId};

use super::{BufferPool, ClientId, QueueId};

/// A task: the queue pair and the number of the request that started it.
pub(super) type Task = (QueueId, RequestId);

// The kinds of the records of a trace's inputs.
// Retired kinds (never reused): 1, 2 (legacy unbudgeted CLOSE), 3 (legacy unbudgeted REQUEST),
// 9, 11 (legacy unbudgeted ROLL_BACK), 14, 15, 17, 22 (a grant without the epoch it was made on
// behalf of), 23 (a withdrawal without that epoch), 25, 29 (legacy unbudgeted RETIRE_REGION),
// 31 (legacy unbudgeted DETACH_HOST), 33 (a cross-host follow's announced blocks without the
// request positions a lent block holds).
pub(super) const IMAGE: u8 = 0;
pub(super) const COMPLETED: u8 = 4;
pub(super) const TICK: u8 = 5;
pub(super) const START: u8 = 6;
pub(super) const DONE: u8 = 7;
pub(super) const ENDED: u8 = 8;
pub(super) const PUBLISH: u8 = 10;
pub(super) const HOLD: u8 = 12;
pub(super) const RELEASE_HOLDS: u8 = 13;
/// The kind of the records of the completions beside the inputs.
pub(super) const COMPLETION: u8 = 16;
pub(super) const BORROW: u8 = 18;
pub(super) const GIVE_BACK: u8 = 19;
pub(super) const RELEASE_BORROWS: u8 = 20;
// An `Open` with the pool's response.
pub(super) const OPEN: u8 = 21;
/// The kind of the records that state the host's real-time clock beside the pool's monotonic
/// one: no input, but what places a trace's inputs on one time line with other hosts' traces and
/// other processes' records (`super::plane`). A replay skips them.
pub(crate) const CLOCK: u8 = 24;
pub(super) const LOST: u8 = 26;
/// The kind of the records of a peer's connection that closed, whose borrows the pool holds
/// for their revocation from then on, and of the answer to one of those revocations.
pub(super) const BORROWER_GONE: u8 = 27;
pub(super) const REVOKED: u8 = 28;
pub(super) const ATTACH_HOST: u8 = 30;
pub(super) const BORROW_FOLLOW: u8 = 32;
pub(super) const FOLLOW_REMOTE_ENDED: u8 = 34;
pub(super) const STEP_MAINTENANCE: u8 = 35;
pub(super) const CLOSE: u8 = 36;
pub(super) const REQUEST: u8 = 37;
pub(super) const ROLL_BACK: u8 = 38;
pub(super) const RETIRE_REGION: u8 = 39;
pub(super) const DETACH_HOST: u8 = 40;
// A grant and a withdrawal with the epoch they were made on behalf of and the pool's response.
pub(super) const GRANT: u8 = 41;
pub(super) const WITHDRAW: u8 = 42;
pub(super) const RESERVE_HOST: u8 = 43;
pub(super) const GROW_HOST: u8 = 44;
pub(super) const END_RESERVATION: u8 = 45;
pub(super) const FOLLOW_REMOTE_BATCH: u8 = 46;
/// A lend transferred to the session that imports it.
pub(super) const TRANSFER_LEND: u8 = 47;

/// An input the buffer pool's thread acts on, as a trace records it.
pub(crate) enum Input {
    /// The pool the trace goes on from, as its image.
    Image(Vec<u8>),
    /// A session's `Open`, with the pool's response: admitted, or refused and why.
    Open(ClientId, Open, Result<(), String>),
    /// Close session `ClientId`, advancing closing-region eviction by up to `usize` entries
    /// inline ([`BufferPool::end_budgeted`]).
    Close(ClientId, usize),
    /// A request's record as it arrived on its queue pair, readable or not, with inline
    /// maintenance work bounded by `usize` entries ([`BufferPool::take_budgeted`]).
    Request(QueueId, usize, Vec<u8>),
    /// Advance queued bounded maintenance work by up to `usize.max(1)` entries
    /// ([`BufferPool::step_maintenance`]).
    StepMaintenance(usize),
    /// A value of a group's `completed` word.
    Completed(ClientId, GroupId, u64),
    /// The host's monotonic clock, in nanoseconds.
    Tick(u64),
    /// The pool passed a task to whoever runs it. The pool does not act on
    /// it; a replay checks that its pool started the same task.
    Start(Task),
    /// A task's next key is done, with the tokens its block holds.
    Done(Task, u16),
    Ended(Task, bool),
    /// A task's executor was lost before it reported the task's end.
    Lost(Task),
    /// The update of an epoch on trial is committed, or rolled back with inline sweep budget
    /// `usize` ([`BufferPool::roll_back_budgeted`]).
    Publish(u64),
    RollBack(u64, usize),
    /// A move of the KV program, by its holder number, holds host copies, or lets go of them.
    Hold(u64, Vec<Key>),
    ReleaseHolds(u64),
    /// A run of consecutive segments of a region, by the region's name,
    /// granted from its first unit with each segment's units, or a segment
    /// withdrawn; each with the epoch it was made on behalf of (`None` for none) and the pool's
    /// response, as [`BufferPool::grant_segments`] and [`BufferPool::withdraw_segment`] gave it.
    Grant(
        String,
        u32,
        Vec<(Segment, u32)>,
        Option<u64>,
        Result<(), String>,
    ),
    Withdraw(String, Segment, Option<u64>, Result<(), String>),
    /// Another host's server, by its connection, borrows the lend of a session's owner.
    Borrow(u64, ClientId, OwnerId),
    /// Another host's server, by its connection, opens a streaming follow of a running owner.
    BorrowFollow(u64, ClientId, OwnerId),
    /// A cross-host streaming follow delivered the blocks its lender newly committed for a
    /// receiver follow task: `(class, position, positions)`, each block's position in the lender's
    /// table and the request positions one lent block of its class holds.
    FollowRemoteBatch(Task, Vec<(u8, u32, u32)>),
    /// A cross-host streaming follow ended for a receiver follow task.
    FollowRemoteEnded(Task),
    /// The lend of a session's owner ends, or the transfer of it to its importer ends.
    GiveBack(ClientId, OwnerId),
    /// The lend of a session's owner, which lies in host memory as a whole, is transferred to
    /// the session that imports it ([`BufferPool::transfer_lend`]).
    TransferLend(ClientId, OwnerId, ClientId),
    /// A connection returned its borrow of a session's owner's lend.
    ReleaseBorrows(u64, (ClientId, OwnerId)),
    /// A connection that held borrows closed: the pool asks for their revocations.
    BorrowerGone(u64),
    /// The revocation of a connection's borrow of a session's owner's lend is answered.
    Revoked(u64, (ClientId, OwnerId)),
    /// The host region of this name, which no session names, is retired with inline eviction
    /// budget `usize` ([`BufferPool::retire_region_budgeted`]): new host storage did not fit
    /// what the host admits.
    RetireRegion(String, usize),
    /// A temporary switch-time host region attached to open session `client`
    /// ([`BufferPool::attach_host`]).
    AttachHost(ClientId, HostAttachment),
    /// A host region detached from open session `client` with inline eviction budget `usize`
    /// ([`BufferPool::detach_host_budgeted`]).
    DetachHost(ClientId, String, usize),
    /// Open session `client` reserves this many units of the host region of this name
    /// ([`BufferPool::reserve_host`]); the pool numbers the reservation as it did then.
    ReserveHost(ClientId, String, u32),
    /// The host region of this name of open session `client` grows by this many units
    /// ([`BufferPool::grow_host`]).
    GrowHost(ClientId, String, u32),
    /// Open session `client` ends its reservation of this number
    /// ([`BufferPool::end_reservation`]).
    EndReservation(ClientId, u64),
}

/// The directory the traces of the node `node` are recorded in under `directory`, the one a
/// deployment names (`storage_config.buffer_pool_trace`): a directory per node, by its name in the
/// deployment, so that the Storage Servers of a deployment's several nodes record into one shared
/// directory apart, whatever their machines' host names.
pub fn node_directory(directory: &std::path::Path, node: &str) -> std::path::PathBuf {
    directory.join(node)
}

impl Input {
    /// The pool's response the record states for an input that has one: an `Open`, a grant and
    /// a withdrawal. A replay holds the response its own pool gives to it.
    pub(crate) fn response(&self) -> Option<&Result<(), String>> {
        match self {
            Self::Open(_, _, response)
            | Self::Grant(.., response)
            | Self::Withdraw(.., response) => Some(response),
            _ => None,
        }
    }

    /// The kind and the body of the input's record.
    pub(super) fn encode(&self) -> io::Result<(u8, Vec<u8>)> {
        let mut body = Vec::new();
        let kind = match self {
            Self::Image(image) => {
                body.extend_from_slice(image);
                IMAGE
            }
            Self::Open(client, open, response) => {
                body.extend_from_slice(&client.to_le_bytes());
                responded(&mut body, response)?;
                body.extend(rmp_serde::to_vec(open).map_err(io::Error::other)?);
                OPEN
            }
            Self::Close(client, budget) => {
                body.extend_from_slice(&client.to_le_bytes());
                budgeted(&mut body, *budget);
                CLOSE
            }
            Self::Request(queue, budget, record) => {
                queued(&mut body, *queue);
                budgeted(&mut body, *budget);
                body.extend_from_slice(record);
                REQUEST
            }
            Self::StepMaintenance(budget) => {
                budgeted(&mut body, *budget);
                STEP_MAINTENANCE
            }
            Self::Completed(client, group, value) => {
                body.extend_from_slice(&client.to_le_bytes());
                body.push(group.0);
                body.extend_from_slice(&value.to_le_bytes());
                COMPLETED
            }
            Self::Tick(now) => {
                body.extend_from_slice(&now.to_le_bytes());
                TICK
            }
            Self::Start(task) => {
                tasked(&mut body, *task);
                START
            }
            Self::Done(task, tokens) => {
                tasked(&mut body, *task);
                body.extend_from_slice(&tokens.to_le_bytes());
                DONE
            }
            Self::Ended(task, ok) => {
                tasked(&mut body, *task);
                body.push(u8::from(*ok));
                ENDED
            }
            Self::Lost(task) => {
                tasked(&mut body, *task);
                LOST
            }
            Self::Publish(epoch) => {
                body.extend_from_slice(&epoch.to_le_bytes());
                PUBLISH
            }
            Self::RollBack(epoch, budget) => {
                body.extend_from_slice(&epoch.to_le_bytes());
                budgeted(&mut body, *budget);
                ROLL_BACK
            }
            Self::Hold(holder, keys) => {
                body.extend_from_slice(&holder.to_le_bytes());
                keys.iter().for_each(|key| body.extend_from_slice(&key.0));
                HOLD
            }
            Self::ReleaseHolds(holder) => {
                body.extend_from_slice(&holder.to_le_bytes());
                RELEASE_HOLDS
            }
            // The first unit, the run's length as a `u32`, each segment with its units.
            Self::Grant(region, first, run, by_epoch, response) => {
                let length = u32::try_from(run.len()).map_err(io::Error::other)?;
                body.extend_from_slice(&first.to_le_bytes());
                body.extend_from_slice(&length.to_le_bytes());
                for &(segment, units) in run {
                    segmented(&mut body, segment);
                    body.extend_from_slice(&units.to_le_bytes());
                }
                epoched(&mut body, *by_epoch);
                responded(&mut body, response)?;
                body.extend_from_slice(region.as_bytes());
                GRANT
            }
            Self::Withdraw(region, segment, by_epoch, response) => {
                segmented(&mut body, *segment);
                epoched(&mut body, *by_epoch);
                responded(&mut body, response)?;
                body.extend_from_slice(region.as_bytes());
                WITHDRAW
            }
            Self::Borrow(peer, client, owner) => {
                body.extend_from_slice(&peer.to_le_bytes());
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&owner.0.to_le_bytes());
                BORROW
            }
            Self::BorrowFollow(peer, client, owner) => {
                body.extend_from_slice(&peer.to_le_bytes());
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&owner.0.to_le_bytes());
                BORROW_FOLLOW
            }
            Self::FollowRemoteBatch((queue, request), positions) => {
                body.extend_from_slice(&queue.0.to_le_bytes());
                body.extend_from_slice(&queue.1.to_le_bytes());
                body.extend_from_slice(&request.0.to_le_bytes());
                let count = u32::try_from(positions.len()).map_err(io::Error::other)?;
                body.extend_from_slice(&count.to_le_bytes());
                for &(class, position, lent) in positions {
                    body.push(class);
                    body.extend_from_slice(&position.to_le_bytes());
                    body.extend_from_slice(&lent.to_le_bytes());
                }
                FOLLOW_REMOTE_BATCH
            }
            Self::FollowRemoteEnded((queue, request)) => {
                body.extend_from_slice(&queue.0.to_le_bytes());
                body.extend_from_slice(&queue.1.to_le_bytes());
                body.extend_from_slice(&request.0.to_le_bytes());
                FOLLOW_REMOTE_ENDED
            }
            Self::GiveBack(client, owner) => {
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&owner.0.to_le_bytes());
                GIVE_BACK
            }
            Self::TransferLend(client, owner, to) => {
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&owner.0.to_le_bytes());
                body.extend_from_slice(&to.to_le_bytes());
                TRANSFER_LEND
            }
            Self::ReleaseBorrows(peer, (client, owner)) => {
                body.extend_from_slice(&peer.to_le_bytes());
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&owner.0.to_le_bytes());
                RELEASE_BORROWS
            }
            Self::BorrowerGone(peer) => {
                body.extend_from_slice(&peer.to_le_bytes());
                BORROWER_GONE
            }
            Self::Revoked(peer, (client, owner)) => {
                body.extend_from_slice(&peer.to_le_bytes());
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&owner.0.to_le_bytes());
                REVOKED
            }
            Self::RetireRegion(region, budget) => {
                budgeted(&mut body, *budget);
                body.extend_from_slice(region.as_bytes());
                RETIRE_REGION
            }
            Self::AttachHost(client, attach) => {
                body.extend_from_slice(&client.to_le_bytes());
                rmp_serde::encode::write(&mut body, attach).map_err(io::Error::other)?;
                ATTACH_HOST
            }
            Self::DetachHost(client, region, budget) => {
                body.extend_from_slice(&client.to_le_bytes());
                budgeted(&mut body, *budget);
                body.extend_from_slice(region.as_bytes());
                DETACH_HOST
            }
            Self::ReserveHost(client, region, units) | Self::GrowHost(client, region, units) => {
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&units.to_le_bytes());
                body.extend_from_slice(region.as_bytes());
                if matches!(self, Self::ReserveHost(..)) {
                    RESERVE_HOST
                } else {
                    GROW_HOST
                }
            }
            Self::EndReservation(client, reservation) => {
                body.extend_from_slice(&client.to_le_bytes());
                body.extend_from_slice(&reservation.to_le_bytes());
                END_RESERVATION
            }
        };
        Ok((kind, body))
    }
}

fn queued(body: &mut Vec<u8>, queue: QueueId) {
    body.extend_from_slice(&queue.0.to_le_bytes());
    body.extend_from_slice(&queue.1.to_le_bytes());
}

fn budgeted(body: &mut Vec<u8>, budget: usize) {
    let encoded = u64::try_from(budget).unwrap_or(u64::MAX);
    body.extend_from_slice(&encoded.to_le_bytes());
}

fn tasked(body: &mut Vec<u8>, task: Task) {
    queued(body, task.0);
    body.extend_from_slice(&task.1.0.to_le_bytes());
}

/// The pool's response to an input: a byte, 0 when it admitted it, else 1
/// followed by the refusal's length as a little-endian `u32` and its UTF-8 text.
fn responded(body: &mut Vec<u8>, response: &Result<(), String>) -> io::Result<()> {
    match response {
        Ok(()) => body.push(0),
        Err(refusal) => {
            let length = u32::try_from(refusal.len()).map_err(io::Error::other)?;
            body.push(1);
            body.extend_from_slice(&length.to_le_bytes());
            body.extend_from_slice(refusal.as_bytes());
        }
    }
    Ok(())
}

/// The epoch an input was made on behalf of: a byte, 0 for none, else 1 followed by the epoch
/// as a little-endian `u64`.
fn epoched(body: &mut Vec<u8>, by_epoch: Option<u64>) {
    match by_epoch {
        None => body.push(0),
        Some(epoch) => {
            body.push(1);
            body.extend_from_slice(&epoch.to_le_bytes());
        }
    }
}

fn segmented(body: &mut Vec<u8>, segment: Segment) {
    body.extend_from_slice(&segment.epoch.to_le_bytes());
    body.extend_from_slice(&segment.ordinal.to_le_bytes());
}

/// Appends a record; returns its bytes.
pub(super) fn frame(file: &mut impl Write, kind: u8, body: &[u8]) -> io::Result<u64> {
    let length = u32::try_from(body.len()).map_err(io::Error::other)?;
    file.write_all(&[kind])?;
    file.write_all(&length.to_le_bytes())?;
    file.write_all(body)?;
    Ok(5 + u64::from(length))
}

impl Input {
    /// The input of a record of the kind `kind` with the body `body`.
    pub(crate) fn decode(kind: u8, mut body: &[u8]) -> Result<Self, String> {
        let body = &mut body;
        let input = match kind {
            IMAGE => Self::Image(rest(body)),
            OPEN => {
                let client = u32::from_le_bytes(field(body)?);
                let response = response(body)?;
                let open = rmp_serde::from_slice(&rest(body)).map_err(|error| error.to_string())?;
                Self::Open(client, open, response)
            }
            CLOSE => Self::Close(u32::from_le_bytes(field(body)?), budget(body)?),
            REQUEST => Self::Request(queue(body)?, budget(body)?, rest(body)),
            STEP_MAINTENANCE => Self::StepMaintenance(budget(body)?),
            COMPLETED => Self::Completed(
                u32::from_le_bytes(field(body)?),
                GroupId(u8::from_le_bytes(field(body)?)),
                u64::from_le_bytes(field(body)?),
            ),
            TICK => Self::Tick(u64::from_le_bytes(field(body)?)),
            START => Self::Start(task(body)?),
            DONE => Self::Done(task(body)?, u16::from_le_bytes(field(body)?)),
            ENDED => Self::Ended(task(body)?, field::<1>(body)? != [0]),
            LOST => Self::Lost(task(body)?),
            PUBLISH => Self::Publish(u64::from_le_bytes(field(body)?)),
            ROLL_BACK => Self::RollBack(u64::from_le_bytes(field(body)?), budget(body)?),
            HOLD => {
                let holder = u64::from_le_bytes(field(body)?);
                let mut keys = Vec::new();
                while !body.is_empty() {
                    keys.push(Key(field(body)?));
                }
                Self::Hold(holder, keys)
            }
            RELEASE_HOLDS => Self::ReleaseHolds(u64::from_le_bytes(field(body)?)),
            GRANT => {
                let first = u32::from_le_bytes(field(body)?);
                let length = u32::from_le_bytes(field(body)?);
                let mut run = Vec::new();
                for _ in 0..length {
                    run.push((segment(body)?, u32::from_le_bytes(field(body)?)));
                }
                let by_epoch = epoch(body)?;
                let response = response(body)?;
                Self::Grant(named(body)?, first, run, by_epoch, response)
            }
            WITHDRAW => {
                let segment = segment(body)?;
                let by_epoch = epoch(body)?;
                let response = response(body)?;
                Self::Withdraw(named(body)?, segment, by_epoch, response)
            }
            BORROW => Self::Borrow(
                u64::from_le_bytes(field(body)?),
                u32::from_le_bytes(field(body)?),
                OwnerId(u64::from_le_bytes(field(body)?)),
            ),
            BORROW_FOLLOW => Self::BorrowFollow(
                u64::from_le_bytes(field(body)?),
                u32::from_le_bytes(field(body)?),
                OwnerId(u64::from_le_bytes(field(body)?)),
            ),
            FOLLOW_REMOTE_BATCH => {
                let queue = (
                    u32::from_le_bytes(field(body)?),
                    u16::from_le_bytes(field(body)?),
                );
                let request = RequestId(u64::from_le_bytes(field(body)?));
                let count = u32::from_le_bytes(field(body)?) as usize;
                let mut positions = Vec::with_capacity(count);
                for _ in 0..count {
                    let class = field::<1>(body)?[0];
                    let position = u32::from_le_bytes(field(body)?);
                    let lent = u32::from_le_bytes(field(body)?);
                    positions.push((class, position, lent));
                }
                Self::FollowRemoteBatch((queue, request), positions)
            }
            FOLLOW_REMOTE_ENDED => {
                let queue = (
                    u32::from_le_bytes(field(body)?),
                    u16::from_le_bytes(field(body)?),
                );
                let request = RequestId(u64::from_le_bytes(field(body)?));
                Self::FollowRemoteEnded((queue, request))
            }
            GIVE_BACK => Self::GiveBack(
                u32::from_le_bytes(field(body)?),
                OwnerId(u64::from_le_bytes(field(body)?)),
            ),
            TRANSFER_LEND => Self::TransferLend(
                u32::from_le_bytes(field(body)?),
                OwnerId(u64::from_le_bytes(field(body)?)),
                u32::from_le_bytes(field(body)?),
            ),
            RELEASE_BORROWS | REVOKED => {
                let peer = u64::from_le_bytes(field(body)?);
                let lend = (
                    u32::from_le_bytes(field(body)?),
                    OwnerId(u64::from_le_bytes(field(body)?)),
                );
                if kind == REVOKED {
                    Self::Revoked(peer, lend)
                } else {
                    Self::ReleaseBorrows(peer, lend)
                }
            }
            BORROWER_GONE => Self::BorrowerGone(u64::from_le_bytes(field(body)?)),
            RETIRE_REGION => {
                let limit = budget(body)?;
                Self::RetireRegion(named(body)?, limit)
            }
            ATTACH_HOST => {
                let client = u32::from_le_bytes(field(body)?);
                let attach =
                    rmp_serde::from_slice(&rest(body)).map_err(|error| error.to_string())?;
                Self::AttachHost(client, attach)
            }
            DETACH_HOST => {
                let client = u32::from_le_bytes(field(body)?);
                let limit = budget(body)?;
                Self::DetachHost(client, named(body)?, limit)
            }
            RESERVE_HOST | GROW_HOST => {
                let client = u32::from_le_bytes(field(body)?);
                let units = u32::from_le_bytes(field(body)?);
                let region = named(body)?;
                if kind == RESERVE_HOST {
                    Self::ReserveHost(client, region, units)
                } else {
                    Self::GrowHost(client, region, units)
                }
            }
            END_RESERVATION => Self::EndReservation(
                u32::from_le_bytes(field(body)?),
                u64::from_le_bytes(field(body)?),
            ),
            other => return Err(format!("no input is of the kind {other}")),
        };
        if body.is_empty() {
            Ok(input)
        } else {
            Err("a record has bytes after its last field".into())
        }
    }
}

/// The next `N` bytes of a body.
fn field<const N: usize>(body: &mut &[u8]) -> Result<[u8; N], String> {
    let (head, tail) = body
        .split_first_chunk::<N>()
        .ok_or("a record ends inside a field")?;
    *body = tail;
    Ok(*head)
}

/// The bytes left of a body.
fn rest(body: &mut &[u8]) -> Vec<u8> {
    std::mem::take(body).to_vec()
}

pub(super) fn queue(body: &mut &[u8]) -> Result<QueueId, String> {
    Ok((
        u32::from_le_bytes(field(body)?),
        u16::from_le_bytes(field(body)?),
    ))
}

fn budget(body: &mut &[u8]) -> Result<usize, String> {
    let raw = u64::from_le_bytes(field(body)?);
    Ok(usize::try_from(raw).unwrap_or(usize::MAX))
}

fn task(body: &mut &[u8]) -> Result<Task, String> {
    Ok((queue(body)?, RequestId(u64::from_le_bytes(field(body)?))))
}

fn segment(body: &mut &[u8]) -> Result<Segment, String> {
    Ok(Segment {
        epoch: u64::from_le_bytes(field(body)?),
        ordinal: u32::from_le_bytes(field(body)?),
    })
}

/// The pool's response a record states (`super::trace`'s `responded`).
fn response(body: &mut &[u8]) -> Result<Result<(), String>, String> {
    match field::<1>(body)? {
        [0] => Ok(Ok(())),
        [1] => {
            let length = u32::from_le_bytes(field(body)?) as usize;
            if body.len() < length {
                return Err("a record ends inside a refusal".into());
            }
            let (text, tail) = body.split_at(length);
            *body = tail;
            let refusal = String::from_utf8(text.to_vec()).map_err(|error| error.to_string())?;
            Ok(Err(refusal))
        }
        [other] => Err(format!("a response of the kind {other}")),
    }
}

/// The epoch an input was made on behalf of, as [`epoched`] wrote it.
fn epoch(body: &mut &[u8]) -> Result<Option<u64>, String> {
    match field::<1>(body)? {
        [0] => Ok(None),
        [1] => Ok(Some(u64::from_le_bytes(field(body)?))),
        [other] => Err(format!("an epoch of the kind {other}")),
    }
}

fn named(body: &mut &[u8]) -> Result<String, String> {
    String::from_utf8(rest(body)).map_err(|error| error.to_string())
}

/// A record of a file: where it begins, in bytes, its kind and its body.
pub(crate) type Record<'a> = (u64, u8, &'a [u8]);

/// The records of a file.
pub(crate) fn frames(bytes: &[u8]) -> Result<Vec<Record<'_>>, String> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let length = bytes.get(at + 1..at + 5).map(|length| {
            u32::from_le_bytes([length[0], length[1], length[2], length[3]]) as usize
        });
        let body = length.and_then(|length| bytes.get(at + 5..at + 5 + length));
        let Some(body) = body else {
            return Err(format!("the record at byte {at} ends early"));
        };
        found.push((at as u64, bytes[at], body));
        at += 5 + body.len();
    }
    Ok(found)
}

/// The files of the trace of `deployment` in `directory`: its inputs, and
/// the completions beside them. A character of the deployment's name that a
/// file name may not hold safely is `_` there.
pub fn files(directory: &Path, deployment: &str) -> (PathBuf, PathBuf) {
    let name: String = deployment
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || "-_.".contains(character) {
                character
            } else {
                '_'
            }
        })
        .collect();
    (
        directory.join(format!("{name}.inputs")),
        directory.join(format!("{name}.completions")),
    )
}

/// The trace of one deployment's buffer pool, being written: its inputs and,
/// beside them, the completions its pool produced. It writes from the buffer
/// pool's thread, through buffers of its own, never on a step's path.
pub(crate) struct Trace {
    inputs: BufWriter<File>,
    completions: BufWriter<File>,
    /// Where the next record of the inputs begins, in bytes of their file.
    position: u64,
    /// The clock as the pool was last told it, and as the trace last
    /// recorded it.
    clock: (u64, u64),
}

impl Trace {
    /// Starts the trace of `pool`, the pool of `deployment`, in `directory`, the node's
    /// ([`node_directory`]): its files are appended to, and it begins with the pool's image.
    ///
    /// # Errors
    ///
    /// Fails when a file cannot be opened or written.
    pub(crate) fn start(directory: &Path, deployment: &str, pool: &BufferPool) -> io::Result<Self> {
        std::fs::create_dir_all(directory)?;
        let (inputs, completions) = files(directory, deployment);
        let open = |path: &Path| OpenOptions::new().create(true).append(true).open(path);
        let inputs = open(&inputs)?;
        let position = inputs.metadata()?.len();
        let mut trace = Self {
            inputs: BufWriter::new(inputs),
            completions: BufWriter::new(open(&completions)?),
            position,
            clock: (pool.now(), pool.now()),
        };
        let image = super::serde_image::to_newest(pool).map_err(io::Error::other)?;
        trace.record(&Input::Image(image))?;
        // A pool told no time yet (a new one) states no clock to pair with the real time.
        if pool.now() > 0 {
            trace.stamp(pool.now())?;
        }
        Ok(trace)
    }

    /// Appends an input, after the clock when the clock changed since the
    /// trace last recorded it. Returns where the input's record begins.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be written.
    pub(crate) fn record(&mut self, input: &Input) -> io::Result<u64> {
        if let Input::Tick(now) = input {
            self.clock = (*now, *now);
            self.stamp(*now)?;
        } else if self.clock.0 != self.clock.1 {
            self.clock.1 = self.clock.0;
            self.append(&Input::Tick(self.clock.0))?;
            self.stamp(self.clock.0)?;
        }
        self.append(input)
    }

    /// States the real-time clock beside `now`, the pool's monotonic clock as the trace records
    /// it: a record of the kind [`CLOCK`], `now` and the nanoseconds since the Unix epoch, both
    /// little-endian `u64`s.
    fn stamp(&mut self, now: u64) -> io::Result<()> {
        let real = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| {
                u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
            });
        let mut body = now.to_le_bytes().to_vec();
        body.extend_from_slice(&real.to_le_bytes());
        self.position += frame(&mut self.inputs, CLOCK, &body)?;
        Ok(())
    }

    fn append(&mut self, input: &Input) -> io::Result<u64> {
        let (kind, body) = input.encode()?;
        let at = self.position;
        self.position += frame(&mut self.inputs, kind, &body)?;
        Ok(at)
    }

    /// The pool was told the time and no deadline passed: the trace states
    /// the time before the next input.
    pub(crate) fn clock(&mut self, now: u64) {
        self.clock.0 = now;
    }

    /// Appends the completions the pool produced, in order.
    ///
    /// # Errors
    ///
    /// Fails when a record cannot be written.
    pub(crate) fn completed(
        &mut self,
        produced: &[(QueueId, RequestId, Completion)],
    ) -> io::Result<()> {
        for (queue, request, completion) in produced {
            let mut body = Vec::new();
            queued(&mut body, *queue);
            completion.encode(*request, &mut body);
            frame(&mut self.completions, COMPLETION, &body)?;
        }
        Ok(())
    }

    /// Writes out what the trace buffers.
    ///
    /// # Errors
    ///
    /// Fails when a file cannot be written.
    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.inputs.flush()?;
        self.completions.flush()
    }
}

#[cfg(test)]
mod tests {
    use storage::protocol::{Key, Segment};
    use storage::runtime::{GroupId, Open, OwnerId, RequestId, VERSIONS};

    use super::Input;

    /// Every kind of input reads back from its record as it was written, so a replay and an
    /// exec's successor act on what the buffer pool's thread acted on.
    #[test]
    fn every_kind_of_input_reads_back_as_it_was_recorded() {
        let task = ((1, 2), RequestId(3));
        let segment = Segment {
            epoch: 4,
            ordinal: 5,
        };
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 6,
            trial: true,
            regions: Vec::new(),
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: vec![vec![GroupId(0)]],
        };
        let inputs = [
            Input::Image(vec![1, 2, 3]),
            Input::Open(1, open.clone(), Ok(())),
            Input::Open(2, open, Err("a name stated twice".into())),
            Input::Close(1, 0),
            Input::Request((1, 0), 1, vec![9; 12]),
            Input::StepMaintenance(4),
            Input::Completed(1, GroupId(2), 7),
            Input::Tick(8),
            Input::Start(task),
            Input::Done(task, 64),
            Input::Ended(task, true),
            Input::Lost(task),
            Input::Publish(12),
            Input::RollBack(13, 0),
            Input::Hold(14, vec![Key([1; 32]), Key([2; 32])]),
            Input::ReleaseHolds(15),
            Input::Grant(
                "units".into(),
                16,
                vec![(segment, 17), (segment, 2)],
                Some(3),
                Ok(()),
            ),
            Input::Grant(
                "units".into(),
                16,
                vec![(segment, 17)],
                None,
                Err("in the table".into()),
            ),
            Input::Withdraw("units".into(), segment, None, Ok(())),
            Input::Withdraw(
                "units".into(),
                segment,
                Some(3),
                Err("a unit is in a region".into()),
            ),
            Input::Borrow(20, 2, OwnerId(21)),
            Input::BorrowFollow(20, 2, OwnerId(22)),
            Input::FollowRemoteBatch(task, vec![(0, 1, 64), (1, 2, 32)]),
            Input::FollowRemoteEnded(task),
            Input::GiveBack(2, OwnerId(21)),
            Input::TransferLend(2, OwnerId(21), 3),
            Input::ReleaseBorrows(20, (2, OwnerId(21))),
            Input::BorrowerGone(20),
            Input::Revoked(20, (2, OwnerId(21))),
            Input::RetireRegion("host kv 0 0123456789abcdef".into(), 0),
            Input::AttachHost(
                2,
                storage::runtime::HostAttachment {
                    region: storage::runtime::Region {
                        name: "switch-host".into(),
                        tier: storage::runtime::Medium::Host,
                        space: "switch-host".into(),
                        unit_bytes: 64,
                        part_bytes: 64,
                        reserved: 0,
                        units: 4,
                        limit: 4,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    bindings: vec![(0, 1)],
                    parts: vec![(GroupId(0), vec![(0, vec![("h0".into(), 0)])])],
                },
            ),
            Input::DetachHost(2, "switch-host".into(), 0),
            Input::ReserveHost(2, "switch-host".into(), 3),
            Input::GrowHost(2, "switch-host".into(), 2),
            Input::EndReservation(2, 7),
        ];
        let mut kinds = std::collections::BTreeMap::new();
        for input in inputs {
            let (kind, body) = input.encode().unwrap();
            let read = Input::decode(kind, &body).unwrap();
            assert_eq!(read.encode().unwrap(), (kind, body));
            kinds.insert(kind, std::mem::discriminant(&input));
        }
        // Each input has a kind of its own: no two kinds read back as one.
        let distinct: std::collections::HashSet<_> = kinds.values().collect();
        assert_eq!(distinct.len(), kinds.len(), "{kinds:?}");
    }

    /// Retired unbudgeted record kinds (`2/3/11/29/31`) must always fail decoding rather than
    /// silently swallowing leading payload bytes as a budget field across version boundaries.
    #[test]
    fn retired_unbudgeted_record_kinds_are_rejected() {
        let legacy_request_payload = [0u8; 32];
        for (kind, payload) in [
            (2u8, &1u32.to_le_bytes()[..]),
            (3u8, &legacy_request_payload[..]),
            (11u8, &2u64.to_le_bytes()[..]),
            (29u8, b"host kv 0 0123456789abcdef"),
            (31u8, b"\x02\x00\x00\x00switch-host-region"),
        ] {
            let err = Input::decode(kind, payload)
                .err()
                .unwrap_or_else(|| panic!("retired record kind {kind} must fail decoding"));
            assert!(
                err.contains(&format!("kind {kind}")),
                "unexpected error for retired kind {kind}: {err}"
            );
        }
    }
}
