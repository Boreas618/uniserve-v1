//! The buffer pool's trace.
//!
//! The buffer pool is deterministic in its inputs, so the trace of its inputs
//! is the trace of everything it did. The buffer pool's thread appends every
//! input it acts on, in the order it acts, to a buffered file of its own per
//! deployment ([`Trace`]): the pool it starts from, as the pool's image (an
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
//! the crate's `verification` feature).

#[cfg(feature = "verification")]
use std::fs::{File, OpenOptions};
#[cfg(feature = "verification")]
use std::io::{self, BufWriter, Write};
#[cfg(feature = "verification")]
use std::path::{Path, PathBuf};
#[cfg(feature = "verification")]
use std::time::{SystemTime, UNIX_EPOCH};

use storage::protocol::{Key, Segment};
#[cfg(feature = "verification")]
use storage::runtime::Completion;
use storage::runtime::{GroupId, Open, OwnerId, RequestId};

#[cfg(feature = "verification")]
use super::BufferPool;
use super::{ClientId, QueueId};

/// A task: the queue pair and the number of the request that started it.
pub(super) type Task = (QueueId, RequestId);

// The kinds of the records of a trace's inputs.
#[cfg(feature = "verification")]
pub(super) const IMAGE: u8 = 0;
#[cfg(feature = "verification")]
pub(super) const CLOSE: u8 = 2;
#[cfg(feature = "verification")]
pub(super) const REQUEST: u8 = 3;
#[cfg(feature = "verification")]
pub(super) const COMPLETED: u8 = 4;
#[cfg(feature = "verification")]
pub(super) const TICK: u8 = 5;
#[cfg(feature = "verification")]
pub(super) const START: u8 = 6;
#[cfg(feature = "verification")]
pub(super) const DONE: u8 = 7;
#[cfg(feature = "verification")]
pub(super) const ENDED: u8 = 8;
#[cfg(feature = "verification")]
pub(super) const PUBLISH: u8 = 10;
#[cfg(feature = "verification")]
pub(super) const ROLL_BACK: u8 = 11;
#[cfg(feature = "verification")]
pub(super) const HOLD: u8 = 12;
#[cfg(feature = "verification")]
pub(super) const RELEASE_HOLDS: u8 = 13;
/// The kind of the records of the completions beside the inputs.
#[cfg(feature = "verification")]
pub(super) const COMPLETION: u8 = 16;
#[cfg(feature = "verification")]
pub(super) const BORROW: u8 = 18;
#[cfg(feature = "verification")]
pub(super) const GIVE_BACK: u8 = 19;
#[cfg(feature = "verification")]
pub(super) const RELEASE_BORROWS: u8 = 20;
// An `Open`, a grant and a withdrawal with the pool's response.
#[cfg(feature = "verification")]
pub(super) const OPEN: u8 = 21;
#[cfg(feature = "verification")]
pub(super) const GRANT: u8 = 22;
#[cfg(feature = "verification")]
pub(super) const WITHDRAW: u8 = 23;
/// The kind of the records that state the host's real-time clock beside the pool's monotonic
/// one: no input, but what places a trace's inputs on one time line with other hosts' traces and
/// other processes' records (`super::plane`). A replay skips them.
#[cfg(feature = "verification")]
pub(super) const CLOCK: u8 = 24;
/// The kind of the records that mark where the pool's holdings were read for the node's report
/// to the cluster directory (`crate::directory`): no input either, which a replay skips; the data
/// plane's model reads it as the node's report of the state its pool is in there.
#[cfg(feature = "verification")]
pub(super) const HOLDINGS: u8 = 25;
#[cfg(feature = "verification")]
pub(super) const LOST: u8 = 26;
/// The kind of the records of a peer's connection that closed, whose borrows the pool holds
/// for their revocation from then on, and of the answer to one of those revocations.
#[cfg(feature = "verification")]
pub(super) const BORROWER_GONE: u8 = 27;
#[cfg(feature = "verification")]
pub(super) const REVOKED: u8 = 28;
#[cfg(feature = "verification")]
pub(super) const RETIRE_REGION: u8 = 29;

/// An input the buffer pool's thread acts on, as a trace records it.
#[cfg_attr(
    not(feature = "verification"),
    allow(
        dead_code,
        reason = "only encoded when the verification feature is enabled"
    )
)]
pub(crate) enum Input {
    /// The pool the trace goes on from, as its image.
    Image(Vec<u8>),
    /// A session's `Open`, with the pool's response: admitted, or refused and why.
    Open(ClientId, Open, Result<(), String>),
    Close(ClientId),
    /// A request's record as it arrived on its queue pair, readable or not.
    Request(QueueId, Vec<u8>),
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
    /// The update of an epoch on trial is committed, or rolled back.
    Publish(u64),
    RollBack(u64),
    /// A move of the KV program, by its holder number, holds host copies, or lets go of them.
    #[allow(dead_code, reason = "decoded by buffer pool trace replay and tests")]
    Hold(u64, Vec<Key>),
    #[allow(dead_code, reason = "decoded by buffer pool trace replay and tests")]
    ReleaseHolds(u64),
    /// A run of consecutive segments of a region, by the region's name,
    /// granted from its first unit with each segment's units, or a segment
    /// withdrawn; each with the pool's response, as
    /// [`BufferPool::grant_segments`] and [`BufferPool::withdraw_segment`] gave it.
    Grant(String, u32, Vec<(Segment, u32)>, Result<(), String>),
    Withdraw(String, Segment, Result<(), String>),
    /// Another host's server, by its connection, borrows the lend of a session's owner.
    Borrow(u64, ClientId, OwnerId),
    /// The lend of a session's owner ends.
    GiveBack(ClientId, OwnerId),
    /// A connection returned its borrow of a session's owner's lend.
    ReleaseBorrows(u64, (ClientId, OwnerId)),
    /// A connection that held borrows closed: the pool asks for their revocations.
    BorrowerGone(u64),
    /// The revocation of a connection's borrow of a session's owner's lend is answered.
    Revoked(u64, (ClientId, OwnerId)),
    /// The host region of this name, which no session names, is retired
    /// ([`BufferPool::retire_region`]): the host tiers outgrew their share of the host's memory.
    RetireRegion(String),
}

/// The directory the traces of the node `node` are recorded in under `directory`, the one a
/// deployment names (`storage_config.buffer_pool_trace`): a directory per node, by its name in the
/// deployment, so that the Storage Servers of a deployment's several nodes record into one shared
/// directory apart, whatever their machines' host names.
pub fn node_directory(directory: &std::path::Path, node: &str) -> std::path::PathBuf {
    directory.join(node)
}

#[cfg(feature = "verification")]
mod recording {
    use super::*;

    impl Input {
        /// The kind and the body of the input's record.
        fn encode(&self) -> io::Result<(u8, Vec<u8>)> {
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
                Self::Close(client) => {
                    body.extend_from_slice(&client.to_le_bytes());
                    CLOSE
                }
                Self::Request(queue, record) => {
                    queued(&mut body, *queue);
                    body.extend_from_slice(record);
                    REQUEST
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
                Self::Publish(epoch) | Self::RollBack(epoch) => {
                    body.extend_from_slice(&epoch.to_le_bytes());
                    if matches!(self, Self::Publish(_)) {
                        PUBLISH
                    } else {
                        ROLL_BACK
                    }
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
                Self::Grant(region, first, run, response) => {
                    let length = u32::try_from(run.len()).map_err(io::Error::other)?;
                    body.extend_from_slice(&first.to_le_bytes());
                    body.extend_from_slice(&length.to_le_bytes());
                    for &(segment, units) in run {
                        segmented(&mut body, segment);
                        body.extend_from_slice(&units.to_le_bytes());
                    }
                    responded(&mut body, response)?;
                    body.extend_from_slice(region.as_bytes());
                    GRANT
                }
                Self::Withdraw(region, segment, response) => {
                    segmented(&mut body, *segment);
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
                Self::GiveBack(client, owner) => {
                    body.extend_from_slice(&client.to_le_bytes());
                    body.extend_from_slice(&owner.0.to_le_bytes());
                    GIVE_BACK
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
                Self::RetireRegion(region) => {
                    body.extend_from_slice(region.as_bytes());
                    RETIRE_REGION
                }
            };
            Ok((kind, body))
        }
    }

    fn queued(body: &mut Vec<u8>, queue: QueueId) {
        body.extend_from_slice(&queue.0.to_le_bytes());
        body.extend_from_slice(&queue.1.to_le_bytes());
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

    fn segmented(body: &mut Vec<u8>, segment: Segment) {
        body.extend_from_slice(&segment.epoch.to_le_bytes());
        body.extend_from_slice(&segment.ordinal.to_le_bytes());
    }

    /// Appends a record; returns its bytes.
    fn frame(file: &mut impl Write, kind: u8, body: &[u8]) -> io::Result<u64> {
        let length = u32::try_from(body.len()).map_err(io::Error::other)?;
        file.write_all(&[kind])?;
        file.write_all(&length.to_le_bytes())?;
        file.write_all(body)?;
        Ok(5 + u64::from(length))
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
        /// ([`super::node_directory`]): its files are appended to, and it begins with the pool's image.
        ///
        /// # Errors
        ///
        /// Fails when a file cannot be opened or written.
        pub(crate) fn start(
            directory: &Path,
            deployment: &str,
            pool: &BufferPool,
        ) -> io::Result<Self> {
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
            let image = super::super::serde_image::to_vec(pool).map_err(io::Error::other)?;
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

        /// Marks that the pool's holdings were read for the cluster directory, after the inputs
        /// recorded so far: a record of the kind [`HOLDINGS`] with no body.
        ///
        /// # Errors
        ///
        /// Fails when the record cannot be written.
        pub(crate) fn reported(&mut self) -> io::Result<()> {
            self.position += frame(&mut self.inputs, HOLDINGS, &[])?;
            Ok(())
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

        /// Every kind of input reads back from its record as it was written,
        /// so a replay acts on what the buffer pool's thread acted on.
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
                Input::Close(1),
                Input::Request((1, 0), vec![9; 12]),
                Input::Completed(1, GroupId(2), 7),
                Input::Tick(8),
                Input::Start(task),
                Input::Done(task, 64),
                Input::Ended(task, true),
                Input::Lost(task),
                Input::Publish(12),
                Input::RollBack(13),
                Input::Hold(14, vec![Key([1; 32]), Key([2; 32])]),
                Input::ReleaseHolds(15),
                Input::Grant(
                    "units".into(),
                    16,
                    vec![(segment, 17), (segment, 2)],
                    Ok(()),
                ),
                Input::Grant(
                    "units".into(),
                    16,
                    vec![(segment, 17)],
                    Err("in the table".into()),
                ),
                Input::Withdraw("units".into(), segment, Ok(())),
                Input::Withdraw("units".into(), segment, Err("a unit is in a region".into())),
                Input::Borrow(20, 2, OwnerId(21)),
                Input::GiveBack(2, OwnerId(21)),
                Input::ReleaseBorrows(20, (2, OwnerId(21))),
                Input::BorrowerGone(20),
                Input::Revoked(20, (2, OwnerId(21))),
                Input::RetireRegion("host kv 0 0123456789abcdef".into()),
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
    }
}

#[cfg(feature = "verification")]
pub(crate) use recording::Trace;
#[cfg(feature = "verification")]
pub use recording::files;
