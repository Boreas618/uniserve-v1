//! `Sequences`: the ended sequences of one worker group's ranks, and the group's `completed`
//! word in the buffer pool's registers.
//!
//! The engine numbers a group's jobs that read or write its device block tables (its batches)
//! when it hands them to the group's ranks, and every rank takes them in that
//! order. A rank has *ended* number `n` once every numbered job it was passed up to `n` has ended
//! on its device: its stream event awaited. The group's `completed` is the smallest ended
//! sequence over its ranks, this node's workers and the processes on other hosts that hold the
//! group's other ranks, each of which reports the smallest over its own. It is a level the
//! buffer pool reads in shared memory: a request stamped with a sequence at or below it no longer
//! names anything a batch of the group can still address. The word is the executor's verified
//! `hlse_core::scheduler::Word`, whose composition with the ranks' counts and the route's
//! sequencer Verus proves against `KvExecutor.tla`.
//!
//! The registers are the engine's: per queue pair whose registers hold the group's word, an
//! engine-end mapping of the queue pair ([`storage::QueuePair::open`] of the queue pair's
//! descriptor) and the word's index, which the response to `Open` states. The mapping is used for
//! that word alone and is owned here, so it lives as long as anything may write the word. On a
//! host that holds no register (an engine process whose ranks belong to a group scheduled on
//! another host), the value is reported to the scheduler node instead.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use hlse_core::scheduler::Word;
use platform::Done;
use storage::QueuePair;
use storage::runtime::GroupId;

use service::lock;

/// The ended sequences of a worker group's ranks and its `completed` word (module
/// documentation).
pub struct Sequences {
    group: GroupId,
    /// The group's word (the executor's verified [`Word`]), whose reporters are the ranks that
    /// report here, in the order the engine numbered them: this node's workers of the group, then
    /// each peer link that holds ranks of it; with the registers it is written into. A report is
    /// taken under the lock, so the word only rises whichever rank's thread raises it, and the
    /// registers hold every value it rose to in order.
    registers: Mutex<(Word, Vec<(QueuePair, usize)>)>,
    /// How many ranks report here.
    ranks: usize,
    /// The memory trace's number of these sequences, which names their ranks there.
    traced: u32,
}

impl Sequences {
    /// The sequences of `group`, whose `ranks` ranks report here, writing the group's word into
    /// `registers`: per queue pair whose registers hold it, the engine's mapping of the queue
    /// pair and the word's index, which must be one of its registers. Every rank starts at 0:
    /// nothing has ended, and a request stamped 0 waits for nothing.
    ///
    /// # Panics
    ///
    /// When no rank reports here: a group has at least one rank.
    pub fn new(group: GroupId, ranks: usize, registers: Vec<(QueuePair, usize)>) -> Arc<Self> {
        assert!(
            ranks >= 1,
            "the sequences of group {} count no rank",
            group.0
        );
        Arc::new(Self {
            group,
            registers: Mutex::new((Word::new(ranks), registers)),
            ranks,
            traced: platform::trace::instance(),
        })
    }

    /// The worker group.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// The name of `rank` in the memory trace, which its reports and the uses it issues carry
    /// (`platform::trace::batch`).
    pub(crate) fn trace_rank(&self, rank: usize) -> platform::trace::Rank {
        platform::trace::Rank {
            instance: self.traced,
            group: u32::from(self.group.0),
            rank: u32::try_from(rank).unwrap_or(u32::MAX),
        }
    }

    /// How many ranks report here.
    pub(crate) fn ranks(&self) -> usize {
        self.ranks
    }

    /// The group's `completed`: the smallest ended sequence over its ranks.
    pub fn completed(&self) -> u64 {
        lock(&self.registers).0.word()
    }

    /// States that `rank`, a rank of this process, has ended every numbered job up to the one
    /// `batch` ended through, and raises the group's word in every register when the smallest
    /// over the ranks rose. A sequence below the rank's last changes nothing, and so does a rank
    /// that does not report here.
    ///
    /// Only an observed end states it: a [`Done`] is made only by observing the points recorded
    /// behind the batch's device work, and a [`BatchEnd`] only by the rank's worker, so no bare
    /// number raises `completed`:
    ///
    /// ```compile_fail,E0308
    /// let sequences = engine::worker::Sequences::new(storage::runtime::GroupId(0), 1, Vec::new());
    /// sequences.ended(0, 1_u64);
    /// ```
    ///
    /// The word is stored with release ordering, after the observation.
    pub fn ended(&self, rank: usize, batch: Done<BatchEnd>) {
        self.raise(rank, batch.value().through);
    }

    /// States that `reporting`, ranks of the group in another engine process, have ended every
    /// numbered job up to `sequence`, as that process's message states it: its workers stated it
    /// from their own observed ends ([`Sequences::ended`]), and an end crosses the process
    /// boundary only as a message, which carries a number.
    pub(crate) fn reported(&self, reporting: usize, sequence: u64) {
        self.raise(reporting, sequence);
    }

    /// Raises the ended sequence of the ranks reported as `rank` to `sequence`, and the group's
    /// word when the smallest over the ranks rose.
    fn raise(&self, rank: usize, sequence: u64) {
        let mut registers = lock(&self.registers);
        let (rose, word) = registers.0.report(rank, sequence);
        if rose {
            // The memory trace states the report before the word it may raise is stored.
            platform::trace::report(self.trace_rank(rank), sequence);
        }

        let Some(completed) = word else {
            return;
        };
        for (pair, index) in &registers.1 {
            pair.register(*index).store(completed, Ordering::Release);
            // A buffer pool asleep with requests waiting for this stamp wakes.
            pair.notify_registers();
        }
    }
}

/// The end of a numbered job on one rank: its number, and the last number up to which every job
/// the rank was passed has ended with it. Only the rank's worker makes one, as the value of the
/// work it observed ([`Done`]): from the points recorded behind the job's device work when it
/// succeeded, or once the device passed everything the runners issued when it failed.
#[derive(Debug)]
pub struct BatchEnd {
    sequence: u64,
    through: u64,
}

impl BatchEnd {
    /// The end of job `sequence`, before the worker knows which earlier jobs are open.
    pub(super) fn of(sequence: u64) -> Self {
        Self {
            sequence,
            through: sequence,
        }
    }

    /// The job's number.
    pub(super) fn sequence(&self) -> u64 {
        self.sequence
    }

    /// The same end, with every job up to `through` ended: the worker's account of the jobs
    /// that ended before this one or open across it.
    pub(super) fn through(self, through: u64) -> Self {
        Self { through, ..self }
    }
}

impl std::fmt::Debug for Sequences {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Sequences")
            .field("group", &self.group)
            .field("completed", &self.completed())
            .finish_non_exhaustive()
    }
}
