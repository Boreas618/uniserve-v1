//! Spans: the stages a request passes through in every process, recorded as fixed-size records
//! in rings that each process keeps of its own most recent work.
//!
//! **Records.** A stage writes two records of 16 bytes, one as it begins and one as it ends:
//! the host's `CLOCK_REALTIME` in nanoseconds, and one word holding the owner's id (a request's
//! trace id or a batch id, 48 bits), the point (14 bits: a [`Stage`]) and the record's mark (2 bits: begin, end, a request's membership of a batch,
//! or a byte count). Writing one is a clock read and three stores into the writer's own ring:
//! no lock is taken and nothing is allocated.
//!
//! **Rings.** Each thread writes two rings, one for the stages of a request's arrival and one for
//! the stages that repeat as requests progress ([`RingKind`]), each claimed at the thread's first
//! record of its stages ([`begin`], [`end`], [`member`], [`bytes`]) and released when the thread
//! exits for the next thread to claim, so a process holds at most two rings per thread it ran at
//! once. A ring keeps its last [`Ring::capacity`] records and overwrites the oldest, so a
//! request's arrival is overwritten only by later arrivals, never by the steps and tokens of the
//! requests beside it; a reader copies every ring without stopping its writer ([`records`]) and
//! drops the records its writer overwrote meanwhile. Each ring carries the place its records come
//! from ([`Label`]: a worker's group and rank, a scheduler's index).
//!
//! **Spans.** A process turns its records into [`Span`]s itself ([`spans`]), naming each stage,
//! so a reader of another build reads its spans by name. A begin pairs with the
//! next end of the same owner and point in time order, whichever thread wrote either, so a
//! stage may begin and end on different threads of an asynchronous runtime; a begin whose end
//! is not written yet, and an end whose begin was overwritten, make no span. A membership record
//! names a request and a batch and becomes a span of the request over the scheduler's
//! formation of the batch ([`Stage::Batch`]); a byte count belongs to the next end its thread
//! writes of the same owner and point.
//!
//! **Pages.** A reader asks for the spans that ended since a time and receives them in pages
//! ([`page`]): the spans of the earliest ends first, each page's encoding within the bytes a
//! message of its interface takes, and the end the next page starts from. A process reads its
//! rings again for each page, so a page holds what its rings keep then.

use std::cell::{Cell, OnceCell};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};

use crate::lock;

/// The records each of a thread's rings holds: 1 MiB of records, the last tens of thousands of
/// stages of its [`RingKind`] the thread passed through.
pub const THREAD_RECORDS: usize = 1 << 16;

/// The points a record can name: 14 bits.
pub const POINTS: u16 = 1 << 14;

/// The ids a record can name: 48 bits. A trace id or a batch id at or past it is recorded modulo
/// it.
pub const IDS: u64 = 1 << 48;

/// A record's mark: what the record states of its owner at its point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mark {
    /// The stage began at the record's time.
    Begin = 0,
    /// The stage ended at the record's time.
    End = 1,
    /// The request the record names is a member of the batch its time word holds.
    Member = 2,
    /// The stage's next end moved the bytes its time word holds.
    Bytes = 3,
}

/// The process a stage runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessRole {
    /// A node's daemon: the leader's request input and output.
    Daemon,
    /// A main process's request handling: its protocol handlers and processors, which parse a
    /// request, render and tokenize its prompts and format its response.
    Handler,
    /// A main process's scheduler, and its control thread's hand-over of a request to it.
    Scheduler,
    /// A main process's worker of one device.
    Worker,
    /// A node's Storage Server.
    Storage,
}

impl ProcessRole {
    /// The process's name in a span's `process` label.
    pub fn name(self) -> &'static str {
        match self {
            Self::Daemon => "daemon",
            Self::Handler => "handler",
            Self::Scheduler => "scheduler",
            Self::Worker => "worker",
            Self::Storage => "storage",
        }
    }
}

/// What a stage's id names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubjectKind {
    /// A request, by its trace id.
    Request,
    /// A batch, by its id.
    Batch,
    /// A buffer pool's question to a scheduler's allocator, by the pool's number of it on the
    /// scheduler's queue pair ([`pool_id`] on the Storage Server's side).
    Question,
    /// A request a scheduler submitted to the buffer pool, by its number on the scheduler's queue
    /// pair ([`pool_id`]).
    Submission,
}

/// Which of its thread's two rings keeps a stage's records.
///
/// A request passes the stages of its arrival once, while the stages of its progress repeat
/// with every step, batch and piece of output of every request a thread serves: a scheduler that
/// forms batches of 64 requests writes a membership record per request per batch, thousands a
/// second, and a ring that held both kinds would overwrite a request's arrival within seconds,
/// before its first token or the end of a read's `span_window`. Each kind has a ring of its own,
/// so a thread's arrival ring holds its last `THREAD_RECORDS / 2` arrival stages however many
/// progress records the thread writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RingKind {
    /// A stage a request passes on its way to its first step: its receipt, parsing, rendering,
    /// tokenizing, media, routing, hand-over, enqueuing and admission, and a P/D handoff.
    Arrival,
    /// A stage that repeats as requests progress: each step, batch, growth, piece of output and
    /// question or request of the buffer pool.
    Progress,
}

impl RingKind {
    /// The index of the thread's ring of this retention.
    const fn index(self) -> usize {
        match self {
            Self::Arrival => 0,
            Self::Progress => 1,
        }
    }
}

/// Declares the stages: each with its point, its name, its process, what its id names and which
/// of its thread's rings keeps its records.
macro_rules! stages {
    ($($(#[$doc:meta])* $stage:ident = $point:literal, $name:literal, $process:ident, $owner:ident, $retention:ident;)*) => {
        /// A stage a request or a batch passes through, as the process that runs it records it.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub enum Stage {
            $($(#[$doc])* $stage = $point,)*
        }

        impl Stage {
            /// Every stage, in point order.
            pub const ALL: &'static [Self] = &[$(Self::$stage),*];

            /// The stage's name in a span's `stage` field.
            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$stage => $name,)*
                }
            }

            /// The process the stage runs in.
            pub fn process(self) -> ProcessRole {
                match self {
                    $(Self::$stage => ProcessRole::$process,)*
                }
            }

            /// What the stage's id names.
            pub fn owner(self) -> SubjectKind {
                match self {
                    $(Self::$stage => SubjectKind::$owner,)*
                }
            }

            /// Which of its thread's rings keeps the stage's records.
            pub fn retention(self) -> RingKind {
                match self {
                    $(Self::$stage => RingKind::$retention,)*
                }
            }

            /// The stage at `point`, if one is.
            pub fn of(point: u16) -> Option<Self> {
                match point {
                    $($point => Some(Self::$stage),)*
                    _ => None,
                }
            }
        }
    };
}

stages! {
    /// The daemon received the request: from the handler call of the bytes that complete it
    /// until its handler answered what to do with it.
    Receive = 1, "receive", Daemon, Request, Arrival;
    /// The handler framed, parsed and validated the request.
    Parse = 2, "parse", Handler, Request, Arrival;
    /// The processor rendered the chat template.
    Template = 3, "template", Handler, Request, Arrival;
    /// The handler tokenized one piece of the prompt.
    Tokenize = 4, "tokenize", Handler, Request, Arrival;
    /// The processor read one of the request's media from its bytes: probed it for its format
    /// and size, or decoded it.
    Fetch = 5, "fetch", Handler, Request, Arrival;
    /// The handler placed the request's media for the model's encoders.
    Preprocess = 6, "preprocess", Handler, Request, Arrival;
    /// The daemon chose the replica and scheduler of the request.
    Route = 7, "route", Daemon, Request, Arrival;
    /// The daemon passed the request to its engine, until the engine accepted it.
    Submit = 8, "submit", Daemon, Request, Arrival;
    /// The handler decoded and parsed one run of a choice's engine events into its outputs.
    Detokenize = 9, "detokenize", Handler, Request, Progress;
    /// The handler assembled one piece of the response: a streamed chunk or the document.
    Assemble = 10, "assemble", Handler, Request, Progress;
    /// The daemon wrote one formatted piece of the response to the client's connection.
    Send = 11, "send", Daemon, Request, Progress;
    /// The main process received the request, until its scheduler took it.
    Enqueue = 32, "enqueue", Scheduler, Request, Arrival;
    /// The scheduler admitted the request: from the waiting queue to a slot and its cache.
    Admit = 33, "admit", Scheduler, Request, Arrival;
    /// One call of the scheduling program for the step that forms the batch.
    Schedule = 34, "schedule", Scheduler, Batch, Progress;
    /// The scheduler formed the batch; each member's [`Mark::Member`] record joins it.
    Batch = 35, "batch", Scheduler, Batch, Progress;
    /// The step's placement, before its formation: from the step's decision asking the buffer
    /// pool for the pages its rows write until the pool placed every one and the step launched.
    Allocate = 36, "place", Scheduler, Batch, Progress;
    /// One request's growth for a step: from its reservation's `Grow` until the pool's placement
    /// or shortage of it was read.
    Grow = 37, "grow", Scheduler, Request, Progress;
    /// The scheduler's answer to one of the buffer pool's questions to its allocator: from reading
    /// the question until the answer was submitted, with the bytes of the pages it asks for. The
    /// schedule is served before the allocator is called, within it.
    UpcallResponse = 38, "answer", Scheduler, Question, Progress;
    /// The scheduler's application of a batch's outputs: the rows' tokens, commits and events,
    /// and the requests they submit. The loop reads no completion of the buffer pool meanwhile.
    Output = 39, "output", Scheduler, Batch, Progress;
    /// The scheduler's read of one completion of the buffer pool: the record taken from the
    /// completion queue and decoded, the request it answers found, and what it maps passed to
    /// the executor; by the request's number on the queue pair.
    Read = 40, "read", Scheduler, Submission, Progress;
    /// The scheduler's application of one completion it read: the machine's input and every
    /// output it performs, and the requests those submit; by the request's number.
    Respond = 41, "respond", Scheduler, Submission, Progress;
    /// A batch in its group's queue: from its formation until the scheduler submitted it to the
    /// executor, once fewer of the group's batches than its queue depth were in flight and no
    /// row of it waited for a pin's or a clone's answer.
    Queued = 42, "queued", Scheduler, Batch, Progress;
    /// The serving machine's taking of a launched step's end: its rows' outcomes, as the
    /// application of the last of its batches' outputs gives them.
    Finish = 43, "finish", Scheduler, Batch, Progress;
    /// The performing of every output the machine gave for that step's end: its commits,
    /// publishes, releases, events and the requests they submit.
    Perform = 44, "perform", Scheduler, Batch, Progress;
    /// The worker copied the batch's inputs from the host to the device.
    CopyIn = 64, "copy_in", Worker, Batch, Progress;
    /// The worker launched the batch's graph or its eager forward.
    Launch = 65, "launch", Worker, Batch, Progress;
    /// The worker copied the batch's outputs from the device to the host.
    CopyOut = 66, "copy_out", Worker, Batch, Progress;
    /// The worker's host work on the batch's outputs: sampled tokens, stop conditions, logprobs.
    Postprocess = 67, "postprocess", Worker, Batch, Progress;
    /// The batch's step on the device, between its step markers.
    Step = 68, "step", Worker, Batch, Progress;
    /// The batch in its worker's queue: from its submission until the worker took it, behind
    /// the jobs submitted before it.
    Wait = 69, "wait", Worker, Batch, Progress;
    /// The worker's work on the batch ahead of its launch: the moves it carries out, the table
    /// changes it writes and the copies it starts with the batch.
    Prepare = 70, "prepare", Worker, Batch, Progress;
    /// Within `prepare`, the table changes written to every runner of the rank: the per-page
    /// state of the pages placed since reset and the changed table rows written.
    Tables = 71, "tables", Worker, Batch, Progress;
    /// A prefill-to-decode handoff: the buffer pool copied the request's blocks into its decode
    /// group's memory, with the bytes it copied.
    KvTransfer = 96, "handoff", Storage, Request, Arrival;
    /// One of the buffer pool's questions to a scheduler's allocator: from the pool stating it on
    /// the scheduler's queue pair until it took the reply, with the bytes of the pages it asks
    /// for. A queue pair has one question open at a time, so the questions of a step's placement
    /// follow one another.
    Upcall = 97, "question", Storage, Question, Progress;
    /// A request in the buffer pool: from the pool taking it from its submission queue until the
    /// pool wrote its completion, held meanwhile behind its owner's earlier requests, behind the
    /// pool's questions, or (a stamped request) until its group's `completed` word reaches its
    /// stamp. A request the pool completes with no completion makes no span.
    PoolQueue = 98, "held", Storage, Submission, Progress;
}

impl Stage {
    /// The stage's point in a record.
    pub fn point(self) -> u16 {
        self as u16
    }
}

/// The place a ring's records come from, beyond its process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    /// None beyond the process.
    #[default]
    None,
    /// A worker: its worker group, by the engine's number of it, and its rank in the group.
    Worker { group: u8, rank: u32 },
    /// A scheduler's index in its main process.
    Scheduler(u32),
}

impl Label {
    fn word(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Worker { group, rank } => (1 << 40) | (u64::from(group) << 32) | u64::from(rank),
            Self::Scheduler(scheduler) => (2 << 40) | u64::from(scheduler),
        }
    }

    fn of(word: u64) -> Self {
        let value = word as u32;
        match word >> 40 {
            1 => Self::Worker {
                group: (word >> 32) as u8,
                rank: value,
            },
            2 => Self::Scheduler(value),
            _ => Self::None,
        }
    }
}

/// One record as a reader copied it: its time word and its tagged word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    /// Nanoseconds since the Unix epoch; for a [`Mark::Member`] the batch id and for a
    /// [`Mark::Bytes`] the byte count.
    pub time: u64,
    pub id: u64,
    pub point: u16,
    pub mark: Mark,
}

impl Record {
    /// The record's tagged word: `id << 16 | point << 2 | mark`.
    pub fn word(&self) -> u64 {
        ((self.id % IDS) << 16) | (u64::from(self.point % POINTS) << 2) | self.mark as u64
    }

    /// The record of `time` and a tagged `word`.
    pub fn of(time: u64, word: u64) -> Self {
        let mark = match word & 3 {
            0 => Mark::Begin,
            1 => Mark::End,
            2 => Mark::Member,
            _ => Mark::Bytes,
        };
        Self {
            time,
            id: word >> 16,
            point: ((word >> 2) & u64::from(POINTS - 1)) as u16,
            mark,
        }
    }
}

/// A ring of records with one writer at a time and any number of readers.
///
/// Slot `i mod capacity` holds record `i` as two words; the head counts the records written and
/// is published after the slot's words, so a reader that acquires head `h` reads every record
/// below it, and one that reads the head again after its copy knows which of the copied slots
/// the writer may have overwritten meanwhile.
pub struct Ring {
    /// `2 * capacity` words: each record's time, then its tagged word.
    slots: Box<[AtomicU64]>,
    head: AtomicU64,
    /// The place of the records of the ring's current writer.
    label: AtomicU64,
    /// The places of the records earlier writers left in the ring, oldest first: each entry is
    /// `(end, label word)`, the head at which a thread claimed the ring after another released
    /// it and the place of the records below that head. A record keeps the place of the thread
    /// that wrote it, so a request's arrival that its thread recorded before it exited stays at
    /// that thread's place once another thread claims the ring.
    earlier: Mutex<Vec<(u64, u64)>>,
    /// Whether a thread writes the ring; a thread ring that is free waits for the next thread.
    claimed: AtomicBool,
    /// The stages a thread keeps in it, for a thread's ring; `None` for a ring no thread claims.
    retention: Option<RingKind>,
}

/// Entry stored in [`RINGS`]: pooled per-thread rings stay alive for reuse across thread
/// lifetimes, while explicit caller-owned rings (`Ring::new`) are held weakly so dropping the
/// caller's `Arc<Ring>` reclaims their memory instead of leaking forever.
enum RingEntry {
    Thread(Arc<Ring>),
    Explicit(Weak<Ring>),
}

impl RingEntry {
    fn upgrade(&self) -> Option<Arc<Ring>> {
        match self {
            Self::Thread(ring) => Some(Arc::clone(ring)),
            Self::Explicit(ring) => ring.upgrade(),
        }
    }

    fn is_live(&self) -> bool {
        match self {
            Self::Thread(_) => true,
            Self::Explicit(ring) => ring.strong_count() > 0,
        }
    }
}

/// Every live ring of the process, which [`records`] reads.
static RINGS: Mutex<Vec<RingEntry>> = Mutex::new(Vec::new());

impl Ring {
    /// A ring of `capacity` records (at least one) of the place `label`, registered with the
    /// process's rings. Its storage is zeroed by the allocator, so the pages of a ring that has
    /// not wrapped yet are not taken.
    pub fn new(capacity: usize, label: Label) -> Arc<Self> {
        Self::registered(capacity, label, None)
    }

    /// A thread's ring of the stages of `retention`, of the place `label`, claimed by the thread
    /// that creates it.
    fn thread(retention: RingKind, label: Label) -> Arc<Self> {
        Self::registered(THREAD_RECORDS, label, Some(retention))
    }

    fn registered(capacity: usize, label: Label, retention: Option<RingKind>) -> Arc<Self> {
        let ring = Arc::new(Self {
            slots: zeroed(2 * capacity.max(1)),
            head: AtomicU64::new(0),
            label: AtomicU64::new(label.word()),
            earlier: Mutex::new(Vec::new()),
            claimed: AtomicBool::new(true),
            retention,
        });
        let entry = if retention.is_some() {
            RingEntry::Thread(Arc::clone(&ring))
        } else {
            RingEntry::Explicit(Arc::downgrade(&ring))
        };
        let mut rings = lock(&RINGS);
        rings.retain(RingEntry::is_live);
        rings.push(entry);
        ring
    }

    /// The records the ring keeps.
    pub fn capacity(&self) -> usize {
        self.slots.len() / 2
    }

    /// Names the place the ring's records come from.
    pub fn label(&self, label: Label) {
        self.label.store(label.word(), Ordering::Relaxed);
    }

    /// Writes `record`. Only the ring's one writer calls this.
    pub fn write(&self, record: &Record) {
        let head = self.head.load(Ordering::Relaxed);
        let slot = 2 * (head % self.capacity() as u64) as usize;

        // Each word is stored with release ordering, after the head that names the record in
        // progress (`head`, stored by the previous write): a reader that loads either word of
        // this record has, past its acquire fence, a head of at least `head`, so it leaves out
        // the record this write overwrites ([`Self::read`]). With relaxed stores the words could
        // become visible before that head (on a weakly ordered processor such as an Arm one),
        // and the reader would keep a slot this write had torn.
        self.slots[slot].store(record.time, Ordering::Release);
        self.slots[slot + 1].store(record.word(), Ordering::Release);
        // Publishes the slot's words with the record.
        self.head.store(head + 1, Ordering::Release);
    }

    /// The records the ring holds, oldest first, without stopping its writer: those its writer
    /// may have overwritten while they were copied are left out, and so is the oldest slot, which
    /// a write in progress may be overwriting.
    pub fn read(&self) -> Vec<Record> {
        self.read_indexed()
            .into_iter()
            .map(|(_, record)| record)
            .collect()
    }

    /// The records the ring keeps, oldest first, each with its index (the head that wrote it).
    fn read_indexed(&self) -> Vec<(u64, Record)> {
        let capacity = self.capacity() as u64;
        let written = self.head.load(Ordering::Acquire);
        let first = written.saturating_sub(capacity);

        let mut copied = Vec::with_capacity((written - first) as usize);
        for index in first..written {
            let slot = 2 * (index % capacity) as usize;
            let time = self.slots[slot].load(Ordering::Relaxed);
            let word = self.slots[slot + 1].load(Ordering::Relaxed);
            copied.push((index, time, word));
        }

        // The writer at head `now` may be writing record `now`, which overwrites record
        // `now - capacity`; every record below that one was overwritten before it. The fence
        // pairs with the release stores of the slots' words ([`Self::write`]): a word copied
        // above from a later write makes this load see that write's head.
        std::sync::atomic::fence(Ordering::Acquire);
        let now = self.head.load(Ordering::Relaxed);
        let kept = (now + 1).saturating_sub(capacity);
        copied
            .into_iter()
            .filter(|&(index, _, _)| index >= kept)
            .map(|(index, time, word)| (index, Record::of(time, word)))
            .collect()
    }

    /// The ring's records, oldest first, in runs of one place each: the records an earlier
    /// writer left keep that writer's place, and the current writer's take its place now.
    fn read_placed(&self) -> Vec<(Label, Vec<Record>)> {
        // The records are copied before the places are read: a claim between the two closes the
        // tenure of every copied record below its head, which the places read after it name.
        let records = self.read_indexed();
        let (earlier, current) = {
            let earlier = lock(&self.earlier);
            (earlier.clone(), self.label.load(Ordering::Relaxed))
        };

        let mut runs: Vec<(Label, Vec<Record>)> = Vec::new();
        for (index, record) in records {
            let word = earlier
                .iter()
                .find(|&&(end, _)| index < end)
                .map_or(current, |&(_, word)| word);
            let label = Label::of(word);
            match runs.last_mut() {
                Some((last, run)) if *last == label => run.push(record),
                _ => runs.push((label, vec![record])),
            }
        }
        if runs.is_empty() {
            runs.push((Label::of(current), Vec::new()));
        }
        runs
    }

    /// Hands this released ring to a thread of the place `label`: the records written so far
    /// keep the place of the writers that wrote them, and the thread's records take `label`.
    fn reclaim(&self, label: Label) {
        let head = self.head.load(Ordering::Acquire);
        let mut earlier = lock(&self.earlier);
        if head > earlier.last().map_or(0, |&(end, _)| end) {
            earlier.push((head, self.label.load(Ordering::Relaxed)));
        }
        // A tenure whose records were all overwritten names no record the ring keeps.
        let kept = head.saturating_sub(self.capacity() as u64);
        earlier.retain(|&(end, _)| end > kept);
        self.label.store(label.word(), Ordering::Relaxed);
    }

    /// Claims this ring for exclusive writes if no thread currently holds it.
    fn try_claim(&self) -> bool {
        self.claimed
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    /// Releases this ring so another thread may claim it.
    fn release(&self) {
        self.claimed.store(false, Ordering::Release);
    }
}

/// `words` atomic words, zeroed.
fn zeroed(words: usize) -> Box<[AtomicU64]> {
    let zeroed = Box::<[AtomicU64]>::new_zeroed_slice(words);
    // SAFETY: an `AtomicU64` of zero bits is a valid zero.
    unsafe { zeroed.assume_init() }
}

/// The rings a thread writes, one of each [`RingKind`], each claimed at the thread's first
/// record of its stages and freed as the thread exits.
struct Claim {
    /// The thread's ring of each retention, by [`RingKind::index`].
    rings: [OnceCell<Arc<Ring>>; 2],
    /// The place of the thread's records ([`label`]), which a ring it claims later takes too.
    label: Cell<Label>,
}

impl Claim {
    /// The thread's ring of `retention`: a free ring of that retention another thread released,
    /// or a new one.
    fn ring(&self, retention: RingKind) -> &Arc<Ring> {
        self.rings[retention.index()].get_or_init(|| {
            let label = self.label.get();
            let free = lock(&RINGS).iter().find_map(|entry| match entry {
                RingEntry::Thread(ring)
                    if ring.retention == Some(retention) && ring.try_claim() =>
                {
                    Some(Arc::clone(ring))
                }
                _ => None,
            });
            match free {
                Some(ring) => {
                    ring.reclaim(label);
                    ring
                }
                None => Ring::thread(retention, label),
            }
        })
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        for ring in self.rings.iter().filter_map(OnceCell::get) {
            ring.release();
        }
    }
}

thread_local! {
    static CLAIM: Claim = const {
        Claim {
            rings: [OnceCell::new(), OnceCell::new()],
            label: Cell::new(Label::None),
        }
    };
}

/// The host's `CLOCK_REALTIME`, in nanoseconds since the Unix epoch.
pub fn now() -> u64 {
    let time = rustix::time::clock_gettime(rustix::time::ClockId::Realtime);
    u64::try_from(time.tv_sec)
        .unwrap_or(0)
        .saturating_mul(1_000_000_000)
        .saturating_add(u64::try_from(time.tv_nsec).unwrap_or(0))
}

/// Writes `record` into the calling thread's ring of `retention`. A thread that is exiting,
/// whose rings were released, writes nothing.
fn write(retention: RingKind, record: Record) {
    let _ = CLAIM.try_with(|claim| claim.ring(retention).write(&record));
}

/// `stage` of `id` begins now.
pub fn begin(stage: Stage, id: u64) {
    write(
        stage.retention(),
        Record {
            time: now(),
            id,
            point: stage.point(),
            mark: Mark::Begin,
        },
    );
}

/// `stage` of `id` ends now.
pub fn end(stage: Stage, id: u64) {
    write(
        stage.retention(),
        Record {
            time: now(),
            id,
            point: stage.point(),
            mark: Mark::End,
        },
    );
}

/// `stage` of `id` ran from `start` to `end`, nanoseconds of [`now`]: a stage whose owner was
/// known only once it ended, such as the scheduling of a step whose batches it formed.
pub fn interval(stage: Stage, id: u64, start: u64, end: u64) {
    for (time, mark) in [(start, Mark::Begin), (end, Mark::End)] {
        write(
            stage.retention(),
            Record {
                time,
                id,
                point: stage.point(),
                mark,
            },
        );
    }
}

/// The id of a question or request `number` of the queue pair of session `session` on the Storage
/// Server's side: the session's number in bits 32 to 47 and the low 32 bits of `number`, so that
/// the spans of sessions a pool thread serves at once never pair with each other. A scheduler
/// records its own questions' answers under the plain number: its spans carry its label.
pub fn pool_id(session: u32, number: u64) -> u64 {
    (u64::from(session) & 0xffff) << 32 | (number & 0xffff_ffff)
}

/// The request of trace id `request` is a member of batch `batch`: written by the scheduler as
/// it forms the batch, between the batch's [`Stage::Batch`] begin and end.
pub fn member(request: u64, batch: u64) {
    write(
        Stage::Batch.retention(),
        Record {
            time: batch,
            id: request,
            point: Stage::Batch.point(),
            mark: Mark::Member,
        },
    );
}

/// The next end of `stage` of `id` this thread writes moved `bytes`.
pub fn bytes(stage: Stage, id: u64, bytes: u64) {
    write(
        stage.retention(),
        Record {
            time: bytes,
            id,
            point: stage.point(),
            mark: Mark::Bytes,
        },
    );
}

/// Names the place of the calling thread's records, in each ring it holds and each it claims
/// later.
pub fn label(label: Label) {
    let _ = CLAIM.try_with(|claim| {
        claim.label.set(label);
        for ring in claim.rings.iter().filter_map(OnceCell::get) {
            ring.label(label);
        }
    });
}

thread_local! {
    /// The trace id of the request the thread works for ([`attach`]), 0 for none.
    static CURRENT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The request of trace id `trace` is the calling thread's until the returned guard is dropped:
/// a stage recorded by code that is lent no request, such as a service a package calls while it
/// handles one, names it through [`current`]. The guard restores the request attached before.
pub fn attach(trace: u64) -> Attached {
    Attached {
        previous: CURRENT.with(|current| current.replace(trace)),
    }
}

/// The trace id of the request attached to the calling thread ([`attach`]), 0 for none.
pub fn current() -> u64 {
    CURRENT.with(std::cell::Cell::get)
}

/// A request attached to its thread until the guard is dropped ([`attach`]).
#[must_use = "the request is detached when the guard is dropped"]
pub struct Attached {
    previous: u64,
}

impl Drop for Attached {
    fn drop(&mut self) {
        CURRENT.with(|current| current.set(self.previous));
    }
}

/// A stage that ends when it is dropped.
#[must_use = "the stage ends when the guard is dropped"]
pub struct Guard {
    stage: Stage,
    id: u64,
}

/// `stage` of `id` begins now and ends when the guard is dropped.
pub fn enter(stage: Stage, id: u64) -> Guard {
    begin(stage, id);
    Guard { stage, id }
}

/// `stage` of the request of trace id `trace` begins now and ends when the guard is dropped;
/// nothing is recorded of a request nothing traces (trace id 0).
pub fn request(stage: Stage, trace: u64) -> Option<Guard> {
    (trace != 0).then(|| enter(stage, trace))
}

impl Drop for Guard {
    fn drop(&mut self) {
        end(self.stage, self.id);
    }
}

/// The records of every ring of the process, oldest first within each ring, in runs of one place:
/// a run holds records of one thread and carries the place that thread named, so the records a
/// thread left in a ring another thread now writes keep their own place.
pub fn records() -> Vec<(Label, Vec<Record>)> {
    let rings: Vec<Arc<Ring>> = {
        let mut entries = lock(&RINGS);
        entries.retain(RingEntry::is_live);
        entries.iter().filter_map(RingEntry::upgrade).collect()
    };
    rings
        .into_iter()
        .flat_map(|ring| ring.read_placed())
        .collect()
}

/// What a span names: a stage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Name {
    Stage(String),
}

/// One span of a process, as the process names it: what a reader writes as one `span` event.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    /// Nanoseconds since the Unix epoch on the host clock.
    pub start: u64,
    pub end: u64,
    pub process: ProcessRole,
    /// The place of the ring that recorded it.
    pub label: Label,
    pub name: Name,
    /// The request's trace id, for a stage of a request and a membership record.
    pub request: Option<u64>,
    /// The batch id, for a stage of a batch and a membership record.
    pub batch: Option<u64>,
    /// The question's number, for a stage of a buffer pool's question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<u64>,
    /// The submitted request's number, for a stage of a request in the buffer pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submission: Option<u64>,
    /// The bytes the stage moved, or the bytes of the pages a buffer pool's question asks for,
    /// when it states them.
    pub bytes: Option<u64>,
}

/// One begin or end of a ring, in the order of [`spans`]'s pairing.
struct Edge {
    time: u64,
    id: u64,
    point: u16,
    begins: bool,
    label: Label,
    bytes: Option<u64>,
}

/// The spans of `records`, the rings of a process ([`records`]): each begin paired with the next
/// end of the same id and point in time order, the members of each batch over its
/// [`Stage::Batch`] span. In the order the spans began.
pub fn spans(records: &[(Label, Vec<Record>)]) -> Vec<Span> {
    spans_in(records, 0, None)
}

/// Like [`spans`], retaining only spans whose `end` lies within `[since, until]` (`until`
/// inclusive when `Some`) so out-of-window spans are never allocated.
pub fn spans_in(records: &[(Label, Vec<Record>)], since: u64, until: Option<u64>) -> Vec<Span> {
    let mut edges = Vec::new();
    let mut members = Vec::new();
    for (label, ring) in records {
        // A byte count belongs to the next end its writer writes of the same id and point.
        let mut moved: std::collections::HashMap<(u64, u16), std::collections::VecDeque<u64>> =
            std::collections::HashMap::new();
        for record in ring {
            match record.mark {
                Mark::Member => members.push((record.id, record.time)),
                Mark::Bytes => moved
                    .entry((record.id, record.point))
                    .or_default()
                    .push_back(record.time),
                Mark::Begin | Mark::End => {
                    let begins = record.mark == Mark::Begin;
                    let bytes = (!begins)
                        .then(|| {
                            moved
                                .get_mut(&(record.id, record.point))
                                .and_then(std::collections::VecDeque::pop_front)
                        })
                        .flatten();
                    edges.push(Edge {
                        time: record.time,
                        id: record.id,
                        point: record.point,
                        begins,
                        label: *label,
                        bytes,
                    });
                }
            }
        }
    }
    // A begin and its end of one instant pair: the begin first.
    edges.sort_by_key(|edge| (edge.time, !edge.begins));

    let mut open: std::collections::HashMap<(u64, u16), std::collections::VecDeque<&Edge>> =
        std::collections::HashMap::new();
    let mut formed: std::collections::HashMap<u64, (u64, u64, Label)> =
        std::collections::HashMap::new();
    let mut spans = Vec::new();
    for edge in &edges {
        let key = (edge.id, edge.point);
        if edge.begins {
            open.entry(key).or_default().push_back(edge);
            continue;
        }
        let Some(begin) = open
            .get_mut(&key)
            .and_then(std::collections::VecDeque::pop_front)
        else {
            continue;
        };
        if edge.time < since || until.is_some_and(|end| edge.time > end) {
            continue;
        }
        // A point that names no stage of this build makes no span.
        let Some(stage) = Stage::of(edge.point) else {
            continue;
        };
        let (process, name, owner) = (
            stage.process(),
            Name::Stage(stage.name().to_owned()),
            stage.owner(),
        );
        // A stage passed between threads, such as a request's from a main process's control
        // thread to its scheduler, is placed where it ended when it began nowhere in particular.
        let label = match begin.label {
            Label::None => edge.label,
            label => label,
        };
        if stage == Stage::Batch {
            formed.insert(edge.id, (begin.time, edge.time, label));
        }
        spans.push(Span {
            start: begin.time,
            end: edge.time,
            process,
            label,
            name,
            request: (owner == SubjectKind::Request).then_some(edge.id),
            batch: (owner == SubjectKind::Batch).then_some(edge.id),
            question: (owner == SubjectKind::Question).then_some(edge.id),
            submission: (owner == SubjectKind::Submission).then_some(edge.id),
            bytes: edge.bytes,
        });
    }

    // Each member spans its batch's formation, in the scheduler that formed it.
    if !formed.is_empty() {
        for (request, batch) in members {
            if let Some(&(start, end, label)) = formed.get(&(batch % IDS)) {
                spans.push(Span {
                    start,
                    end,
                    process: ProcessRole::Scheduler,
                    label,
                    name: Name::Stage(Stage::Batch.name().to_owned()),
                    request: Some(request),
                    batch: Some(batch % IDS),
                    question: None,
                    submission: None,
                    bytes: None,
                });
            }
        }
    }

    spans.sort_by_key(|span| (span.start, std::cmp::Reverse(span.end)));
    spans
}

/// Writes the MessagePack array header for `len` items into `out`.
fn write_array_header(out: &mut Vec<u8>, len: usize) -> std::io::Result<()> {
    let len = u32::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "too many spans for a MessagePack array",
        )
    })?;
    if len <= 15 {
        out.push(0x90 | (len as u8));
    } else if let Ok(short) = u16::try_from(len) {
        out.push(0xdc);
        out.extend_from_slice(&short.to_be_bytes());
    } else {
        out.push(0xdd);
        out.extend_from_slice(&len.to_be_bytes());
    }
    Ok(())
}

/// Encodes one page from a slice of spans already sorted by `span.end` in a single pass without
/// per-span allocations or double-encoding. Returns `(encoded_bytes, count_taken, next_end)`.
fn page_sorted_slice(
    spans: &[Span],
    bytes: usize,
) -> std::io::Result<(Vec<u8>, usize, Option<u64>)> {
    let mut body = Vec::with_capacity(bytes.min(1 << 20));
    let mut cut = spans.len();
    let mut cut_body_len = 0usize;
    let mut group_start = 0usize;
    let mut group_body_len = 0usize;
    let mut first_end_overflowed = false;

    for (at, span) in spans.iter().enumerate() {
        if at > 0 && spans[at - 1].end != span.end {
            if first_end_overflowed {
                cut = at;
                cut_body_len = body.len();
                break;
            }
            group_start = at;
            group_body_len = body.len();
        }
        rmp_serde::encode::write_named(&mut body, span)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
        // Reserve up to 5 bytes for the MessagePack array header.
        if !first_end_overflowed && body.len().saturating_add(5) > bytes {
            if group_start > 0 {
                cut = group_start;
                cut_body_len = group_body_len;
                break;
            }
            // The first `end` group alone exceeds `bytes`: emit all spans sharing `spans[0].end`.
            first_end_overflowed = true;
        }
    }
    if cut == spans.len() {
        cut_body_len = body.len();
    }

    let next = spans.get(cut).map(|span| span.end);
    let mut out = Vec::with_capacity(5 + cut_body_len);
    write_array_header(&mut out, cut)?;
    out.extend_from_slice(&body[..cut_body_len]);
    Ok((out, cut, next))
}

/// The page of `spans` that starts at `since` (nanoseconds since the Unix epoch): of the spans
/// that ended at or after it, those of the earliest ends, in the order of their ends, as many as
/// their MessagePack encoding (a `Span` list, [`crate::msgpack`]) holds within `bytes`. Returns
/// the encoding and, when spans are left, the end the next page starts from. The spans of one end
/// are never divided between two pages, so a page that starts at the next end holds every span
/// this one left; a first end whose spans alone take more than `bytes` makes a page of its own.
///
/// # Errors
///
/// Fails with `InvalidInput` when a span has no MessagePack form.
pub fn page(
    mut spans: Vec<Span>,
    since: u64,
    bytes: usize,
) -> std::io::Result<(Vec<u8>, Option<u64>)> {
    spans.retain(|span| span.end >= since);
    // A stable sort: the spans of one end keep the order they began in.
    spans.sort_by_key(|span| span.end);
    let (encoded, _, next) = page_sorted_slice(&spans, bytes)?;
    Ok((encoded, next))
}

/// Bounded snapshot pager for multi-page span reads: caches one end-sorted snapshot per active
/// query so pages after the first slice directly in O(page) without re-reading rings, re-calling
/// peer/storage processes, or chasing newly appended live spans.
#[derive(Default)]
pub struct SpanCursor {
    snapshots: std::collections::VecDeque<Snapshot>,
}

struct Snapshot {
    captured: std::time::Instant,
    next: u64,
    offset: usize,
    spans: Vec<Span>,
}

impl SpanCursor {
    /// Maximum concurrent active span snapshots retained (matches query concurrency).
    const MAX_SNAPSHOTS: usize = 4;
    /// Idle snapshot lifetime before it is evicted to bound memory.
    const TTL: std::time::Duration = std::time::Duration::from_secs(30);

    /// An empty pager holding no snapshots.
    pub const fn new() -> Self {
        Self {
            snapshots: std::collections::VecDeque::new(),
        }
    }

    fn prune(&mut self) {
        self.snapshots
            .retain(|snapshot| snapshot.captured.elapsed() < Self::TTL);
    }

    /// Serves the next page starting at `since` from a matching active snapshot, returning `None`
    /// when no cached snapshot continues at `since`.
    ///
    /// # Errors
    ///
    /// Fails with `InvalidInput` when a span has no MessagePack form.
    pub fn take_page(
        &mut self,
        since: u64,
        bytes: usize,
    ) -> Option<std::io::Result<(Vec<u8>, Option<u64>)>> {
        self.prune();
        let position = self
            .snapshots
            .iter()
            .position(|snapshot| snapshot.next == since)?;
        let mut snapshot = self.snapshots.remove(position)?;
        let page = match page_sorted_slice(&snapshot.spans[snapshot.offset..], bytes) {
            Ok((encoded, taken, next)) => {
                snapshot.offset += taken;
                if let Some(next_end) = next {
                    snapshot.next = next_end;
                    snapshot.captured = std::time::Instant::now();
                    self.snapshots.push_back(snapshot);
                }
                Ok((encoded, next))
            }
            Err(error) => Err(error),
        };
        Some(page)
    }

    /// Sorts `spans` once (filtered to `[since, cutoff]`), encodes the first page within `bytes`,
    /// and caches the remaining suffix if another page follows.
    ///
    /// # Errors
    ///
    /// Fails with `InvalidInput` when a span has no MessagePack form.
    pub fn start_snapshot(
        &mut self,
        mut spans: Vec<Span>,
        since: u64,
        cutoff: u64,
        bytes: usize,
    ) -> std::io::Result<(Vec<u8>, Option<u64>)> {
        self.prune();
        spans.retain(|span| span.end >= since && span.end <= cutoff);
        spans.sort_by_key(|span| span.end);
        let (encoded, taken, next) = page_sorted_slice(&spans, bytes)?;
        if let Some(next_end) = next {
            while self.snapshots.len() >= Self::MAX_SNAPSHOTS {
                self.snapshots.pop_front();
            }
            self.snapshots.push_back(Snapshot {
                captured: std::time::Instant::now(),
                next: next_end,
                offset: taken,
                spans,
            });
        }
        Ok((encoded, next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that invoke [`records`] so a sibling test cannot momentarily upgrade
    /// another test's explicit [`Ring`] across `drop(ring)`.
    static RECORDS_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn at(time: u64, id: u64, stage: Stage, mark: Mark) -> Record {
        Record {
            time,
            id,
            point: stage.point(),
            mark,
        }
    }

    fn stage(name: &str) -> Name {
        Name::Stage(name.to_owned())
    }

    /// A record keeps its time, its owner, its point and its mark through its 16 bytes, and an
    /// id past 48 bits keeps its low 48.
    #[test]
    fn a_record_round_trips_through_its_two_words() {
        for mark in [Mark::Begin, Mark::End, Mark::Member, Mark::Bytes] {
            let record = Record {
                time: u64::MAX - 7,
                id: IDS - 1,
                point: POINTS - 1,
                mark,
            };
            assert_eq!(Record::of(record.time, record.word()), record);
        }

        let wide = Record {
            time: 1,
            id: IDS + 5,
            point: Stage::Launch.point(),
            mark: Mark::End,
        };
        assert_eq!(Record::of(1, wide.word()).id, 5);
    }

    /// Every stage has its own point among the points a record names, and is found by it.
    #[test]
    fn each_stage_has_its_own_point() {
        let mut points: Vec<u16> = Stage::ALL.iter().map(|stage| stage.point()).collect();
        points.dedup();
        assert_eq!(points.len(), Stage::ALL.len());
        for &stage in Stage::ALL {
            assert!(stage.point() < POINTS);
            assert_eq!(Stage::of(stage.point()), Some(stage));
        }
    }

    /// A ring keeps its most recent records, oldest first, once its writer wrapped it: all but
    /// the oldest slot, which a write in progress may be overwriting.
    #[test]
    fn a_ring_keeps_its_most_recent_records() {
        let ring = Ring::new(4, Label::Worker { group: 1, rank: 3 });
        for time in 0..10 {
            ring.write(&at(time, 1, Stage::Launch, Mark::Begin));
        }

        let times: Vec<u64> = ring.read().iter().map(|record| record.time).collect();
        assert_eq!(times, [7, 8, 9]);
    }

    /// A reader copying while its writer writes takes only records the writer has not
    /// overwritten: each one it takes is whole, and they are consecutive and in order.
    #[test]
    fn a_reader_beside_its_writer_takes_only_whole_records() {
        let ring = Ring::new(64, Label::None);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let writer = {
            let ring = Arc::clone(&ring);
            let stop = std::sync::Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut time = 0;
                while !stop.load(Ordering::Relaxed) {
                    // The id repeats the time, so a torn record shows.
                    ring.write(&at(time, time % IDS, Stage::Launch, Mark::End));
                    time += 1;
                }
            })
        };

        for _ in 0..2000 {
            let read = ring.read();
            assert!(read.len() <= 64);
            for record in &read {
                assert_eq!(record.id, record.time % IDS);
            }
            for pair in read.windows(2) {
                assert_eq!(pair[1].time, pair[0].time + 1);
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
    }

    /// A thread that exits frees its ring, and the next thread to record claims it.
    #[test]
    fn an_exited_threads_ring_is_claimed_again() {
        let ring_of = || {
            std::thread::spawn(|| {
                begin(Stage::Receive, 1);
                CLAIM.with(|claim| Arc::as_ptr(claim.ring(RingKind::Arrival)) as usize)
            })
            .join()
            .unwrap()
        };
        let first = ring_of();
        let second = ring_of();
        let rings = lock(&RINGS).len();
        let third = ring_of();

        // Other tests' threads may hold rings meanwhile; a ring is reused when one is free.
        assert!(first == second || second == third || lock(&RINGS).len() == rings);
    }

    /// The records a thread left in a ring keep that thread's place once another thread claims
    /// the ring and names a place of its own: a reader reads them in a run of their own place,
    /// and the new writer's records in a run of its place.
    #[test]
    fn a_reclaimed_ring_keeps_the_place_of_the_records_its_earlier_writer_left() {
        let ring = Ring::new(4, Label::Scheduler(5));
        let admitted = Record {
            time: 1,
            id: 7,
            point: 0,
            mark: Mark::Begin,
        };
        let applied = Record {
            time: 2,
            id: 8,
            point: 0,
            mark: Mark::Begin,
        };

        ring.write(&admitted);
        ring.release();
        assert!(ring.try_claim());
        ring.reclaim(Label::Scheduler(6));
        ring.write(&applied);

        assert_eq!(
            ring.read_placed(),
            vec![
                (Label::Scheduler(5), vec![admitted]),
                (Label::Scheduler(6), vec![applied]),
            ]
        );
    }

    /// A request's arrival stays readable however many progress records its thread writes after
    /// it: a scheduler that admits a request and then applies the outputs of more batches than a
    /// ring holds still yields the request's admission, at the place the thread named before it
    /// recorded anything.
    #[test]
    fn a_request_s_arrival_outlives_its_thread_s_progress() {
        // A trace id no other test of the process names: the rings are the process's.
        let trace = (now() % IDS).max(1);
        std::thread::spawn(move || {
            label(Label::Scheduler(5));
            begin(Stage::Admit, trace);
            end(Stage::Admit, trace);
            let applied = now();
            for batch in 0..THREAD_RECORDS as u64 {
                interval(Stage::Output, batch, applied, applied);
            }
        })
        .join()
        .unwrap();

        let admissions: Vec<Span> = {
            let _guard = lock(&RECORDS_TEST_LOCK);
            spans(&records())
        }
        .into_iter()
        .filter(|span| span.request == Some(trace))
        .collect();
        assert_eq!(admissions.len(), 1, "{admissions:?}");
        assert_eq!(admissions[0].name, stage("admit"));
        assert_eq!(admissions[0].label, Label::Scheduler(5));
        assert!(admissions[0].start <= admissions[0].end);
    }

    /// A begin pairs with the next end of the same id and point in time order, whichever ring
    /// wrote either; an unended begin and an end without its begin make no span, a span begun on
    /// a ring of no place takes the place of the ring that ended it, and the byte count goes to
    /// the end its writer wrote next.
    #[test]
    fn begins_pair_with_ends_across_rings() {
        let daemon = vec![
            at(10, 7, Stage::Submit, Mark::Begin),
            at(30, 7, Stage::Detokenize, Mark::Begin),
            // Its begin was overwritten.
            at(5, 8, Stage::Route, Mark::End),
        ];
        let other = vec![
            at(20, 7, Stage::Submit, Mark::End),
            Record {
                time: 4096,
                id: 7,
                point: Stage::KvTransfer.point(),
                mark: Mark::Bytes,
            },
            at(40, 7, Stage::KvTransfer, Mark::Begin),
            at(50, 7, Stage::KvTransfer, Mark::End),
        ];
        let records = vec![
            (Label::None, daemon),
            (Label::Worker { group: 0, rank: 1 }, other),
        ];

        let spans = spans(&records);
        assert_eq!(spans.len(), 2);
        assert_eq!(
            (
                spans[0].start,
                spans[0].end,
                &spans[0].name,
                spans[0].request
            ),
            (10, 20, &stage("submit"), Some(7))
        );
        assert_eq!(spans[0].process, ProcessRole::Daemon);
        // Begun on a ring of no place, it takes the place of the ring that ended it.
        assert_eq!(spans[0].label, Label::Worker { group: 0, rank: 1 });
        assert_eq!(
            (spans[1].process, spans[1].bytes, spans[1].label),
            (
                ProcessRole::Storage,
                Some(4096),
                Label::Worker { group: 0, rank: 1 }
            )
        );
    }

    /// A stage that repeats for one owner pairs each begin with its own end, in order.
    #[test]
    fn a_repeated_stage_pairs_in_order() {
        let records = vec![(
            Label::None,
            vec![
                at(1, 3, Stage::Send, Mark::Begin),
                at(2, 3, Stage::Send, Mark::End),
                at(5, 3, Stage::Send, Mark::Begin),
                at(9, 3, Stage::Send, Mark::End),
            ],
        )];

        let spans: Vec<(u64, u64)> = spans(&records)
            .iter()
            .map(|span| (span.start, span.end))
            .collect();
        assert_eq!(spans, [(1, 2), (5, 9)]);
    }

    /// A member record becomes a span of its request and batch over the batch's formation; a
    /// member of a batch whose formation is not held makes none.
    #[test]
    fn a_member_spans_its_batchs_formation() {
        let scheduler = vec![
            at(100, 41, Stage::Batch, Mark::Begin),
            Record {
                time: 41,
                id: 9,
                point: Stage::Batch.point(),
                mark: Mark::Member,
            },
            Record {
                time: 42,
                id: 9,
                point: Stage::Batch.point(),
                mark: Mark::Member,
            },
            at(120, 41, Stage::Batch, Mark::End),
        ];
        let records = vec![(Label::Scheduler(2), scheduler)];

        let spans = spans(&records);
        let member: Vec<&Span> = spans.iter().filter(|span| span.request.is_some()).collect();
        assert_eq!(member.len(), 1);
        assert_eq!(
            (
                member[0].start,
                member[0].end,
                member[0].request,
                member[0].batch
            ),
            (100, 120, Some(9), Some(41))
        );
        assert_eq!(member[0].label, Label::Scheduler(2));
        assert_eq!(member[0].process, ProcessRole::Scheduler);
    }

    /// A read of many spans pages them: every page's encoding fits the bytes it is given, the
    /// pages hold every span that ended since the first page's start exactly once, in the order
    /// of their ends, and no end's spans are divided between two pages.
    #[test]
    fn a_read_of_many_spans_pages_them_within_the_bytes_a_page_takes() {
        // Three spans end at every even time; the ones ended before the read's start are left.
        let spans: Vec<Span> = (0..30_000_u64)
            .map(|at| Span {
                start: at,
                end: 1_000 + (at / 3) * 2,
                process: ProcessRole::Daemon,
                label: Label::None,
                name: stage("receive"),
                request: Some(at),
                batch: None,
                question: None,
                submission: None,
                bytes: None,
            })
            .collect();
        let since = 1_100;
        const BYTES: usize = 64 << 10;

        let mut read: Vec<Span> = Vec::new();
        let mut start = Some(since);
        let mut pages = 0;
        while let Some(from) = start {
            let (encoded, next) = page(spans.clone(), from, BYTES).unwrap();
            assert!(encoded.len() <= BYTES, "a page of {} bytes", encoded.len());
            let part: Vec<Span> = crate::msgpack::decode(&encoded).unwrap();
            if let (Some(last), Some(next)) = (part.last(), next) {
                assert!(
                    next > last.end,
                    "the next page starts past this page's last end"
                );
            }
            read.extend(part);
            start = next;
            pages += 1;
        }

        let mut expected: Vec<Span> = spans.into_iter().filter(|span| span.end >= since).collect();
        expected.sort_by_key(|span| span.end);
        assert!(pages > 1, "the spans take more than one page");
        assert_eq!(read, expected);
    }

    /// An end whose spans alone take more than a page's bytes makes a page of its own, so a read
    /// always advances.
    #[test]
    fn an_end_whose_spans_exceed_a_page_makes_a_page_of_its_own() {
        let span = |request: u64, end: u64| Span {
            start: 0,
            end,
            process: ProcessRole::Daemon,
            label: Label::None,
            name: stage("receive"),
            request: Some(request),
            batch: None,
            question: None,
            submission: None,
            bytes: None,
        };
        let spans = vec![span(1, 10), span(2, 10), span(3, 10), span(4, 20)];

        let (encoded, next) = page(spans.clone(), 0, 16).unwrap();
        let part: Vec<Span> = crate::msgpack::decode(&encoded).unwrap();
        assert_eq!(part, spans[..3]);
        assert_eq!(next, Some(20));
    }

    /// `page` produces valid MessagePack identical to `msgpack::encode` across fixarray (<=15),
    /// array16 (16..=65535), and empty outputs.
    #[test]
    fn page_matches_msgpack_encode_across_array_header_sizes() {
        let make = |n: usize| -> Vec<Span> {
            (0..n as u64)
                .map(|i| Span {
                    start: i,
                    end: 100 + i,
                    process: ProcessRole::Worker,
                    label: Label::Worker { group: 0, rank: 0 },
                    name: stage("step"),
                    request: None,
                    batch: Some(i),
                    question: None,
                    submission: None,
                    bytes: None,
                })
                .collect()
        };
        for count in [0usize, 1, 15, 16, 200] {
            let spans = make(count);
            let (encoded, next) = page(spans.clone(), 0, 1 << 20).unwrap();
            assert_eq!(next, None);
            assert_eq!(encoded, crate::msgpack::encode(&spans).unwrap());
            let decoded: Vec<Span> = crate::msgpack::decode(&encoded).unwrap();
            assert_eq!(decoded, spans);
        }
    }

    /// `spans_in` filters by `[since, until]` before allocating spans and preserves batch member
    /// spans whose batch lies inside the window.
    #[test]
    fn spans_in_filters_window_and_preserves_batch_members() {
        let records = vec![(
            Label::Scheduler(0),
            vec![
                at(10, 1, Stage::Batch, Mark::Begin),
                Record {
                    time: 1,
                    id: 101,
                    point: Stage::Batch.point(),
                    mark: Mark::Member,
                },
                at(20, 1, Stage::Batch, Mark::End),
                at(50, 2, Stage::Batch, Mark::Begin),
                Record {
                    time: 2,
                    id: 102,
                    point: Stage::Batch.point(),
                    mark: Mark::Member,
                },
                at(60, 2, Stage::Batch, Mark::End),
                at(90, 3, Stage::Batch, Mark::Begin),
                Record {
                    time: 3,
                    id: 103,
                    point: Stage::Batch.point(),
                    mark: Mark::Member,
                },
                at(100, 3, Stage::Batch, Mark::End),
            ],
        )];
        let window = spans_in(&records, 50, Some(80));
        assert_eq!(window.len(), 2, "batch 2 plus its one member");
        assert!(window.iter().all(|span| span.batch == Some(2)));
    }

    #[test]
    fn explicit_ring_is_reclaimed_when_caller_drops_it() {
        let _guard = lock(&RECORDS_TEST_LOCK);
        let ring_label = Label::Scheduler(99);
        let ring = Ring::new(16, ring_label);
        let marker = at(42, 7, Stage::Launch, Mark::Begin);
        ring.write(&marker);
        let probe = Arc::downgrade(&ring);
        let has_slot = |weak: &Weak<Ring>| {
            lock(&RINGS)
                .iter()
                .any(|entry| matches!(entry, RingEntry::Explicit(w) if Weak::ptr_eq(w, weak)))
        };
        assert!(probe.upgrade().is_some());
        assert!(has_slot(&probe));
        assert!(
            records()
                .iter()
                .any(|(label, recs)| *label == ring_label && recs.as_slice() == [marker])
        );

        drop(ring);

        // Dropping the caller's handle releases the ring immediately because `RINGS` holds
        // explicit rings weakly; subsequent `records()` prunes the dead slot and omits its data.
        assert!(probe.upgrade().is_none());
        let after = records();
        assert!(!after.iter().any(|(label, _)| *label == ring_label));
        assert!(!has_slot(&probe));
    }

    /// `SpanCursor` serves multi-page reads from a single bounded snapshot without re-collecting and
    /// drops spans ending past the snapshot cutoff.
    #[test]
    fn pager_serves_subsequent_pages_from_cached_snapshot_bounded_at_cutoff() {
        let all: Vec<Span> = (0..2_000_u64)
            .map(|i| Span {
                start: i,
                end: 1_000 + i * 2,
                process: ProcessRole::Scheduler,
                label: Label::Scheduler(0),
                name: stage("batch"),
                request: None,
                batch: Some(i),
                question: None,
                submission: None,
                bytes: None,
            })
            .collect();
        let cutoff = 1_000 + 1_500 * 2;
        let mut pager = SpanCursor::new();
        let mut collects = 0usize;
        let mut collected = Vec::new();
        let mut start = Some(1_000u64);
        let mut pages = 0usize;
        while let Some(since) = start {
            let (encoded, next) = match pager.take_page(since, 16 << 10) {
                Some(result) => result.unwrap(),
                None => {
                    collects += 1;
                    pager
                        .start_snapshot(all.clone(), since, cutoff, 16 << 10)
                        .unwrap()
                }
            };
            let part: Vec<Span> = crate::msgpack::decode(&encoded).unwrap();
            collected.extend(part);
            start = next;
            pages += 1;
        }
        assert_eq!(collects, 1, "snapshot must be collected only once");
        assert!(pages > 1, "expected multiple pages");
        assert_eq!(collected.len(), 1_501, "spans past cutoff must be excluded");
        assert_eq!(collected, all[..1_501]);
        assert!(
            pager.take_page(1_000, 16 << 10).is_none(),
            "finished snapshot must be evicted"
        );
    }
}
