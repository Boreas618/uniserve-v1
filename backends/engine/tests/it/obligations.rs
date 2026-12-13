//! A worker group's workers against recorded completions, batches and stamped requests, without a
//! device, in every interleaving the recording allows: the worker's half of the buffer pool's
//! control-plane obligations.
//!
//! ## The group
//!
//! Two ranks: rank 0 is this node's worker, and rank 1 is the worker of a peer engine process,
//! which the node reaches over the peer link as it reaches a group's ranks on another host. Each
//! runs a [`Reader`] over [`Graphs::meta`]: a runner that states what every batch reads (the block
//! tables, the device table it wrote from their changes, the pages it was asked to reset and the
//! copies that started with it) and holds the batch until the test ends it on that rank, which
//! stands for the batch's device work ending there.
//!
//! A reader serves a batch in one of two ways ([`Turns`]), and every recording is replayed under
//! both: in the one turn of `Runner::execute`, which holds the worker until the batch ends, or as
//! a device runner whose step is in flight across two turns, launched by `Runner::start` and
//! landed by `Runner::execute` once the batch ended, the worker taking the jobs behind it, the
//! next batch's launch included, meanwhile.
//!
//! ## The recordings
//!
//! A recording is what a scheduler hands the group's [`Route`]: completions with the requests they
//! respond (`map`), requests to apply and stamp (`stamp`), batches (`submit`), and the buffer
//! pool's responses to the `Finish` of the copies the batches ran. Each event waits for what the
//! buffer pool's order and the scheduler's knowledge make it wait for: the completions of unstamped
//! requests arrive in the order the requests were submitted; a request names only entries its owner
//! holds, so a `Commit` follows the completion that gave its block, and in some recordings a batch
//! that wrote it; the response to a copy's `Finish` arrives once `completed` reached the batch that
//! ran the copy. A completion that gives an owner entries is dropped when the owner's `Detach` or
//! `Lend` was passed before it (the first obligation below); a copy's completion is still passed,
//! so the copy runs and ends.
//!
//! ## The interleavings
//!
//! Every order of the scheduler's submissions, and every order in which the two ranks end their
//! batches, with each other and with the submissions: the peer lags when its rank ends a batch after
//! this node's, and its report reaches the node only then. A rank takes its table jobs in the order
//! they were passed and its batches in theirs, and a batch only once it applied the last table job
//! it reads the tables behind; every batch of the recordings has a row on each slot that keeps
//! entries, so it reads the tables behind every completion and stamp passed before it, and a
//! stamp passed before it is applied before it runs. Two interleavings that differ only in when a
//! rank ended a batch relative to a submission that does not wait for `completed` therefore show
//! every rank the same tables at every batch and the same `completed` at every end. The search keeps one interleaving of each
//! such class (a depth-first search with sleep sets) and replays each against a new group; each
//! test states how many its recording has.
//!
//! The group's ranks are on two hosts, so a batch passes the cross-host prepare barrier before it
//! runs: a rank runs batch `n` once every rank has taken it and prepared it. A one-turn reader
//! holds its worker in batch `n - 1` until the test ends that batch, so under [`Turns::One`] a
//! rank ends batch `n` only once every other rank has ended batch `n - 1`; a two-turn reader's
//! worker takes batch `n` while batch `n - 1` is in flight, so under [`Turns::Two`] the ranks end
//! their batches in any order.
//!
//! ## What is asserted after every step
//!
//! The four obligations of the control plane (the buffer pool's assumptions A1 to A4 of
//! `tools/verification/README.md`), with what every rank must hold derived from the requests and
//! their completions:
//!
//! 1. At every batch on every rank, the tables and the device table the runner wrote from their
//!    changes hold exactly the pages the completions passed before the batch gave, at the positions
//!    their requests named, less the entries the `Release`, `Detach` and `Lend` passed before
//!    it took away.
//! 2. Every stamped request returns with the number of batches passed before it: the group's
//!    launched sequence when every rank applied it. By 1, no batch numbered above the stamp reads
//!    an entry the request took away, so the entries had left every rank's table by then. A copy's
//!    `Finish` returns with the batch that ran the copy.
//! 3. When a rank's batch ends, before its worker counts the end, the group's `completed` and the
//!    word the buffer pool reads have not reached the batch; after every step, both equal the last
//!    batch every rank has ended.
//! 4. An entry is writable exactly when it came from `Place`, `Cloned` or a private block of
//!    `Imported` and no `Commit` named it since; a batch resets only pages `Place` gave since
//!    the rank's previous batch whose entry is still writable, since a reset writes them; it starts
//!    every copy passed and neither started nor given up, and no other; the destination of a copy
//!    is no entry until the copy's response gives it.

// The helpers below unwrap, as tests do (`clippy.toml`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};
use engine::batch::{BatchId, BatchOutput, Columns, Row, ScheduleOutput, Shape};
use engine::executor::Route;
use engine::executor::peers::{Liveness, Remote, accept, register};
use engine::executor::upstream::Upstream;
use engine::runner::buckets::Bucket;
use engine::runner::graphs::Graphs;
use engine::runner::{Forward, HostForward, Runner};
use engine::scheduler::Mapping;
use engine::storage::pool::{BlockCopy, PageTable};
use engine::worker::completion::{Status, Submission};
use engine::worker::{Error, Result};
use engine::worker::{Watermark, Worker};
use service::lock;
use storage::runtime::{Completion, GroupId, Medium, OwnerId, Page, Request, RequestId, Stamps};
use storage::{Interest, Key, QueuePair};
use tensor::Tensor;
use testkit::LONG;

/// The worker group, and the arenas each of its ranks maps, by the numbers `Open` gave them: the
/// device arena of the KV blocks and the host pool of their copies.
const GROUP: GroupId = GroupId(3);
const KV: u8 = 0;
const HOST: u8 = 1;

/// The bytes of a page, one rank's part, in either arena. The recordings' copies move a few pages
/// together, far within the workers' copy budget, so every batch starts every copy passed before
/// it.
const PAGE: u64 = 256;
const PARTS: [(u8, u64); 2] = [(KV, PAGE), (HOST, PAGE)];

/// The one class of the recordings, whose block is one page, the positions a block holds, and
/// the slots their owners are kept under.
const CLASS: u8 = 0;
const POSITIONS: u32 = 64;
const SLOTS: [u32; 2] = [1, 2];

/// The group's ranks: this node's worker, then the peer's.
const RANKS: usize = 2;
const PEER: usize = 1;

/// The engine number the peer registers under.
const ENGINE: u64 = 7;

/// The request numbers of the `Finish` requests whose responses are mapped: this plus the copy's.
const RESPONSES: u64 = 1_000;

/// A position of a rank's tables: slot, class and position.
type Position = (u32, u8, u32);

/// The pages of one block, in the order its completion stated them.
type Block = Vec<Page>;

/// A page's place, `(arena, offset)`, by which a copy's destination is known.
type Place = (u32, u64);

/// The copies of one request: its number, and each copy from a page to a page.
type Copies = (u64, Vec<(Page, Page)>);

/// An entry as a completion gives it: class, position, block, and whether a batch may write it.
type Entry = (u8, u32, Block, bool);

// ---- The recordings ----

/// What the scheduler hands the group's workers.
#[derive(Clone, Debug)]
enum Hand {
    /// The completion of request `id`, with the request, under the slot that keeps its entries.
    Map {
        slot: u32,
        id: u64,
        request: Request,
        completion: Completion,
    },
    /// A request the workers apply and stamp.
    Stamp(Request),
    /// The group's next batch.
    Batch,
    /// The buffer pool's response to the `Finish` the workers returned for the copies of request
    /// `copy`, passed under `slot`.
    Response {
        slot: u32,
        copy: u64,
        response: Completion,
    },
}

/// What an event waits for, besides a response's wait for `completed`.
#[derive(Clone, Copy, Debug)]
enum Need {
    /// The named event was passed, or dropped.
    Passed(&'static str),
    /// A batch was passed after the named event: the block it gave was written.
    Written(&'static str),
}

/// One event of a recording.
struct Event {
    name: &'static str,
    hand: Hand,
    needs: Vec<Need>,
}

fn event(name: &'static str, hand: Hand, needs: &[Need]) -> Event {
    Event {
        name,
        hand,
        needs: needs.to_vec(),
    }
}

fn map(slot: u32, id: u64, request: Request, completion: Completion) -> Hand {
    Hand::Map {
        slot,
        id,
        request,
        completion,
    }
}

fn key(byte: u8) -> Key {
    Key([byte; 32])
}

/// Page `index` of arena `arena`.
fn page(arena: u8, index: u32) -> Page {
    Page {
        arena: u32::from(arena),
        offset: u64::from(index) * PAGE,
        bytes: PAGE,
    }
}

fn place(page: &Page) -> Place {
    (page.arena, page.offset)
}

/// Blocks of one page each, at pages `pages` of the device arena.
fn blocks(pages: &[u32]) -> Vec<Block> {
    pages.iter().map(|index| vec![page(KV, *index)]).collect()
}

fn attach(id: u64, owner: u64, slot: u32) -> Hand {
    let request = Request::Attach {
        owner: OwnerId(owner),
        group: GROUP,
    };
    map(slot, id, request, Completion::Attached { slot })
}

/// A `Grow` of the owner's context through the blocks from position `at` on, one per page of
/// `pages`, with the `Place` of those blocks. The first batch writes them.
fn grow(id: u64, owner: u64, slot: u32, at: u32, pages: &[u32]) -> Hand {
    let through = (at + pages.len() as u32) * POSITIONS;
    let request = Request::Grow {
        group: GROUP,
        stamp: 1,
        items: vec![(OwnerId(owner), vec![(CLASS, through)])],
    };
    let placed = Completion::Place {
        owner: OwnerId(owner),
        through,
        blocks: (at..)
            .zip(blocks(pages))
            .map(|(position, block)| (CLASS, position, block))
            .collect(),
    };
    map(slot, id, request, placed)
}

/// A `Pin` of `keys` keys at `at`, the leading ones pinned at `pages`, the others on the host.
fn pin(id: u64, owner: u64, slot: u32, at: u32, keys: u8, pages: &[u32]) -> Hand {
    let request = Request::Pin {
        owner: OwnerId(owner),
        class: CLASS,
        at,
        keys: (0..keys).map(key).collect(),
    };
    let pinned = Completion::Pinned {
        blocks: blocks(pages),
        host: u32::from(keys) - pages.len() as u32,
    };
    map(slot, id, request, pinned)
}

/// The `Copy` that responds to request `id` with one copy of its key from `from` to `to`.
fn copied(id: u64, from: Page, to: Page) -> Completion {
    Completion::Copy {
        group: GROUP,
        keys: vec![key(id as u8)],
        from: vec![from],
        to: vec![to],
        encodings: None,
        parts: Vec::new(),
    }
}

/// A `Load` of one key into position `at`, copied from the host's `from` to the device's `to`.
fn load(id: u64, owner: u64, slot: u32, at: u32, from: Page, to: Page) -> Hand {
    let request = Request::Load {
        owner: OwnerId(owner),
        class: CLASS,
        at,
        keys: vec![key(id as u8)],
    };
    map(slot, id, request, copied(id, from, to))
}

/// A `Clone` of the cached block at `from` into position `at`, whose new block is `to`.
fn clone_block(id: u64, owner: u64, slot: u32, at: u32, from: Page, to: Page) -> Hand {
    let request = Request::Clone {
        owner: OwnerId(owner),
        class: CLASS,
        at,
        key: key(id as u8),
    };
    map(slot, id, request, copied(id, from, to))
}

/// A `Store` of the cached block at `from` to the host's `to`. It names no owner, so no slot.
fn store(id: u64, from: Page, to: Page) -> Hand {
    let request = Request::Store {
        group: GROUP,
        keys: vec![key(id as u8)],
        tier: Medium::Host,
        reservation: None,
    };
    map(0, id, request, copied(id, from, to))
}

/// The import of a lend into owner `owner`'s positions from 0 on, in `slot`: per position, the
/// page of the block it filled, which the owner may write.
fn imported(id: u64, owner: u64, slot: u32, pages: &[u32]) -> Hand {
    let request = Request::Import {
        owner: OwnerId(owner),
        tables: vec![(CLASS, 0, pages.len() as u32)],
        lender: storage::runtime::Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(9),
        },
        follow: false,
        transport: storage::runtime::transport_code(hlse::kv::Transport::Nixl),
        trace: 0,
    };
    let filled = Completion::Imported {
        pages: pages.iter().map(|&index| page(KV, index)).collect(),
    };
    map(slot, id, request, filled)
}

fn release(owner: u64, at: u32, count: u32) -> Hand {
    Hand::Stamp(Request::Release {
        owner: OwnerId(owner),
        class: CLASS,
        at,
        count,
        after: Vec::new(),
    })
}

fn commit(owner: u64, at: u32) -> Hand {
    Hand::Stamp(Request::Commit {
        owner: OwnerId(owner),
        class: CLASS,
        at,
        key: key(at as u8 + 100),
        tokens: 64,
        after: Vec::new(),
    })
}

fn detach(owner: u64) -> Hand {
    Hand::Stamp(Request::Detach {
        owner: OwnerId(owner),
        after: Vec::new(),
    })
}

/// The owner lending its blocks to a handoff.
fn lent(owner: u64) -> Hand {
    Hand::Stamp(Request::Lend {
        owner: OwnerId(owner),
        lease: 1_000,
        after: Vec::new(),
    })
}

fn give_up(copy: u64) -> Hand {
    Hand::Stamp(Request::Finish {
        copy: RequestId(copy),
        ok: false,
        after: Vec::new(),
    })
}

fn respond(copy: u64, slot: u32, response: Completion) -> Hand {
    Hand::Response {
        slot,
        copy,
        response,
    }
}

/// Owner 1 in slot 1 is given two blocks by `Place` and one of two keys by `Pinned`. A `Commit`
/// names the first block, before or after a batch reads it: a batch that follows the `Commit`
/// resets none of its pages, since the entry is read-only from then on. A `Release` takes the
/// second away and another `Place` fills its position again; the `Detach` takes the rest,
/// and drops the completions passed after it.
fn entries() -> Vec<Event> {
    use Need::Passed;

    vec![
        event("attach", attach(1, 1, 1), &[]),
        event("grow", grow(2, 1, 1, 0, &[10, 11]), &[Passed("attach")]),
        event("pin", pin(3, 1, 1, 2, 2, &[20]), &[Passed("grow")]),
        event("b1", Hand::Batch, &[]),
        event("b2", Hand::Batch, &[Passed("b1")]),
        event("commit", commit(1, 0), &[Passed("grow")]),
        event("release", release(1, 1, 1), &[Passed("grow")]),
        event(
            "refill",
            grow(4, 1, 1, 1, &[12]),
            &[Passed("pin"), Passed("release")],
        ),
        event("detach", detach(1), &[Passed("commit"), Passed("release")]),
    ]
}

/// Owner 1 in slot 1 loads a key into position 0 and clones a cached block into position 1; each
/// copy runs with the first batch after its completion, and its response (`Loaded`, `Cloned`)
/// gives the position its destination. A batch writes the clone, a `Commit` names it, and a
/// later batch may read it.
fn copies() -> Vec<Event> {
    use Need::{Passed, Written};

    vec![
        event("attach", attach(1, 1, 1), &[]),
        event(
            "load",
            load(2, 1, 1, 0, page(HOST, 0), page(KV, 30)),
            &[Passed("attach")],
        ),
        event(
            "clone",
            clone_block(3, 1, 1, 1, page(KV, 20), page(KV, 31)),
            &[Passed("load")],
        ),
        event("b1", Hand::Batch, &[]),
        event("b2", Hand::Batch, &[Passed("b1")]),
        event("b3", Hand::Batch, &[Passed("b2")]),
        event("loaded", respond(2, 1, Completion::Loaded), &[]),
        event("cloned", respond(3, 1, Completion::Cloned), &[]),
        event("commit", commit(1, 1), &[Written("cloned")]),
    ]
}

/// A store of a cached block to the host is given up (`Finish { ok: false }`), before or after a
/// batch started it, while owner 1 in slot 1 loads a key whose block stays its own (`Duplicate`).
/// The owner may be detached at any point: the response that would give it the loaded block is
/// then dropped, and the load still runs.
fn give_up_store() -> Vec<Event> {
    use Need::Passed;

    vec![
        event("attach", attach(1, 1, 1), &[]),
        event(
            "load",
            load(2, 1, 1, 0, page(HOST, 0), page(KV, 30)),
            &[Passed("attach")],
        ),
        event("store", store(3, page(KV, 10), page(HOST, 5)), &[]),
        event("give-up", give_up(3), &[Passed("store")]),
        event("duplicate", respond(2, 1, Completion::Duplicate), &[]),
        event("b1", Hand::Batch, &[]),
        event("b2", Hand::Batch, &[Passed("b1")]),
        event("detach", detach(1), &[Passed("attach")]),
    ]
}

/// Owner 1 in slot 1 holds an allocated block and lends it to a handoff (`Lend`); owner 2, in
/// slot 2, imports a lend into two blocks of its own (`Imported`), whose pages no batch resets,
/// and a `Release` takes one away.
fn handoff() -> Vec<Event> {
    use Need::Passed;

    vec![
        event("attach", attach(1, 1, 1), &[]),
        event("grow", grow(2, 1, 1, 0, &[10]), &[Passed("attach")]),
        event("attach-2", attach(3, 2, 2), &[]),
        event(
            "imported",
            imported(4, 2, 2, &[40, 41]),
            &[Passed("attach-2")],
        ),
        event("release", release(2, 0, 1), &[Passed("imported")]),
        event("lent", lent(1), &[Passed("grow")]),
        event("b1", Hand::Batch, &[]),
        event("b2", Hand::Batch, &[Passed("b1")]),
    ]
}

/// The owner a request names, among those whose completions give entries.
fn named(request: &Request) -> Option<u64> {
    match request {
        Request::Grow { items, .. } => items.first().map(|(owner, _)| owner.0),
        Request::Attach { owner, .. }
        | Request::Pin { owner, .. }
        | Request::Take { owner, .. }
        | Request::Import { owner, .. }
        | Request::Load { owner, .. }
        | Request::Clone { owner, .. } => Some(owner.0),
        _ => None,
    }
}

/// The owner whose entries event `index` gives, when it gives any. A copy's completion gives none:
/// the copy runs whatever became of its owner.
fn gives(recording: &[Event], index: usize) -> Option<u64> {
    match &recording[index].hand {
        Hand::Map {
            request,
            completion,
            ..
        } if !matches!(completion, Completion::Copy { .. }) => named(request),
        Hand::Response { copy, .. } => recording.iter().find_map(|event| match &event.hand {
            Hand::Map { id, request, .. } if id == copy => named(request),
            _ => None,
        }),
        _ => None,
    }
}

/// The owner a stamped request takes every entry of: a `Detach`, or a `Lend`.
fn leaves(hand: &Hand) -> Option<u64> {
    match hand {
        Hand::Stamp(Request::Detach { owner, .. } | Request::Lend { owner, .. }) => Some(owner.0),
        _ => None,
    }
}

// ---- The interleavings ----

/// One step of an interleaving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Step {
    /// The scheduler hands the event of this index.
    Hand(usize),
    /// The rank of this index ends the oldest batch it has not ended.
    End(usize),
}

/// What decides the steps an interleaving may take next.
#[derive(Clone)]
struct Progress {
    /// Per event, once it was passed, the number of batches passed before it.
    given: Vec<Option<u64>>,
    /// Per event, whether it was dropped.
    dropped: Vec<bool>,
    batches: u64,
    /// Per rank, the last batch it ended.
    ended: [u64; RANKS],
    /// The copies passed that no batch started and no give-up dropped.
    queued: Vec<u64>,
    /// The batch that started each copy.
    started: BTreeMap<u64, u64>,
}

impl Progress {
    fn new(recording: &[Event]) -> Self {
        Self {
            given: vec![None; recording.len()],
            dropped: vec![false; recording.len()],
            batches: 0,
            ended: [0; RANKS],
            queued: Vec::new(),
            started: BTreeMap::new(),
        }
    }

    fn index(recording: &[Event], name: &str) -> usize {
        recording
            .iter()
            .position(|event| event.name == name)
            .unwrap()
    }

    fn met(&self, recording: &[Event], need: Need) -> bool {
        match need {
            Need::Passed(name) => {
                let index = Self::index(recording, name);
                self.given[index].is_some() || self.dropped[index]
            }
            Need::Written(name) => {
                self.given[Self::index(recording, name)].is_some_and(|before| self.batches > before)
            }
        }
    }

    /// The steps that may come next, with readers serving batches in `turns`: events in the
    /// recording's order, then ends (module documentation, "The interleavings").
    fn enabled(&self, recording: &[Event], turns: Turns) -> Vec<Step> {
        let mut enabled = Vec::new();

        for (index, event) in recording.iter().enumerate() {
            if self.given[index].is_some() || self.dropped[index] {
                continue;
            }
            // A copy's `Finish` is responded to once `completed` reached the batch that ran it.
            let ready = match &event.hand {
                Hand::Response { copy, .. } => self
                    .started
                    .get(copy)
                    .is_some_and(|batch| self.ended.iter().all(|ended| ended >= batch)),
                _ => true,
            };
            if ready && event.needs.iter().all(|need| self.met(recording, *need)) {
                enabled.push(Step::Hand(index));
            }
        }

        for (rank, ended) in self.ended.iter().enumerate() {
            // Under one turn a rank runs its next batch once every other rank ended the batch
            // before it, which frees that rank's worker to prepare the next one.
            let prepared = turns == Turns::Two || self.ended.iter().all(|other| other >= ended);
            if *ended < self.batches && prepared {
                enabled.push(Step::End(rank));
            }
        }
        enabled
    }

    fn take(&mut self, recording: &[Event], step: Step) {
        let index = match step {
            Step::End(rank) => {
                self.ended[rank] += 1;
                return;
            }
            Step::Hand(index) => index,
        };
        self.given[index] = Some(self.batches);

        let hand = &recording[index].hand;
        match hand {
            Hand::Batch => {
                self.batches += 1;
                for copy in self.queued.drain(..) {
                    self.started.insert(copy, self.batches);
                }
            }
            Hand::Map {
                id,
                completion: Completion::Copy { .. },
                ..
            } => self.queued.push(*id),
            Hand::Stamp(Request::Finish { copy, .. }) => {
                self.queued.retain(|queued| *queued != copy.0);
            }
            _ => {}
        }

        // Obligation 1: what gives the leaving owner entries is dropped once its leave is passed.
        if let Some(owner) = leaves(hand) {
            for other in 0..recording.len() {
                if self.given[other].is_none() && gives(recording, other) == Some(owner) {
                    self.dropped[other] = true;
                }
            }
        }
    }
}

/// Whether `a` and `b` lead from a state to the same state and the same observations in either
/// order: a submission and the end of a rank's batch, unless the submission waits for `completed`.
fn independent(recording: &[Event], a: Step, b: Step) -> bool {
    match (a, b) {
        (Step::Hand(event), Step::End(_)) | (Step::End(_), Step::Hand(event)) => {
            !matches!(recording[event].hand, Hand::Response { .. })
        }
        _ => false,
    }
}

/// Every interleaving of `recording` with readers serving batches in `turns`, up to the order of
/// independent steps: a depth-first search that puts a step to sleep once its subtree is
/// explored, and keeps it asleep below the steps independent of it.
fn interleavings(recording: &[Event], turns: Turns) -> Vec<Vec<Step>> {
    fn explore(
        recording: &[Event],
        turns: Turns,
        progress: &Progress,
        path: &mut Vec<Step>,
        mut asleep: BTreeSet<Step>,
        paths: &mut Vec<Vec<Step>>,
    ) {
        let enabled = progress.enabled(recording, turns);
        if enabled.is_empty() {
            paths.push(path.clone());
            return;
        }

        for step in enabled {
            if asleep.contains(&step) {
                continue;
            }
            let mut next = progress.clone();
            next.take(recording, step);
            let still = asleep
                .iter()
                .copied()
                .filter(|other| independent(recording, step, *other))
                .collect();

            path.push(step);
            explore(recording, turns, &next, path, still, paths);
            path.pop();
            asleep.insert(step);
        }
    }

    let mut paths = Vec::new();
    explore(
        recording,
        turns,
        &Progress::new(recording),
        &mut Vec::new(),
        BTreeSet::new(),
        &mut paths,
    );
    paths
}

// ---- What every rank must hold ----

/// What every rank's tables must hold after the jobs passed so far: each completion's blocks at the
/// positions its request named, writable when the block is the owner's private one, until a stamped
/// request takes them away or a `Commit` seals them.
#[derive(Default)]
struct Expected {
    /// The slot each owner's entries are kept under.
    slots: BTreeMap<u64, u32>,
    /// The block at each position, whether a batch may write it, and its owner.
    entries: BTreeMap<Position, (Block, bool, u64)>,
    /// The positions `Place` gave since the last batch. A reset writes the pages, so the
    /// next batch may reset those that are still writable, and no other.
    fresh: BTreeSet<Position>,
    /// The copies no batch started, in the order their completions were passed.
    queued: Vec<Copies>,
    /// Per copy of a load or a clone, its owner and the entries its response gives.
    awaited: BTreeMap<u64, (u64, Vec<Entry>)>,
    /// The destinations of the copies passed that no response made entries: their copy alone
    /// writes them.
    destinations: BTreeSet<Place>,
}

/// What a batch must see on every rank.
struct View {
    tables: BTreeMap<Position, (Block, bool)>,
    /// The positions whose pages the batch may reset.
    fresh: BTreeSet<Position>,
    copies: Vec<Copies>,
    destinations: BTreeSet<Place>,
}

impl Expected {
    fn give(&mut self, owner: u64, slot: u32, entry: Entry) {
        let (class, position, block, writable) = entry;
        self.entries
            .insert((slot, class, position), (block, writable, owner));
    }

    /// Queues the copies of request `id`, whose response gives `fills` (owner, class, first
    /// position, whether a batch may write them) their destinations.
    fn queue(&mut self, id: u64, from: &[Page], to: &[Page], fills: Option<(u64, u8, u32, bool)>) {
        let pages = from.iter().copied().zip(to.iter().copied()).collect();
        self.queued.push((id, pages));
        self.destinations.extend(to.iter().map(place));

        // A block of the class is one page: each destination fills one position.
        if let Some((owner, class, at, writable)) = fills {
            let entries = (0..)
                .zip(to)
                .map(|(index, page)| (class, at + index, vec![*page], writable))
                .collect();
            self.awaited.insert(id, (owner, entries));
        }
    }

    fn map(&mut self, slot: u32, id: u64, request: &Request, completion: &Completion) {
        match (request, completion) {
            (Request::Attach { owner, .. }, Completion::Attached { slot }) => {
                self.slots.insert(owner.0, *slot);
            }
            (Request::Grow { .. }, Completion::Place { owner, blocks, .. }) => {
                for (class, position, block) in blocks {
                    self.give(owner.0, slot, (*class, *position, block.clone(), true));
                    self.fresh.insert((slot, *class, *position));
                }
            }
            (
                Request::Pin {
                    owner, class, at, ..
                },
                Completion::Pinned { blocks, .. },
            ) => {
                for (index, block) in (0..).zip(blocks) {
                    self.give(owner.0, slot, (*class, at + index, block.clone(), false));
                }
            }
            (
                Request::Take {
                    owner, class, at, ..
                },
                Completion::Taken { blocks },
            ) => {
                for (index, block) in (0..).zip(blocks) {
                    self.give(owner.0, slot, (*class, at + index, block.clone(), false));
                }
            }
            (Request::Import { owner, tables, .. }, Completion::Imported { pages }) => {
                let positions = tables
                    .iter()
                    .flat_map(|&(class, at, count)| (at..at + count).map(move |at| (class, at)));
                for ((class, position), page) in positions.zip(pages) {
                    self.give(owner.0, slot, (class, position, vec![*page], true));
                }
            }
            (
                Request::Load {
                    owner, class, at, ..
                },
                Completion::Copy { from, to, .. },
            ) => {
                self.queue(id, from, to, Some((owner.0, *class, *at, false)));
            }
            (
                Request::Clone {
                    owner, class, at, ..
                },
                Completion::Copy { from, to, .. },
            ) => {
                self.queue(id, from, to, Some((owner.0, *class, *at, true)));
            }
            (_, Completion::Copy { from, to, .. }) => self.queue(id, from, to, None),
            (
                Request::Finish { copy, .. },
                Completion::Loaded | Completion::Duplicate | Completion::Cloned,
            ) => {
                if let Some((owner, entries)) = self.awaited.remove(&copy.0) {
                    for entry in entries {
                        for page in &entry.2 {
                            self.destinations.remove(&place(page));
                        }
                        self.give(owner, slot, entry);
                    }
                }
            }
            _ => {}
        }
    }

    fn stamp(&mut self, request: &Request) {
        match request {
            Request::Release {
                owner,
                class,
                at,
                count,
                ..
            } => {
                let released = *at..at + count;
                self.entries.retain(|&(_, held, position), (.., holder)| {
                    *holder != owner.0 || held != *class || !released.contains(&position)
                });
            }
            Request::Detach { owner, .. } | Request::Lend { owner, .. } => {
                self.slots.remove(&owner.0);
                self.entries.retain(|_, (.., holder)| *holder != owner.0);
                self.awaited.retain(|_, (holder, _)| *holder != owner.0);
            }
            Request::Commit {
                owner, class, at, ..
            } => {
                let slot = self.slots.get(&owner.0).copied().unwrap_or_default();
                if let Some((_, writable, holder)) = self.entries.get_mut(&(slot, *class, *at))
                    && *holder == owner.0
                {
                    *writable = false;
                }
            }
            // A give-up drops a copy no batch started; a copy a batch ran ended with it.
            Request::Finish { copy, .. } => {
                if let Some(index) = self.queued.iter().position(|(id, _)| *id == copy.0) {
                    let (_, pages) = self.queued.remove(index);
                    self.awaited.remove(&copy.0);
                    for (_, to) in pages {
                        self.destinations.remove(&place(&to));
                    }
                }
            }
            _ => {}
        }

        let entries = &self.entries;
        self.fresh.retain(|position| entries.contains_key(position));
    }

    /// The next batch: what every rank must see when it runs it, with the copies it starts.
    fn batch(&mut self) -> View {
        View {
            tables: self
                .entries
                .iter()
                .map(|(&position, (block, writable, _))| (position, (block.clone(), *writable)))
                .collect(),
            fresh: std::mem::take(&mut self.fresh)
                .into_iter()
                .filter(|position| self.entries.get(position).is_some_and(|entry| entry.1))
                .collect(),
            copies: std::mem::take(&mut self.queued),
            destinations: self.destinations.clone(),
        }
    }
}

impl View {
    /// Whether `seen`, what a rank's runner stated of the batch, is what the batch must see.
    fn check(&self, seen: &Seen) -> std::result::Result<(), String> {
        let at = format!("batch {} on rank {}", seen.batch, seen.rank);
        let blocks = |tables: &BTreeMap<Position, (Block, bool)>| -> BTreeMap<Position, Block> {
            tables
                .iter()
                .map(|(&position, (block, _))| (position, block.clone()))
                .collect()
        };
        let given = blocks(&self.tables);

        if blocks(&seen.tables) != given {
            return Err(format!(
                "obligation 1: {at} reads the entries {:?}; the completions passed before it give \
                 {given:?}, less what the requests stamped before it took away",
                blocks(&seen.tables)
            ));
        }
        if seen.device != given {
            return Err(format!(
                "obligation 1: {at} reads the device table {:?}, written from the tables' \
                 changes, and the tables hold {given:?}",
                seen.device
            ));
        }
        if seen.tables != self.tables {
            return Err(format!(
                "obligation 4: {at} may write {:?}; only {:?} came from `Place`, `Cloned` or \
                 `Imported` with no `Commit` since",
                writable(&seen.tables),
                writable(&self.tables)
            ));
        }
        if let Some(position) = seen.resets.difference(&self.fresh).next() {
            return Err(format!(
                "obligation 4: {at} resets the pages at {position:?}, which no `Place` gave \
                 since the rank's previous batch, or which a `Commit` sealed"
            ));
        }
        if seen.copies != self.copies {
            return Err(format!(
                "obligation 4: {at} starts the copies {:?}; those passed before it and neither \
                 started nor given up are {:?}",
                seen.copies, self.copies
            ));
        }
        if let Some((position, (block, _))) = seen.tables.iter().find(|(_, (block, _))| {
            block
                .iter()
                .any(|page| self.destinations.contains(&place(page)))
        }) {
            return Err(format!(
                "obligation 4: {at} addresses {block:?} at {position:?}, the destination of a copy \
                 whose response has not given it"
            ));
        }
        Ok(())
    }
}

/// The positions of `tables` a batch may write.
fn writable(tables: &BTreeMap<Position, (Block, bool)>) -> Vec<Position> {
    tables
        .iter()
        .filter(|(_, (_, writable))| *writable)
        .map(|(position, _)| *position)
        .collect()
}

// ---- The ranks ----

/// What a rank's runner stated of one batch when it began to run it.
#[derive(Debug)]
struct Seen {
    rank: usize,
    batch: u64,
    /// Every entry of the tables, with whether a batch may write it.
    tables: BTreeMap<Position, (Block, bool)>,
    /// The device table the runner wrote from the tables' changes.
    device: BTreeMap<Position, Block>,
    /// The positions whose pages the changes since the rank's previous batch asked to reset.
    resets: BTreeSet<Position>,
    /// The copies that started with the batch.
    copies: Vec<Copies>,
}

/// What the ranks of one group share with the test: the group's `completed` as the scheduler
/// node knows it, the word the buffer pool reads, and what a runner found wrong.
struct Watch {
    watermark: Arc<Watermark>,
    /// The buffer pool's end of the queue pair whose register 0 holds the group's word.
    pool: Mutex<QueuePair>,
    /// A second handle of the buffer pool's end, whose doorbell the test sleeps on until the
    /// group raises its word: the ranks' threads read the word through `pool` meanwhile.
    waiter: Mutex<QueuePair>,
    violations: Mutex<Vec<String>>,
}

impl Watch {
    fn word(&self) -> u64 {
        lock(&self.pool).register(0).load(Ordering::Acquire)
    }

    /// Notes a breach of obligation 3 when the group's `completed`, or the word the buffer pool
    /// reads, has reached batch `batch`, whose end `rank` has not reported.
    fn below(&self, rank: usize, batch: u64) {
        let completed = self.watermark.completed();
        let word = self.word();

        if completed >= batch || word >= batch {
            lock(&self.violations).push(format!(
                "obligation 3: the group's completed is {completed} and the buffer pool reads \
                 {word} while rank {rank} has not ended batch {batch}"
            ));
        }
    }
}

/// How a [`Reader`] serves a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turns {
    /// In `Runner::execute`, which holds the worker until the test releases the batch.
    One,
    /// As a step in flight: `Runner::start` states what the batch reads and returns, and the
    /// test's release of the batch wakes the worker for `Runner::execute`, which lands it.
    Two,
}

/// What `Runner::start` is given to wake the worker with.
type Resume = Arc<dyn Fn() + Send + Sync>;

/// The steps a two-turn reader launched and the test has not released, oldest first; `closed`
/// once the test dropped its end, after which every step lands at once.
#[derive(Default)]
struct Flights {
    steps: VecDeque<Resume>,
    closed: bool,
}

/// A rank's runner over [`Graphs::meta`]: it states what each batch reads, and holds the batch
/// until the test releases it, which is when the batch's device work ends.
struct Reader {
    rank: usize,
    functions: Vec<String>,
    graphs: Graphs,
    turns: Turns,
    /// The device block table, as the runner writes it from the changes it is passed.
    device: BTreeMap<Position, Block>,
    resets: BTreeSet<Position>,
    /// The copies issued for the batch that runs next.
    copies: Vec<Copies>,
    entered: Sender<Seen>,
    /// The test's releases, which a one-turn reader takes itself; a two-turn reader's releases
    /// are taken by a thread of its own, which wakes the worker for the oldest step in `flights`.
    release: Option<Receiver<()>>,
    flights: Arc<Mutex<Flights>>,
    /// The batches launched by `start` whose landing has not run.
    launched: BTreeSet<u64>,
    /// Where the runner reports a batch ended, once it checked `completed` at its end.
    left: Sender<u64>,
    watch: Arc<Watch>,
}

impl Reader {
    /// What `batch` reads of `tables` and of what the runner was passed since its last batch.
    fn seen(&mut self, batch: &ScheduleOutput, tables: &PageTable) -> Seen {
        let mut entries = BTreeMap::new();
        for slot in SLOTS {
            for (position, block) in tables.entries(slot, CLASS) {
                let writable = tables.writable(slot, CLASS, position);
                entries.insert((slot, CLASS, position), (block.to_vec(), writable));
            }
        }
        Seen {
            rank: self.rank,
            batch: batch.id.0,
            tables: entries,
            device: self.device.clone(),
            resets: std::mem::take(&mut self.resets),
            copies: std::mem::take(&mut self.copies),
        }
    }

    /// ScheduleOutput `number` ended: the last moment before the worker learns it, `completed` only rises,
    /// so it has not reached the batch at any earlier moment either.
    fn left(&self, number: u64) {
        self.watch.below(self.rank, number);
        let _ = self.left.send(number);
    }
}

/// Takes the test's releases of a two-turn reader's steps: each wakes the worker for the oldest
/// step in flight, and once the test drops its end every step left lands, and so does every
/// later one.
fn release_flights(released: Receiver<()>, flights: Arc<Mutex<Flights>>) {
    std::thread::spawn(move || {
        while released.recv().is_ok() {
            let resume = lock(&flights).steps.pop_front();
            if let Some(resume) = resume {
                resume();
            }
        }

        let left = {
            let mut flights = lock(&flights);
            flights.closed = true;
            std::mem::take(&mut flights.steps)
        };
        for resume in left {
            resume();
        }
    });
}

impl Forward for Reader {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, _bucket: &Bucket) -> Result<Vec<Tensor>> {
        Ok(Vec::new())
    }

    fn idle_inputs(&self, _bucket: &Bucket, _columns: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> Arc<dyn ops::Packages> {
        crate::device::packages()
    }
}

impl Runner for Reader {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(HostForward::new(
            graphs,
            crate::device::packages(),
        )))
    }

    fn prepare_inputs(&mut self, _batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        Err(Error::Unsupported("the reader runs no forward".to_owned()))
    }

    /// A two-turn reader launches the batch: it states what the batch reads now, as a device
    /// step reads its tables when it is issued, and returns with the step in flight.
    fn start(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        tables: &PageTable,
        resume: Resume,
    ) -> Result<bool> {
        if self.turns == Turns::One {
            return Ok(false);
        }

        // The step is queued for its release before the test can see it and release it.
        {
            let mut flights = lock(&self.flights);
            if flights.closed {
                return Ok(false);
            }
            flights.steps.push_back(resume);
        }
        self.launched.insert(batch.id.0);
        let seen = self.seen(batch, tables);
        let _ = self.entered.send(seen);
        Ok(true)
    }

    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<platform::Event<platform::Completed, BatchOutput>> {
        let number = batch.id.0;

        // The landing of a step `start` launched, which the test's release woke: it reads no
        // table.
        if self.launched.remove(&number) {
            self.left(number);
            return issued_nothing();
        }

        // The batch's device work ends when the test releases it, or drops its end at a close.
        let seen = self.seen(batch, tables);
        let _ = self.entered.send(seen);
        if let Some(release) = &self.release {
            let _ = release.recv();
        }
        self.left(number);
        issued_nothing()
    }

    fn write_tables(&mut self, tables: &PageTable) -> Result<platform::Event<platform::Pending>> {
        for entry in tables.pending() {
            let position = (entry.slot, entry.class, entry.position);
            if entry.pages.is_empty() {
                self.device.remove(&position);
            } else {
                self.device.insert(position, entry.pages.to_vec());
            }
            if entry.reset {
                self.resets.insert(position);
            }
        }
        Ok(platform::Event::empty())
    }

    /// The rank's device arena and the host pool of its copies, which its tables map.
    fn maps(&mut self, region: u8) -> bool {
        [KV, HOST].contains(&region)
    }

    fn copy(&mut self, copies: &[BlockCopy]) -> engine::runner::CopyWork {
        self.copies.extend(
            copies
                .iter()
                .map(|copy| (copy.request.0, copy.pages.clone())),
        );
        engine::runner::CopyWork::immediate(platform::Event::pending(
            Ok(()),
            Vec::new(),
            Vec::new(),
        ))
    }
}

/// The end of a batch of the reader, which holds no device and issues nothing: its work ends as
/// it is made.
fn issued_nothing() -> Result<platform::Event<platform::Completed, BatchOutput>> {
    platform::Event::pending(BatchOutput::default(), Vec::new(), Vec::new())
        .wait()
        .map_err(Error::from)
}

/// The test's ends of a rank: the batches it runs, their release, and the report of their end.
struct Ends {
    seen: Receiver<Seen>,
    release: Sender<()>,
    left: Receiver<u64>,
}

/// The worker with no device of rank `rank` (the test's number), reporting to `sequences` as
/// rank `place`, its reader serving batches in `turns`, with the test's ends of it. The worker
/// starts with `background`, the capability of the replay's thread.
fn worker(
    background: &platform::Background,
    rank: usize,
    place: usize,
    watermark: &Arc<Watermark>,
    watch: &Arc<Watch>,
    turns: Turns,
) -> (Arc<Worker>, Ends) {
    let (entered, seen) = crossbeam_channel::unbounded();
    let (release, released) = crossbeam_channel::unbounded();
    let (left, ended) = crossbeam_channel::unbounded();
    let kernels = Arc::new(engine::modules::meta_generation(1));

    let flights = Arc::new(Mutex::new(Flights::default()));
    let release_taken = match turns {
        Turns::One => Some(released),
        Turns::Two => {
            release_flights(released, Arc::clone(&flights));
            None
        }
    };
    let runner = Reader {
        rank,
        functions: vec!["decode".to_owned()],
        graphs: Graphs::meta(Arc::clone(&kernels), 0),
        turns,
        device: BTreeMap::new(),
        resets: BTreeSet::new(),
        copies: Vec::new(),
        entered,
        release: release_taken,
        flights,
        launched: BTreeSet::new(),
        left,
        watch: Arc::clone(watch),
    };
    let worker = Worker::spawn(
        background,
        None,
        vec![Box::new(runner)],
        kernels,
        PageTable::new(GROUP, &PARTS, &[1]),
        Arc::clone(watermark),
        place,
        engine::worker::WorkerTelemetry::default(),
    )
    .unwrap();

    let ends = Ends {
        seen,
        release,
        left: ended,
    };
    (Arc::new(worker), ends)
}

/// What the replays of one recording share: the node's peer listener, and the peer's liveness,
/// which notes the close of each replay's link as a loss.
struct Peers {
    listener: service::Listener,
    liveness: Arc<Liveness>,
}

impl Peers {
    fn new() -> Self {
        Self {
            listener: service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap(),
            liveness: Liveness::new(Arc::new(|| {})),
        }
    }
}

/// One group under test: the scheduler node's route over its rank and the link to the peer's.
struct Group {
    route: Route,
    ends: [Ends; RANKS],
    watch: Arc<Watch>,
    remote: Arc<Remote>,
    upstream: Upstream,
}

impl Group {
    fn start(background: &platform::Background, peers: &Peers, turns: Turns) -> Self {
        let pool = QueuePair::create(4096, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let waiter = QueuePair::open(pool.duplicate().unwrap(), false).unwrap();
        let watermark = Watermark::new(GROUP, RANKS, vec![(engine, 0)]);
        let watch = Arc::new(Watch {
            watermark: Arc::clone(&watermark),
            pool: Mutex::new(pool),
            waiter: Mutex::new(waiter),
            violations: Mutex::default(),
        });

        // The peer process: its one rank of the group, serving what the node hands it.
        let address = peers.listener.endpoint().to_string();
        let dialling =
            std::thread::spawn(move || register(&address, PEER as u32, ENGINE, LONG).unwrap());
        let (first, channel) = accept(&peers.listener, 1, ENGINE, LONG)
            .unwrap()
            .pop()
            .unwrap();
        let held = Watermark::new(GROUP, 1, Vec::new());
        let (far, far_ends) = worker(background, PEER, 0, &held, &watch, turns);
        let ranks = Route::new(vec![held], vec![far], Vec::new()).unwrap();
        // The scheduler node runs no operation of the data plane here.
        let upstream = Upstream::serve_jobs(
            dialling.join().unwrap(),
            Arc::new(ranks),
            Arc::clone(&peers.liveness),
        )
        .unwrap();

        // The scheduler node: its rank 0, and the link that holds rank 1.
        let (near, near_ends) = worker(background, 0, 0, &watermark, &watch, turns);
        let remote = Remote::spawn(first, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let route = Route::new(
            vec![watermark],
            vec![near],
            vec![(vec![GROUP], Arc::clone(&remote))],
        )
        .unwrap();

        Self {
            route,
            ends: [near_ends, far_ends],
            watch,
            remote,
            upstream,
        }
    }

    /// Ends the group: every batch still held ends, the node closes its link first, so it never
    /// reads the peer's close as a loss, and every rank's thread is joined.
    fn close(self) {
        let Self {
            route,
            ends,
            remote,
            upstream,
            ..
        } = self;

        drop(ends);
        remote.close();
        upstream.close();
        drop(route);
    }
}

// ---- A replay ----

/// A job passed to the group, with what its submission must return.
struct Job {
    event: usize,
    submission: Submission,
    returns: Vec<Request>,
    /// The last batch every rank must have ended for the job to have completed: those passed
    /// before it, or a batch's own number.
    due: u64,
    /// What it returned, once that was checked.
    returned: Option<Vec<Request>>,
}

/// One interleaving replayed against a new group, with what the group must do at every step.
struct Replay<'a> {
    recording: &'a [Event],
    group: Group,
    expected: Expected,
    /// Per batch passed, in order, what every rank must see when it runs it.
    views: Vec<View>,
    /// Per rank, the last batch it ended.
    ended: [u64; RANKS],
    jobs: Vec<Job>,
    /// The job of each batch, by number.
    batches: BTreeMap<u64, usize>,
    /// The batch that started each copy.
    started: BTreeMap<u64, u64>,
}

/// `request`, a request the workers stamp, with the stamps `stamps`.
fn stamped(request: &Request, stamps: Stamps) -> Request {
    let mut request = request.clone();
    match &mut request {
        Request::Detach { after, .. }
        | Request::Release { after, .. }
        | Request::Commit { after, .. }
        | Request::Seal { after, .. }
        | Request::Lend { after, .. }
        | Request::Replicate { after, .. }
        | Request::Moved { after, .. }
        | Request::Finish { after, .. } => *after = stamps,
        Request::Attach { .. }
        | Request::Pin { .. }
        | Request::Take { .. }
        | Request::Clone { .. }
        | Request::Evict { .. }
        | Request::EvictHost { .. }
        | Request::Load { .. }
        | Request::Store { .. }
        | Request::Save { .. }
        | Request::Restore { .. }
        | Request::Prefetch { .. }
        | Request::List
        | Request::SetTarget { .. }
        | Request::Import { .. }
        | Request::Grow { .. }
        | Request::Reply { .. }
        | Request::Instance
        | Request::Lease { .. }
        | Request::Owners
        | Request::SwapOut { .. }
        | Request::Admission { .. } => {}
    }
    request
}

/// The group's batch numbered `number`: one row of one request on each slot that keeps entries,
/// which no forward reads. Its rows make it read every owner's entries, so a rank runs it behind
/// every completion and stamp passed before it (module documentation, "The interleavings"). A
/// batch with requests is one a runner may serve in two turns (`Runner::start`).
fn batch(number: u64) -> ScheduleOutput {
    let mut columns = Columns::default();
    let mut requests = Vec::with_capacity(SLOTS.len());
    for (row, slot) in (0u32..).zip(SLOTS) {
        columns.rows.calls.push(Row {
            slot,
            function: Cow::Borrowed("decode"),
            cache_group: 0,
            rows: row..row + 1,
        });
        requests.push(proto::request::RequestId(
            number * SLOTS.len() as u64 + u64::from(row),
        ));
    }
    let rows = SLOTS.len() as u32;

    ScheduleOutput {
        id: BatchId(number),
        group: GROUP,
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: Shape::step("decode", engine::batch::StepMode::DECODE_GREEDY, rows, rows),
        requests,
        columns,
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

impl<'a> Replay<'a> {
    fn new(
        background: &platform::Background,
        recording: &'a [Event],
        peers: &Peers,
        turns: Turns,
    ) -> Self {
        Self {
            recording,
            group: Group::start(background, peers, turns),
            expected: Expected::default(),
            views: Vec::new(),
            ended: [0; RANKS],
            jobs: Vec::new(),
            batches: BTreeMap::new(),
            started: BTreeMap::new(),
        }
    }

    /// Takes `step`, then checks what it must have brought about.
    fn step(&mut self, step: Step) -> std::result::Result<(), String> {
        match step {
            Step::Hand(index) => self.hand(index)?,
            Step::End(rank) => self.end(rank)?,
        }

        if let Some(violation) = lock(&self.group.watch.violations).first() {
            return Err(violation.clone());
        }
        let reached = self.ended.iter().copied().min().unwrap_or_default();
        for index in 0..self.jobs.len() {
            if self.jobs[index].returned.is_none() && self.jobs[index].due <= reached {
                self.check(index)?;
            }
        }
        self.converge()
    }

    fn push(&mut self, event: usize, submitted: Result<Submission>, returns: Vec<Request>) {
        // A job is pushed once its batch, if it is one, has its view: either way every rank has
        // reached it once it ended the batches passed so far.
        self.jobs.push(Job {
            event,
            submission: submitted.unwrap(),
            returns,
            due: self.views.len() as u64,
            returned: None,
        });
    }

    fn hand(&mut self, index: usize) -> std::result::Result<(), String> {
        match self.recording[index].hand.clone() {
            Hand::Map {
                slot,
                id,
                request,
                completion,
            } => {
                self.expected.map(slot, id, &request, &completion);
                let submitted = self.group.route.map(
                    GROUP,
                    vec![Mapping {
                        slot,
                        id: RequestId(id),
                        request: Some(request),
                        completion,
                    }],
                );
                self.push(index, submitted, Vec::new());
            }
            Hand::Stamp(request) => {
                // Every rank applies the request after the batches passed before it and before
                // those passed after it, and stamps it with the last of them; a `Finish` of a
                // copy a batch started with the batch it started with, once it ended.
                self.expected.stamp(&request);
                let stamp = match &request {
                    Request::Finish { copy, .. } => self.started.get(&copy.0).copied(),
                    _ => None,
                };
                let stamp = stamp.unwrap_or(self.views.len() as u64);
                let returns = vec![stamped(&request, vec![(GROUP, stamp)])];
                let submitted = self.group.route.stamp(GROUP, vec![request]);
                self.push(index, submitted, returns);
            }
            Hand::Batch => {
                let number = self.views.len() as u64 + 1;
                let view = self.expected.batch();
                // The batch returns the start of each copy that started with it: the copy's
                // `Finish`, neither applied nor stamped.
                let returns = view
                    .copies
                    .iter()
                    .map(|(copy, _)| Request::Finish {
                        copy: RequestId(*copy),
                        ok: true,
                        after: Vec::new(),
                    })
                    .collect();
                for (copy, _) in &view.copies {
                    self.started.insert(*copy, number);
                }
                self.views.push(view);

                let submitted = self.group.route.submit(batch(number));
                self.batches.insert(number, self.jobs.len());
                self.push(index, submitted, returns);
            }
            Hand::Response {
                slot,
                copy,
                response,
            } => {
                // The scheduler hands the response with the `Finish` it submitted: the start the
                // batch that ran the copy returned, which every rank has ended, stamped with that
                // batch once the copy ended (a reader's copies end as they are issued).
                let number = self.started[&copy];
                let job = self.batches[&number];
                let mut finish = self.jobs[job]
                    .returned
                    .iter()
                    .flatten()
                    .find(|request| {
                        matches!(request, Request::Finish { copy: ran, .. } if ran.0 == copy)
                    })
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "obligation 2: the batch that ran copy {copy} returned no start for it"
                        )
                    })?;
                if let Request::Finish { after, .. } = &mut finish {
                    *after = vec![(GROUP, number)];
                }

                self.expected
                    .map(slot, RESPONSES + copy, &finish, &response);
                let submitted = self.group.route.map(
                    GROUP,
                    vec![Mapping {
                        slot,
                        id: RequestId(RESPONSES + copy),
                        request: Some(finish),
                        completion: response,
                    }],
                );
                self.push(index, submitted, Vec::new());
            }
        }
        Ok(())
    }

    fn end(&mut self, rank: usize) -> std::result::Result<(), String> {
        let batch = self.ended[rank] + 1;
        let ends = &self.group.ends[rank];
        let seen = ends
            .seen
            .recv_timeout(LONG)
            .map_err(|_| format!("rank {rank} did not run batch {batch}"))?;
        if seen.batch != batch {
            return Err(format!(
                "rank {rank} ran batch {} where batch {batch} was next",
                seen.batch
            ));
        }
        self.views[batch as usize - 1].check(&seen)?;

        ends.release.send(()).unwrap();
        match ends.left.recv_timeout(LONG) {
            Ok(left) if left == batch => {}
            _ => return Err(format!("rank {rank} did not end batch {batch}")),
        }
        self.ended[rank] = batch;
        Ok(())
    }

    /// Whether job `index`, which every rank has reached, returned what it must.
    fn check(&mut self, index: usize) -> std::result::Result<(), String> {
        let job = &mut self.jobs[index];
        let name = self.recording[job.event].name;

        match job.submission.wait_timeout(LONG) {
            Some(Status::Success((_, returned))) if returned == job.returns => {
                job.returned = Some(returned);
                Ok(())
            }
            Some(Status::Success((_, returned))) => Err(format!(
                "obligation 2: {name} returned {returned:?}; the group's launched sequence makes \
                 it {:?}",
                job.returns
            )),
            Some(Status::Failed(error)) => Err(format!("{name} failed: {error}")),
            Some(Status::Cancelled) => Err(format!("{name} was cancelled")),
            None => Err(format!(
                "{name} did not complete once every rank reached it"
            )),
        }
    }

    /// Waits until the group's `completed` and the buffer pool's word reach the last batch every
    /// rank ended, and fails when either passes it or stays below it.
    ///
    /// The group raises its `completed` before it writes the word and rings the buffer pool's
    /// doorbell, so the test sleeps on that doorbell between looks.
    fn converge(&self) -> std::result::Result<(), String> {
        let ended = self.ended.iter().copied().min().unwrap_or_default();
        let deadline = Instant::now() + LONG;
        let waiter = lock(&self.group.watch.waiter);

        loop {
            // The counts before the look: a word raised after it rings the doorbell.
            let seen = waiter.signals();
            let completed = self.group.route.completed(GROUP).unwrap();
            let word = self.group.watch.word();
            if completed > ended || word > ended {
                return Err(format!(
                    "obligation 3: the group's completed is {completed} and the buffer pool reads \
                     {word}, past batch {ended}, the last every rank ended"
                ));
            }
            if completed == ended && word == ended {
                return Ok(());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !waiter
                .wait(Interest::REGISTERS, seen, Some(remaining))
                .unwrap()
            {
                return Err(format!(
                    "obligation 3: the group's completed stays at {completed} and the buffer pool \
                     reads {word} once every rank ended batch {ended}"
                ));
            }
        }
    }
}

/// `path` in words, for a failure.
fn describe(recording: &[Event], path: &[Step]) -> String {
    let words: Vec<String> = path
        .iter()
        .map(|step| match step {
            Step::Hand(index) => recording[*index].name.to_owned(),
            Step::End(rank) => format!("rank {rank} ends a batch"),
        })
        .collect();
    words.join(", ")
}

/// Replays every interleaving of `recording`, of which there are `count`, with readers serving
/// batches in `turns`, and fails at the first step where the group breaks an obligation, with the
/// steps that led to it. The replays run on a thread `platform::background::run` started, whose
/// capability starts each group's workers.
fn replay_all(recording: &[Event], count: usize, turns: Turns) {
    let paths = interleavings(recording, turns);
    assert_eq!(paths.len(), count, "the interleavings of the recording");

    platform::background::run(platform::Admission::Immediate, |background| {
        let peers = Peers::new();
        for path in &paths {
            let mut replay = Replay::new(background, recording, &peers, turns);
            let failed = path
                .iter()
                .enumerate()
                .find_map(|(at, step)| replay.step(*step).err().map(|finding| (at + 1, finding)));

            replay.group.close();
            if let Some((steps, finding)) = failed {
                panic!(
                    "{finding}\nwith readers in {turns:?} turns, after: {}",
                    describe(recording, &path[..steps])
                );
            }
        }
    });
}

/// 1,992 interleavings, with a batch held in its one turn, which the prepare barrier orders
/// against the other rank's end of the batch before it.
#[test]
fn placed_and_pinned_entries_are_read_until_their_release_and_detach() {
    replay_all(&entries(), 1_992, Turns::One);
}

/// 2,988 interleavings, with each step in flight across two turns.
#[test]
fn placed_and_pinned_entries_are_read_until_their_release_and_detach_with_steps_in_flight() {
    replay_all(&entries(), 2_988, Turns::Two);
}

/// 2,192 interleavings, with a batch held in its one turn, which the prepare barrier orders
/// against the other rank's end of the batch before it.
#[test]
fn a_loaded_or_cloned_block_is_an_entry_only_once_its_copy_is_responded() {
    replay_all(&copies(), 2_192, Turns::One);
}

/// 4,004 interleavings, with each step in flight across two turns.
#[test]
fn a_loaded_or_cloned_block_is_an_entry_only_once_its_copy_is_responded_to_with_steps_in_flight() {
    replay_all(&copies(), 4_004, Turns::Two);
}

/// 2,464 interleavings, with a batch held in its one turn, which the prepare barrier orders
/// against the other rank's end of the batch before it.
#[test]
fn a_copy_given_up_before_a_batch_starts_it_never_runs() {
    replay_all(&give_up_store(), 2_464, Turns::One);
}

/// 3,528 interleavings, with each step in flight across two turns.
#[test]
fn a_copy_given_up_before_a_batch_starts_it_never_runs_with_steps_in_flight() {
    replay_all(&give_up_store(), 3_528, Turns::Two);
}

/// 2,240 interleavings, with a batch held in its one turn, which the prepare barrier orders
/// against the other rank's end of the batch before it.
#[test]
fn an_import_brings_writable_entries_and_a_lend_takes_its_owner_s() {
    replay_all(&handoff(), 2_240, Turns::One);
}

/// 3,360 interleavings, with each step in flight across two turns.
#[test]
fn an_import_brings_writable_entries_and_a_lend_takes_its_owner_s_with_steps_in_flight() {
    replay_all(&handoff(), 3_360, Turns::Two);
}
