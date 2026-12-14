//! The machines of the core as a defect meets them: one buffer pool with a session admitted the
//! way an engine admits it, driven only through its queue pair and its allocator's questions;
//! one context machine; and one serving machine, driven as the engine's scheduler drives it, only
//! through its effect tokens.

#![expect(
    dead_code,
    reason = "each integration test binary (`audit`, `kvguard`) exercises a subset of these shared helpers"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use hlse_core::Machine;
use hlse_core::buffer_pool::{BufferPool, Input, Output};
use hlse_core::contexts::{
    ContextDecl, Contexts, Input as ContextInput, Kind, NewRequest, Output as ContextOutput,
};
use hlse_core::fault::RequestId as ServingRequest;
use hlse_core::key::Key;
use hlse_core::machine::drain;
use hlse_core::requests::{Stop, Token};
use hlse_core::scheduler::Budget;
use hlse_core::serving::{
    Arrival, Input as ServingInput, Launch, Output as ServingOutput, RowOutcome, Serving,
    ServingConfig,
};
use hlse_core::storage::{
    BufferPoolListing, Class, Completion, Context, Group, GroupId, Medium, Open, OwnerId, Region,
    Request, RequestId, VERSIONS,
};

/// The session's one queue pair.
const QUEUE: (u32, u16) = (1, 0);
/// The KV class: a context appended to, one page of [`PAGE`] bytes every [`POSITIONS`]
/// positions, with host copies of one unit.
pub(crate) const KV: u8 = 0;
/// The device KV arena, as the pool numbers the session's regions: the KV arena, the slot rows,
/// the host pool.
const UNITS: u8 = 0;
/// The one worker group.
pub(crate) const GROUP: GroupId = GroupId(0);
/// The bytes of a KV page.
const PAGE: u64 = 64;
/// The positions of a KV block.
pub(crate) const POSITIONS: u32 = 64;
/// The pages the KV arena holds.
const PAGES: u64 = 4;

pub(crate) fn key(byte: u8) -> Key {
    Key([byte; 32])
}

/// A session of a KV arena of four pages, four slot rows and four host units: one worker group
/// on one device, copying to the host pool through one host part.
fn layout() -> Open {
    let region = |name: &str, tier, unit_bytes, reserved, units| Region {
        name: name.to_owned(),
        tier,
        space: name.to_owned(),
        unit_bytes,
        part_bytes: unit_bytes,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: String::new(),
    };
    Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("units", Medium::Device, PAGE, 0, PAGES as u32),
            region("rows", Medium::Device, 8, 1, 4),
            region("host", Medium::Host, 64, 0, 4),
        ],
        classes: vec![Class {
            units: 1,
            host: Some((2, 1)),
            tensors: [1; 32],
            encoding: [0; 32],
            context: Some(Context::Appended {
                positions: POSITIONS,
            }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: KV,
        groups: vec![Group {
            id: GROUP,
            memory: "gpu 0".to_owned(),
            slots: 1,
            regions: vec![vec![UNITS]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GROUP]],
    }
}

/// What [`Pool::observed`] sees.
pub(crate) type Observed = (BufferPoolListing, BTreeSet<u64>);

/// How the session's allocator answers `allocate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answering {
    /// Each page set at the lowest free pages, whole or not at all.
    Lowest,
    /// Each page at the offset of a page the arena already holds, as an allocator that maps one
    /// physical page twice answers.
    Alias,
}

/// A buffer pool with the session of [`layout`] admitted, the number of the last request its
/// queue pair carried, the group's last completed batch, and the session's allocator: how it
/// answers, the pages of the KV arena it was told are free, and the values the pool refused of
/// it.
pub(crate) struct Pool {
    pub(crate) pool: BufferPool,
    number: u64,
    completed: u64,
    free: BTreeSet<u64>,
    pub(crate) answering: Answering,
    pub(crate) refused: u64,
}

impl Pool {
    pub(crate) fn new() -> Self {
        let mut pool = BufferPool::new((1 << 30, 1 << 30));
        Machine::take(
            &mut pool,
            Input::Admit {
                client: QUEUE.0,
                open: layout(),
            },
        );
        let admitted = drain(&mut pool);
        assert!(
            matches!(admitted.as_slice(), [Output::Admitted(Ok(_))]),
            "the session was not admitted: {admitted:?}"
        );
        Self {
            pool,
            number: 0,
            completed: 0,
            free: (0..PAGES).map(|page| page * PAGE).collect(),
            answering: Answering::Lowest,
            refused: 0,
        }
    }

    /// Submits `request` on the session's queue pair and returns its number.
    pub(crate) fn submit(&mut self, request: Request) -> RequestId {
        self.number += 1;
        let id = RequestId(self.number);
        Machine::take(
            &mut self.pool,
            Input::Request {
                queue: QUEUE,
                id,
                request,
                budget: usize::MAX,
            },
        );
        id
    }

    /// Submits `request` and returns the completion the pool gave it, if any.
    pub(crate) fn ask(&mut self, request: Request) -> Option<Completion> {
        let id = self.submit(request);
        self.completion(id)
    }

    /// The completion of request `id` among those the pool queued, once the allocator answered
    /// every question the pool put to it; other outputs are carried out ([`Self::carry_out`]).
    pub(crate) fn completion(&mut self, id: RequestId) -> Option<Completion> {
        let mut found = None;
        loop {
            let outputs = drain(&mut self.pool);
            if outputs.is_empty() {
                return found;
            }
            for output in outputs {
                match output {
                    Output::Completion {
                        id: RequestId(0),
                        completion: Completion::Undone { pages },
                        ..
                    } => {
                        for page in pages {
                            assert!(self.free.insert(page.offset), "a page is freed once");
                        }
                    }
                    Output::Completion {
                        id: answered,
                        completion,
                        ..
                    } if answered == id => found = Some(completion),
                    output => self.carry_out(output),
                }
            }
        }
    }

    /// Carries out what the pool asks of the session's allocator: a question is answered as
    /// [`Self::answering`] says, with no move asked for; a move ends; freed pages return; refused
    /// values are counted.
    fn carry_out(&mut self, output: Output) {
        let input = match output {
            Output::Allocate(question) => {
                let offsets = self.offsets(question.demands().iter().map(|&(block, _)| block));
                question.answer(offsets)
            }
            Output::Migrate(question) => question.answer(Vec::new()),
            Output::Move(moved) => moved.finished(true, Vec::new()),
            Output::Freed { pages, .. } => {
                for page in pages {
                    assert!(self.free.insert(page.offset), "a page is freed once");
                }
                return;
            }
            Output::Refused { count, .. } => {
                self.refused += count;
                return;
            }
            _ => return,
        };
        Machine::take(&mut self.pool, input);
    }

    /// The allocator's offsets for demands of the page sets `blocks`, in order: the demands of a
    /// set are listed one after another.
    fn offsets(&mut self, blocks: impl Iterator<Item = usize>) -> Vec<Option<u64>> {
        let blocks: Vec<usize> = blocks.collect();
        let mut offsets = Vec::with_capacity(blocks.len());
        let mut d = 0;
        while d < blocks.len() {
            let size = blocks[d..]
                .iter()
                .take_while(|&&block| block == blocks[d])
                .count();
            let held = (0..PAGES)
                .map(|page| page * PAGE)
                .find(|offset| !self.free.contains(offset));
            match (self.answering, held) {
                (Answering::Alias, Some(held)) => {
                    offsets.extend(std::iter::repeat_n(Some(held), size));
                }
                _ => {
                    let taken: Vec<u64> = self.free.iter().copied().take(size).collect();
                    if taken.len() == size {
                        for offset in &taken {
                            self.free.remove(offset);
                        }
                        offsets.extend(taken.into_iter().map(Some));
                    } else {
                        offsets.extend(std::iter::repeat_n(None, size));
                    }
                }
            }
            d += size;
        }
        offsets
    }

    pub(crate) fn attach(&mut self, owner: u64) {
        let attached = self.ask(Request::Attach {
            owner: OwnerId(owner),
            group: GROUP,
        });
        assert!(
            matches!(attached, Some(Completion::Attached { .. })),
            "{attached:?}"
        );
    }

    /// The group's next batch grows `owner`'s KV through its first `blocks` blocks: the
    /// completion of the step's item, after which the batch completes.
    pub(crate) fn grow(&mut self, owner: u64, blocks: u32) -> Option<Completion> {
        let stamp = self.completed + 1;
        let grown = self.ask(Request::Grow {
            group: GROUP,
            stamp,
            items: vec![(OwnerId(owner), vec![(KV, blocks * POSITIONS)])],
        });
        self.advance(stamp);
        grown
    }

    /// The group's `completed` word reads `completed`: pages a release left with no batch
    /// reading them return to the allocator.
    fn advance(&mut self, completed: u64) {
        self.completed = completed;
        Machine::take(
            &mut self.pool,
            Input::Advance {
                client: QUEUE.0,
                group: GROUP,
                completed,
            },
        );
        let _ = self.completion(RequestId(0));
    }

    /// Places `owner`'s first `count` KV blocks.
    pub(crate) fn allocate(&mut self, owner: u64, count: u32) {
        let placed = self.grow(owner, count);
        assert!(
            matches!(placed, Some(Completion::Place { .. })),
            "{placed:?}"
        );
    }

    pub(crate) fn release(&mut self, owner: u64, at: u32, count: u32) -> Option<Completion> {
        let released = self.ask(Request::Release {
            owner: OwnerId(owner),
            class: KV,
            at,
            count,
            after: Vec::new(),
        });
        self.advance(self.completed);
        released
    }

    /// Commits `owner`'s block at `at` under `key(name)`: its content is shared from now on.
    pub(crate) fn commit(&mut self, owner: u64, at: u32, name: u8) -> Option<Completion> {
        self.ask(Request::Commit {
            owner: OwnerId(owner),
            class: KV,
            at,
            key: key(name),
            tokens: 64,
            after: Vec::new(),
        })
    }

    /// What an operator sees of the pool's blocks, copies and deferred work, with the pages of
    /// the KV arena its allocator was told are free: equal before and after a refused request
    /// when the refusal changed nothing. The groups' `completed` words are left out: the group
    /// runs batches meanwhile ([`Self::grow`]).
    pub(crate) fn observed(&self) -> Observed {
        let mut listing = self.pool.listing("deployment");
        for group in &mut listing.groups {
            group.completed = 0;
        }
        (listing, self.free.clone())
    }
}

/// A context machine of one appended context: blocks of two positions, sixteen positions a
/// request, steps of up to four positions, two steps in flight, one group.
pub(crate) fn contexts() -> Contexts {
    let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
    Contexts::new(2, 16, 4, 2, declarations, 1, Key([1; 32]))
}

/// Takes `input` and returns the outputs it gave.
pub(crate) fn step(machine: &mut Contexts, input: ContextInput) -> Vec<ContextOutput> {
    machine.take(input);
    drain(machine)
}

/// Runs request `request` of `prompt` through one landed step of the whole prompt: its blocks
/// are published under the machine's version.
pub(crate) fn landed(machine: &mut Contexts, prompt: Vec<u32>) -> usize {
    let request = machine.requests().len();
    let length = prompt.len();
    let input = ContextInput::AddRequest(NewRequest {
        home: 0,
        prompt,
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        chain: None,
    });
    step(machine, input);
    step(machine, ContextInput::Admit { request });
    let picked = step(
        machine,
        ContextInput::Pick {
            request,
            bound: length,
        },
    );
    let [ContextOutput::Picked { top, .. }] = picked.as_slice() else {
        panic!("{picked:?}");
    };
    step(
        machine,
        ContextInput::Placed {
            request,
            through: *top,
        },
    );
    step(
        machine,
        ContextInput::Forward {
            request,
            tokens: vec![9],
        },
    );
    let committed = step(
        machine,
        ContextInput::Commit {
            request,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        },
    );
    assert!(
        matches!(committed.as_slice(), [ContextOutput::Committed { .. }]),
        "{committed:?}"
    );
    request
}

/// Positions of a block in [`serving`]'s one appended context.
pub(crate) const BLOCK: usize = 4;

/// A serving machine as the engine's scheduler runs it: one group, one appended context in
/// blocks of [`BLOCK`] positions, requests of up to 64 positions, two steps of a request in
/// flight.
pub(crate) fn serving() -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
    match Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall: 1000,
        block_size: BLOCK,
        max_len: 64,
        max_bound: 16,
        decls: declarations,
        snapshots: Vec::new(),
        computation: Key([1; 32]),
    }) {
        Some(machine) => machine,
        None => panic!("the serving machine's dimensions are valid"),
    }
}

/// The outputs of the serving machine's last input, once its machines' invariants and the
/// agreements between them were checked.
pub(crate) fn settled(machine: &mut Serving) -> Vec<ServingOutput> {
    if let Err(disagreement) = machine.check() {
        panic!("the serving machine's records disagree: {disagreement}");
    }
    drain(machine)
}

/// Request `request` of `prompt` arrives on group 0, generating up to 8 tokens.
pub(crate) fn arrive(
    machine: &mut Serving,
    request: ServingRequest,
    prompt: &[Token],
) -> Vec<ServingOutput> {
    machine.take(ServingInput::Arrived(Arrival {
        request,
        context: NewRequest {
            home: 0,
            prompt: prompt.to_vec(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
        seed: 0,
        stop: Stop {
            max_tokens: 8,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: true,
        },
        import: None,
        // A fresh arrival: it continues no request another engine generated for.
        continues: false,
    }));
    settled(machine)
}

/// Answers every question to the model among `outputs` with `positions` positions of function
/// 0, and returns the other outputs with the ones the answers gave.
pub(crate) fn answer_next(
    machine: &mut Serving,
    outputs: Vec<ServingOutput>,
    positions: u32,
) -> Vec<ServingOutput> {
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            ServingOutput::Next(next) => {
                machine.take(next.answer(Some((0, positions))));
                rest.extend(settled(machine));
            }
            other => rest.push(other),
        }
    }
    rest
}

/// Lends the step's decision to a schedule that computes `work`'s tokens of each lent request
/// it names, on the first lent group.
pub(crate) fn decide(machine: &mut Serving, work: &[(ServingRequest, u32)]) -> Vec<ServingOutput> {
    let tokens: BTreeMap<ServingRequest, u32> = work.iter().copied().collect();
    machine.dispatch(|requests, groups| {
        let Some((group, _)) = groups.split().into_iter().next() else {
            return Vec::new();
        };
        let mut answer = Vec::new();
        for (pick, request) in requests.split() {
            if let Some(count) = tokens.get(&request).copied().and_then(NonZeroU32::new) {
                answer.push((pick, count));
            }
        }
        vec![(group, answer)]
    });
    settled(machine)
}

/// The pool places every reservation among `outputs`; returns the other outputs with the ones
/// the placements gave.
pub(crate) fn place(machine: &mut Serving, outputs: Vec<ServingOutput>) -> Vec<ServingOutput> {
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            ServingOutput::Grow(grow) => {
                machine.take(grow.placed());
                rest.extend(settled(machine));
            }
            other => rest.push(other),
        }
    }
    rest
}

/// Takes the launches out of `outputs`, in order.
pub(crate) fn launches(outputs: &mut Vec<ServingOutput>) -> Vec<Launch> {
    let mut found = Vec::new();
    let mut rest = Vec::new();
    for output in outputs.drain(..) {
        match output {
            ServingOutput::Launch(launch) => found.push(launch),
            other => rest.push(other),
        }
    }
    *outputs = rest;
    found
}

/// Every rank of the group ended `launch`, each row having computed and sampled `token`.
pub(crate) fn finish(machine: &mut Serving, launch: Launch, token: Token) -> Vec<ServingOutput> {
    let outcomes = launch
        .rows()
        .iter()
        .map(|_| RowOutcome::Done {
            tokens: vec![token],
            named: BTreeMap::new(),
        })
        .collect();
    machine.take(launch.finished(outcomes));
    settled(machine)
}

/// The pool publishes every block among `outputs` under identities from `first` on; returns
/// the other outputs with the ones the publications gave.
pub(crate) fn publish(
    machine: &mut Serving,
    outputs: Vec<ServingOutput>,
    first: usize,
) -> Vec<ServingOutput> {
    let mut rest = Vec::new();
    let mut next = first;
    for output in outputs {
        match output {
            ServingOutput::Publish(publish) => {
                let ids: Vec<usize> = (next..next + publish.blocks().len()).collect();
                next += ids.len();
                machine.take(publish.learned(ids));
                rest.extend(settled(machine));
            }
            other => rest.push(other),
        }
    }
    rest
}

/// The prefix the admission of `request` among `outputs` mapped.
pub(crate) fn mapped_prefix(outputs: &[ServingOutput], request: ServingRequest) -> Option<usize> {
    outputs.iter().find_map(|output| match output {
        ServingOutput::Map(map) if map.request() == request => Some(map.prefix()),
        _ => None,
    })
}

/// Observable snapshot of a context machine's state for refusal-preservation assertions.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ContextState {
    computation: Key,
    publishing: bool,
    requests: Vec<(usize, usize, usize, usize)>,
}

/// What a caller sees of a context machine: equal before and after a refused input when the
/// refusal changed nothing.
pub(crate) fn context_state(machine: &Contexts) -> ContextState {
    if let Err(inconsistency) = machine.check() {
        panic!("{inconsistency}");
    }
    let mut requests = vec![(machine.requests().len(), 0, 0, 0)];
    for request in 0..machine.requests().len() {
        requests.push((
            request,
            machine.upper(request),
            machine.dev_n(request),
            machine.in_flight(request),
        ));
    }
    ContextState {
        computation: machine.computation(),
        publishing: machine.publishing(),
        requests,
    }
}
