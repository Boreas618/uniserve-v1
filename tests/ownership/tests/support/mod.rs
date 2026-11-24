//! The machines of the core as a defect meets them: one buffer pool with a session admitted the
//! way an engine admits it, driven only through its queue pair; one context machine; and one
//! serving machine, driven as the engine's scheduler drives it, only through its effect tokens.

#![allow(dead_code, unreachable_pub)]

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use evoserve_core::Machine;
use evoserve_core::buffer_pool::{BufferPool, Input, Output};
use evoserve_core::contexts::{
    ContextDecl, Contexts, Input as ContextInput, Kind, Output as ContextOutput,
};
use evoserve_core::fault::RequestId as ServingRequest;
use evoserve_core::key::Key;
use evoserve_core::machine::drain;
use evoserve_core::requests::{Stop, Token};
use evoserve_core::scheduler::Budget;
use evoserve_core::serving::{
    Arrival, Input as ServingInput, Launch, Output as ServingOutput, RowOutcome, Serving,
};
use evoserve_core::storage::{
    BufferPoolListing, Class, Completion, Group, GroupId, Medium, Open, OwnerId, Region, Request,
    RequestId, VERSIONS,
};

/// The session's one queue pair.
pub const QUEUE: (u32, u16) = (1, 0);
/// The KV class: one unit a block, with host copies of one unit.
pub const KV: u8 = 0;
/// The device KV region, as the pool numbers the session's regions: the KV units, the slot rows,
/// the host pool.
pub const UNITS: u8 = 0;
/// The one worker group.
pub const GROUP: GroupId = GroupId(0);

pub fn key(byte: u8) -> Key {
    Key([byte; 32])
}

/// A session of four KV units, four slot rows and four host units: one worker group on one
/// device, copying to the host pool through one host part.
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
            region("units", Medium::Device, 64, 1, 4),
            region("rows", Medium::Device, 8, 1, 4),
            region("host", Medium::Host, 64, 0, 4),
        ],
        classes: vec![Class {
            units: 1,
            host: Some((2, 1)),
            tensors: [1; 32],
            encoding: [0; 32],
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

/// A buffer pool with the session of [`layout`] admitted, and the number of the last request
/// its queue pair carried.
pub struct Pool {
    pub pool: BufferPool,
    number: u64,
}

impl Pool {
    pub fn new() -> Self {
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
        Self { pool, number: 0 }
    }

    /// Submits `request` on the session's queue pair and returns its number.
    pub fn submit(&mut self, request: Request) -> RequestId {
        self.number += 1;
        let id = RequestId(self.number);
        Machine::take(
            &mut self.pool,
            Input::Request {
                queue: QUEUE,
                id,
                request,
            },
        );
        id
    }

    /// Submits `request` and returns the completion the pool gave it, if any.
    pub fn ask(&mut self, request: Request) -> Option<Completion> {
        let id = self.submit(request);
        self.completion(id)
    }

    /// The completion of request `id` among those the pool queued.
    pub fn completion(&mut self, id: RequestId) -> Option<Completion> {
        drain(&mut self.pool)
            .into_iter()
            .find_map(|output| match output {
                Output::Completion {
                    id: answered,
                    completion,
                    ..
                } if answered == id => Some(completion),
                _ => None,
            })
    }

    pub fn attach(&mut self, owner: u64) {
        let attached = self.ask(Request::Attach {
            owner: OwnerId(owner),
            group: GROUP,
        });
        assert!(
            matches!(attached, Some(Completion::Attached { .. })),
            "{attached:?}"
        );
    }

    /// Allocates `count` KV blocks of `owner` at position `at`.
    pub fn allocate(&mut self, owner: u64, at: u32, count: u32) {
        let allocated = self.ask(Request::Allocate {
            owner: OwnerId(owner),
            class: KV,
            at,
            count,
            units: 0,
        });
        assert!(
            matches!(allocated, Some(Completion::Allocated { .. })),
            "{allocated:?}"
        );
    }

    pub fn release(&mut self, owner: u64, at: u32, count: u32) -> Option<Completion> {
        self.ask(Request::Release {
            owner: OwnerId(owner),
            class: KV,
            at,
            count,
            after: Vec::new(),
        })
    }

    /// Commits `owner`'s block at `at` under `key(name)`: its content is shared from now on.
    pub fn commit(&mut self, owner: u64, at: u32, name: u8) -> Option<Completion> {
        self.ask(Request::Commit {
            owner: OwnerId(owner),
            class: KV,
            at,
            key: key(name),
            tokens: 64,
            after: Vec::new(),
        })
    }

    /// What an operator sees of the pool, with the device region's capacity words: equal before
    /// and after a refused request when the refusal changed nothing.
    pub fn observed(&self) -> (BufferPoolListing, (u32, u32, u32)) {
        if let Err(inconsistency) = self.pool.check() {
            panic!("{inconsistency}");
        }
        (
            self.pool.listing("deployment"),
            self.pool.capacity(QUEUE, UNITS),
        )
    }
}

/// A context machine of one appended context: blocks of two positions, sixteen positions a
/// request, steps of up to four positions, two steps in flight, one group.
pub fn contexts() -> Contexts {
    let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
    Contexts::new(2, 16, 4, 2, declarations, 1)
}

/// Takes `input` and returns the outputs it gave.
pub fn step(machine: &mut Contexts, input: ContextInput) -> Vec<ContextOutput> {
    machine.take(input);
    drain(machine)
}

/// Runs request `request` of `prompt` through one landed step of the whole prompt: its blocks
/// are published under the machine's version.
pub fn landed(machine: &mut Contexts, prompt: Vec<u32>) -> usize {
    let request = machine.requests().len();
    let length = prompt.len();
    let input = ContextInput::AddRequest {
        home: 0,
        prompt,
        inputs: Vec::new(),
        salt: Vec::new(),
    };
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
        },
    );
    assert!(
        matches!(committed.as_slice(), [ContextOutput::Committed { .. }]),
        "{committed:?}"
    );
    request
}

/// Positions of a block in [`serving`]'s one appended context.
pub const BLOCK: usize = 4;

/// A serving machine as the engine's scheduler runs it: one group, one appended context in
/// blocks of [`BLOCK`] positions, requests of up to 64 positions, two steps of a request in
/// flight.
pub fn serving() -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
    match Serving::try_new(1, budget, 1000, BLOCK, 64, 16, declarations, Vec::new()) {
        Some(machine) => machine,
        None => panic!("the serving machine's dimensions are valid"),
    }
}

/// The outputs of the serving machine's last input, once its machines' invariants and the
/// agreements between them were checked.
pub fn settled(machine: &mut Serving) -> Vec<ServingOutput> {
    if let Err(disagreement) = machine.check() {
        panic!("the serving machine's records disagree: {disagreement}");
    }
    drain(machine)
}

/// Request `request` of `prompt` arrives on group 0, generating up to 8 tokens.
pub fn arrive(
    machine: &mut Serving,
    request: ServingRequest,
    prompt: &[Token],
) -> Vec<ServingOutput> {
    machine.take(ServingInput::Arrived(Arrival {
        request,
        prompt: prompt.to_vec(),
        seed: 0,
        stop: Stop {
            max_tokens: 8,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: true,
        },
        home: 0,
        params: Vec::new(),
        inputs: Vec::new(),
        salt: Vec::new(),
        import: None,
    }));
    settled(machine)
}

/// Answers every question to the model among `outputs` with `positions` positions of function
/// 0, and returns the other outputs with the ones the answers gave.
pub fn answer_next(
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
pub fn decide(machine: &mut Serving, work: &[(ServingRequest, u32)]) -> Vec<ServingOutput> {
    let tokens: BTreeMap<ServingRequest, u32> = work.iter().copied().collect();
    machine.decide(|requests, groups| {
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
pub fn place(machine: &mut Serving, outputs: Vec<ServingOutput>) -> Vec<ServingOutput> {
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
pub fn launches(outputs: &mut Vec<ServingOutput>) -> Vec<Launch> {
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
pub fn finish(machine: &mut Serving, launch: Launch, token: Token) -> Vec<ServingOutput> {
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
pub fn publish(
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
pub fn mapped_prefix(outputs: &[ServingOutput], request: ServingRequest) -> Option<usize> {
    outputs.iter().find_map(|output| match output {
        ServingOutput::Map(map) if map.request() == request => Some(map.prefix()),
        _ => None,
    })
}

/// What a caller sees of a context machine: equal before and after a refused input when the
/// refusal changed nothing.
pub fn context_state(machine: &Contexts) -> Vec<(usize, usize, usize, usize)> {
    if let Err(inconsistency) = machine.check() {
        panic!("{inconsistency}");
    }
    let mut seen = vec![(machine.requests().len(), machine.version(), 0, 0)];
    for request in 0..machine.requests().len() {
        seen.push((
            request,
            machine.upper(request),
            machine.dev_n(request),
            machine.in_flight(request),
        ));
    }
    seen
}
