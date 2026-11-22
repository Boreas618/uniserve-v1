//! The machines of the core as a defect meets them: one buffer pool with a session admitted the
//! way an engine admits it, driven only through its queue pair, and one context machine.

#![allow(dead_code, unreachable_pub)]

use evoserve_core::Machine;
use evoserve_core::buffer_pool::{BufferPool, Input, Output};
use evoserve_core::contexts::{
    ContextDecl, Contexts, Input as ContextInput, Kind, Output as ContextOutput,
};
use evoserve_core::key::Key;
use evoserve_core::machine::drain;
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
    step(machine, ContextInput::AddRequest { home: 0, prompt });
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
