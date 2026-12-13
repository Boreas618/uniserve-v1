//! Every request sequence of small configurations, enumerated: no sequence
//! breaks an invariant, and every state reached is written in the terms of
//! the design model so that it can be compared with the states of the
//! model's buffer pool (`tools/verification/buffer-pool/scripts/agreement.sh`), and every
//! transition with the input that made it, so that it can be compared with
//! the model's steps (`agreement_steps.sh`), both through
//! `buffer-pool-verify enumerate`. The pool is driven by the inputs the
//! buffer pool's thread records ([`super::trace`]).
//!
//! The configurations are those of `MC_Pool` there, one per [`Shape`], and one for each
//! configuration of the design model's suite (`suite.sh`): one key and one position, one or two
//! owners, a prefill group and for handoffs, crossings and host parts a decode group, with a
//! memory each and the host parts the shape states; two sessions of one layout over one memory,
//! either of which may end; or, for an update, two sessions of two layouts, the second on trial
//! or not, each with a group and a region of its own over one device memory. The bounds are the
//! model's: `completed` goes up to 1, a sequence makes as many copies as the shape states, and
//! one prefetch or put is in flight at a time.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use storage::protocol::Key;
use storage::runtime::{
    Completion, Context, GroupId, Lender, Medium, Open, OwnerId, Region, Request, RequestId,
    Stamps, VERSIONS,
};

use super::log::{Held, apply};
use super::replay::{SessionNames, copies_asked, stated_input};
use super::trace::Input;
use super::{BufferPool, Class, Memories};
use hlse_core::{Machine, harness};

const KV: u8 = 0;
/// The bytes of a KV unit: a page of the KV arena.
const KV_BYTES: u64 = 64;
const TRAJECTORY: u8 = 1;
const UNITS: u8 = 0;
const SESSION: u32 = 1;
const QUEUE: (u32, u16) = (SESSION, 0);
/// The second session of the shape `trial`: the target of an update, of
/// another layout, on trial, with its region over the first's memory.
const TARGET: u32 = 2;
const TARGET_QUEUE: (u32, u16) = (TARGET, 0);
/// The regions of the shape `trial`: the serving session's KV units and
/// slot rows, the target's KV units over the same memory space and with
/// units of the same size (unit `i` of either occupies the same bytes) and
/// its slot rows, and the host units.
const TARGET_UNITS: u8 = 2;
/// The target's slot rows in the shapes of an update.
const TARGET_ROWS: u8 = 3;

/// The model's bound `MaxBatch`.
const MAX_COMPLETED: u64 = 1;
/// The connection of another host's Storage Server that borrows the lends of the shape
/// `handoff`.
const PEER: u64 = 7;

/// A configuration of `MC_Pool`: what exists, and which requests arrive.
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    owners: u64,
    groups: u8,
    /// The slot rows of each group.
    rows: u32,
    units: u32,
    host_units: u32,
    /// The model's bound `MaxCopies`: the copies a sequence makes.
    copies: u32,
    /// Whether prefetches and puts to the remote store arrive.
    tiers: bool,
    /// Whether owners are lent and import from lends, of this pool or of another host's, and
    /// another host's server borrows the lends: the model's `Handoffs`.
    handoffs: bool,
    /// Whether the decode group reads, in its own memory, the class an
    /// owner of the prefill group holds: crossings into it arrive (the
    /// model's `Readers`).
    crossings: bool,
    /// The host parts each group copies with, as bits of a block's validity
    /// after the groups' memories (the model's `GroupParts`).
    parts: [&'static [u8]; 2],
    /// Whether the shape is an update's: owner 1 of the serving session's
    /// group and owner 1 of a target session of another layout, and memory
    /// that moves between the two layouts' regions by `Resize` (the model's
    /// `MC_PoolTrial` and `MC_PoolResize`).
    update: bool,
    /// Whether the target of an update is on trial: its update is committed,
    /// or its engine is lost and its update rolled back (`MC_PoolTrial`).
    trial: bool,
    /// Whether the target of an update starts with no slot row, and its slot
    /// region is resized as its KV region is (`MC_PoolResize`).
    resize_rows: bool,
    /// Whether a second session of the serving session's layout, of another
    /// epoch, is open beside it over the same regions' memory, with a slot
    /// region of its own: owner 2 is its owner 1 (`MC_PoolLoss`).
    beside: bool,
    /// Whether a session may end, its engine lost (the model's `Losable`).
    loss: bool,
}

const SHAPES: [Shape; 13] = [
    Shape {
        name: "core",
        owners: 2,
        groups: 1,
        rows: 2,
        units: 2,
        host_units: 0,
        copies: 0,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[1], &[]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    Shape {
        name: "copies",
        owners: 2,
        groups: 1,
        rows: 2,
        units: 2,
        host_units: 1,
        copies: 2,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[1], &[]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    // A prefill group and a decode group of one session, each with a memory of its own and a
    // slot row: an owner is lent, and an owner imports the lent blocks or those of a lend of
    // another host's pool, which this pool's lends another host's server borrows.
    Shape {
        name: "handoff",
        owners: 2,
        groups: 2,
        rows: 1,
        units: 2,
        host_units: 0,
        copies: 0,
        tiers: false,
        handoffs: true,
        crossings: false,
        parts: [&[2], &[2]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    Shape {
        name: "tiers",
        owners: 1,
        groups: 1,
        rows: 1,
        units: 1,
        host_units: 1,
        copies: 2,
        tiers: true,
        handoffs: false,
        crossings: false,
        parts: [&[1], &[]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    // Two memories, the decode group's reading what owners of the prefill
    // group hold: crossings, with the commits and detaches they
    // must agree with. One owner and one unit, so that every step is
    // checked too.
    Shape {
        name: "cross",
        owners: 1,
        groups: 2,
        rows: 1,
        units: 1,
        host_units: 0,
        copies: 0,
        tiers: false,
        handoffs: false,
        crossings: true,
        parts: [&[2], &[2]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    // Two host parts: the prefill group's ranks on one host, the decode
    // group's on that host and another. One owner and one unit, so that
    // every step is checked too.
    Shape {
        name: "parts",
        owners: 1,
        groups: 2,
        rows: 1,
        units: 1,
        host_units: 1,
        copies: 2,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[2], &[2, 3]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    // An update: the serving session's group and a target session's, of
    // another layout and on trial, each with an owner and a region of its
    // own over one device memory: one unit of memory, in the serving
    // session's region at first, that either region can hold. The target's
    // update is committed, or its engine is lost and its update rolled back;
    // the memory moves between the regions by `Resize`.
    Shape {
        name: "trial",
        owners: 2,
        groups: 1,
        rows: 1,
        units: 1,
        host_units: 0,
        copies: 0,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[2], &[2]],
        update: true,
        trial: true,
        resize_rows: false,
        beside: false,
        loss: true,
    },
    // `MC_TrialTiers`: the update's shape with a host unit and a copy, so
    // that what the target on trial stores, saves or restores is visible to
    // it alone until its update is committed (R8).
    Shape {
        name: "trialtiers",
        owners: 2,
        groups: 1,
        rows: 1,
        units: 1,
        host_units: 1,
        copies: 1,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[2], &[2]],
        update: true,
        trial: true,
        resize_rows: false,
        beside: false,
        loss: true,
    },
    // `MC_Resize`: a target of another layout not on trial, both regions of
    // two units over the same two chunks of device memory, the target's
    // slot region empty at first: KV units and slot rows move between the
    // layouts by `Resize` (R10).
    Shape {
        name: "resize",
        owners: 2,
        groups: 1,
        rows: 1,
        units: 2,
        host_units: 0,
        copies: 0,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[2], &[2]],
        update: true,
        trial: false,
        resize_rows: true,
        beside: false,
        loss: false,
    },
    // `MC_Loss`: two sessions of one layout over one memory, each with an
    // owner and a slot row, transferring between them, either of whose
    // engines may be lost.
    Shape {
        name: "loss",
        owners: 2,
        groups: 1,
        rows: 1,
        units: 2,
        host_units: 0,
        copies: 0,
        tiers: false,
        handoffs: true,
        crossings: false,
        parts: [&[1], &[]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: true,
        loss: true,
    },
    // `MC_LossCopies`: `copies`, whose session's engine may be lost while
    // its copies are in flight.
    Shape {
        name: "losscopies",
        owners: 2,
        groups: 1,
        rows: 1,
        units: 2,
        host_units: 1,
        copies: 2,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[1], &[]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: true,
    },
    // `MC_Finality`: one owner, one unit, a host unit, a copy and a task of
    // the tiers.
    Shape {
        name: "finality",
        owners: 1,
        groups: 1,
        rows: 1,
        units: 1,
        host_units: 1,
        copies: 1,
        tiers: true,
        handoffs: false,
        crossings: false,
        parts: [&[1], &[]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
    // `MC_HostParts`: two groups whose ranks copy with host parts of two
    // hosts, one each, an owner in either.
    Shape {
        name: "hostparts",
        owners: 2,
        groups: 2,
        rows: 1,
        units: 2,
        host_units: 1,
        copies: 2,
        tiers: false,
        handoffs: false,
        crossings: false,
        parts: [&[2], &[3]],
        update: false,
        trial: false,
        resize_rows: false,
        beside: false,
        loss: false,
    },
];

/// One thing that happens to the buffer pool. A stamped request carries its
/// stamps as a mask: bit `g` set is the stamp 1 of group `g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Attach(u64, u8),
    /// The owner's KV context grown through its position on the group's next batch: one block,
    /// which the queue pair's allocator places at once.
    Allocate(u64, u8),
    Pin(u64),
    Clone(u64),
    Load(u64),
    Save(u64),
    Restore(u64),
    Store(u8),
    Evict,
    Release(u64, u8),
    Detach(u64, u8),
    Commit(u64, u8),
    /// A crossing of the owner's block into the decode group's memory.
    Replicate(u64, u8),
    /// A lend of the owner.
    Lend(u64, u8),
    /// An import into the owner's position, or of no position (`false`), from the lend of an
    /// owner of this pool or of another host's pool (`None`).
    Import(u64, Option<u64>, bool),
    /// The owner's lend ends; another host's server borrows it.
    GiveBack(u64),
    Borrow(u64),
    /// The peer's borrows end: of the owner's lend, or every one.
    ReleaseBorrows(Option<u64>),
    /// The `Finish` of the n-th copy a worker runs, with its result.
    Finish(usize, bool, u8),
    /// The `completed` word of a session's group.
    Advance(u32, u8),
    /// A region resized to so many units.
    Resize(u8, u32),
    /// The target's update committed; its session ended (its engine lost);
    /// its update rolled back.
    Publish,
    Close(u32),
    RollBack,
    Prefetch,
    Put,
    Deadline,
    /// The n-th task's next key is done, or the task has ended with a result.
    Done(usize),
    Ended(usize, bool),
    /// The n-th task's executor is lost before it reports the task's end.
    Lost(usize),
}

/// Numbers the memories of a shape as admission numbers a layout's: the device memories of its
/// `memories` groups first, then its host parts, so that each is the number the shape states.
fn name_memories(pool: &mut BufferPool, shape: &Shape, memories: u8) {
    let mut reserved = Memories::none();
    for memory in 0..memories {
        assert_eq!(
            pool.number_memory_for_verification((format!("g{memory}"), None), &mut reserved),
            memory
        );
    }
    let parts: BTreeSet<u8> = shape.parts.iter().copied().flatten().copied().collect();
    for part in parts {
        assert_eq!(
            pool.number_memory_for_verification(
                ("host".to_owned(), Some(u32::from(part))),
                &mut reserved
            ),
            part
        );
    }
}

fn key() -> Key {
    Key([1; 32])
}

fn stamps(mask: u8) -> Stamps {
    (0..2)
        .filter(|group| mask & (1 << group) != 0)
        .map(|group| (GroupId(group), 1))
        .collect()
}

struct Driver {
    shape: Shape,
    pool: BufferPool,
    /// The sessions' names: a closed session's stays with what outlives it.
    names: SessionNames,
    number: u64,
    /// The copies made so far, as the model counts them.
    copies: u32,
}

/// A region of a shape's layouts: its name, tier and space (by number), units of `bytes`, the
/// first `reserved` units of its space kept out, `units` held at the start of the `limit` it may
/// hold.
fn region(name: &str, tier: Medium, space: u8, bytes: u64, extent: (u32, u32, u32)) -> Region {
    let (reserved, units, limit) = extent;
    Region {
        name: name.to_owned(),
        tier,
        space: format!("space {space}"),
        unit_bytes: bytes,
        part_bytes: bytes,
        reserved,
        units,
        limit,
        segments: Vec::new(),
        memory: String::new(),
    }
}

/// The classes of a shape's layouts: KV blocks, an appended context of one page a block in its
/// group's KV region (an arena whose ledger admission gives the session's scheduler), with host
/// copies in region `host` of the layout; and trajectories, held in the host units alone.
fn classes(host: u8) -> Vec<Class> {
    vec![
        Class {
            units: 1,
            host: Some((host, 1)),
            tensors: [0; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(KV_BYTES, KV_BYTES)],
        },
        Class {
            units: 0,
            host: Some((host, 0)),
            tensors: [1; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        },
    ]
}

/// A group of a shape's layouts: the memory `g<memory>`, its slot rows and KV region by their
/// index in the layout's regions, copying both classes with the host parts the shape states for
/// that memory.
fn group(shape: &Shape, id: u8, memory: u8, rows: u8, units: u8) -> storage::runtime::Group {
    let parts: Vec<(String, u32)> = shape.parts[usize::from(memory)]
        .iter()
        .map(|part| ("host".to_owned(), u32::from(*part)))
        .collect();
    storage::runtime::Group {
        id: GroupId(id),
        memory: format!("g{memory}"),
        slots: rows,
        regions: vec![vec![units], Vec::new()],
        receives: Vec::new(),
        parts: vec![parts.clone(), parts],
    }
}

/// Admits session `client` of epoch `epoch` with the layout of `regions`, `groups` (one
/// scheduler over them) and the shape's classes, the host copies in the layout's region `host`.
fn admit(
    pool: &mut BufferPool,
    (client, epoch, trial): (u32, u64, bool),
    regions: &[Region],
    host: u8,
    groups: Vec<storage::runtime::Group>,
) -> Result<(), String> {
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial,
        regions: regions.to_vec(),
        classes: classes(host),
        trajectory: TRAJECTORY,
        schedulers: vec![groups.iter().map(|group| group.id).collect()],
        groups,
    };
    Machine::take(pool, super::Input::Admit { client, open });
    match pool.next_response() {
        Some(super::Output::Admitted(result)) => result.map(|_| ()),
        other => unreachable!("Admit always responds with Admitted, got {other:?}"),
    }
}

impl Driver {
    /// The regions are the KV units, then each group's slot rows, then the
    /// host units; rows are numbered from 1, KV units (an arena's places) and host units from
    /// 0. Each session is
    /// admitted with a layout that states them all, in that order, so that admission numbers
    /// the regions so: its own groups name the KV units, their slot rows and the host units.
    fn new(shape: Shape) -> Result<Self, String> {
        if shape.update {
            return Self::update(shape);
        }
        // A session beside the serving one has a slot region of its own,
        // after the groups'.
        let host = shape.groups + 1 + u8::from(shape.beside);
        let mut regions = vec![region(
            "units",
            Medium::Device,
            0,
            KV_BYTES,
            (0, shape.units, shape.units),
        )];
        for group in 0..shape.groups {
            regions.push(region(
                &format!("rows {group}"),
                Medium::Device,
                group + 1,
                8,
                (1, shape.rows, shape.rows + 1),
            ));
        }
        if shape.beside {
            regions.push(region(
                "rows beside",
                Medium::Device,
                shape.groups + 1,
                8,
                (1, shape.rows, shape.rows + 1),
            ));
        }
        regions.push(region(
            "host",
            Medium::Host,
            host,
            64,
            (0, shape.host_units, shape.host_units),
        ));
        let mut pool = BufferPool::new((1_000, 1_000));
        name_memories(&mut pool, &shape, shape.groups);
        // Each group copies both classes with the host parts the shape states.
        let groups = (0..shape.groups)
            .map(|id| group(&shape, id, id, id + 1, UNITS))
            .collect();
        admit(&mut pool, (SESSION, 1, false), &regions, host, groups)?;
        if shape.beside {
            // The second session's group addresses the serving group's memory and KV units,
            // with its own slot rows: it maps the serving session's arena.
            let beside = group(&shape, 0, 0, shape.groups + 1, UNITS);
            admit(&mut pool, (TARGET, 2, false), &regions, host, vec![beside])?;
        }

        let mut names = SessionNames::default();
        names.update(&pool.open_sessions());
        let driver = Self {
            shape,
            pool,
            names,
            number: 0,
            copies: 0,
        };
        Ok(driver)
    }

    /// The shapes of an update: the serving session (epoch 1) with its group
    /// in region 0 of the shape's units and slot rows in region 1, and the
    /// target (epoch 2, on trial in `trial` and `trialtiers`) of another
    /// layout, its group addressing memory of its own, with region 2 over
    /// region 0's memory space and units of the same size, unit `i` over
    /// region 0's unit `i` and empty at first, and slot rows in region 3
    /// (none at first in `resize`); host region 4.
    fn update(shape: Shape) -> Result<Self, String> {
        let host = 4;
        let target_rows = if shape.resize_rows { 0 } else { shape.rows };
        let regions = [
            region(
                "units a",
                Medium::Device,
                0,
                KV_BYTES,
                (0, shape.units, shape.units),
            ),
            region(
                "rows a",
                Medium::Device,
                1,
                8,
                (1, shape.rows, shape.rows + 1),
            ),
            // The target's units, numbered as the serving region's and each over the bytes of
            // the serving unit of its number.
            region("units b", Medium::Device, 0, KV_BYTES, (0, 0, shape.units)),
            region(
                "rows b",
                Medium::Device,
                2,
                8,
                (1, target_rows, shape.rows + 1),
            ),
            region(
                "host",
                Medium::Host,
                3,
                64,
                (0, shape.host_units, shape.host_units),
            ),
        ];
        let mut pool = BufferPool::new((1_000, 1_000));
        name_memories(&mut pool, &shape, 2);
        admit(
            &mut pool,
            (SESSION, 1, false),
            &regions,
            host,
            vec![group(&shape, 0, 0, 1, UNITS)],
        )?;
        admit(
            &mut pool,
            (TARGET, 2, shape.trial),
            &regions,
            host,
            vec![group(&shape, 0, 1, 3, TARGET_UNITS)],
        )?;
        // The target's slot rows grow from the rest of their space.
        if target_rows < shape.rows {
            Machine::take(
                &mut pool,
                super::Input::Grant {
                    space: 2,
                    offset: u64::from(1 + target_rows) * 8,
                    bytes: u64::from(shape.rows - target_rows) * 8,
                },
            );
        }

        let mut names = SessionNames::default();
        names.update(&pool.open_sessions());
        let driver = Self {
            shape,
            pool,
            names,
            number: 0,
            copies: 0,
        };
        Ok(driver)
    }
}

impl Driver {
    /// Whether the shape has a second session: an update's target, or a
    /// session beside the serving one.
    fn two_sessions(&self) -> bool {
        self.shape.update || self.shape.beside
    }

    /// Whether the target's session, or the session beside, is open.
    fn target_open(&self) -> bool {
        self.two_sessions() && self.pool.has_session(TARGET)
    }

    /// The queue pair an owner of the shape's numbering takes requests on,
    /// and its number there: the second session's owner is its owner 1.
    fn queue_of(&self, owner: u64) -> ((u32, u16), OwnerId) {
        if self.two_sessions() && owner == 2 {
            (TARGET_QUEUE, OwnerId(1))
        } else {
            (QUEUE, OwnerId(owner))
        }
    }

    /// A request on `queue`, under the next number, as the buffer pool's
    /// thread takes it.
    fn request_on(&mut self, queue: (u32, u16), request: Request) -> Input {
        self.number += 1;
        let mut record = Vec::new();
        request.encode(RequestId(self.number), &mut record);
        Input::Request(queue, usize::MAX, record)
    }

    /// Acts on an input as the buffer pool's thread does, and counts the
    /// copies its completions ask for.
    fn act(&mut self, input: &Input) -> Result<(), String> {
        self.act_with(&mut Held::default(), input)
    }

    /// [`Self::act`], with the revocations the pool asked and no input answered yet in `held`.
    fn act_with(&mut self, held: &mut Held, input: &Input) -> Result<(), String> {
        // The buffer pool's thread gives a `completed` word only when it moves; the bytes an
        // input gave up with no batch reading them return with that input
        // (`BufferPool::return_due`).
        apply(&mut self.pool, held, input)?;
        self.answer(held)?;
        self.names.update(&self.pool.open_sessions());
        while let Some((_, _, completion)) = self.pool.next_completion() {
            self.copies += copies_asked(&completion);
        }
        while self.pool.next_started().is_some() {}
        while self.pool.next_stopped().is_some() {}
        Ok(())
    }

    /// Answers, at once and in the same step, what the pool asked its queue pairs' allocators:
    /// each page an `allocate` demands at the lowest free place of its arena that the answer
    /// gives no other page, none where the arena has no free place left (the page set is then
    /// short); a `migrate` with no move. The model's allocation takes a free unit in one step.
    fn answer(&mut self, held: &mut Held) -> Result<(), String> {
        while let Some((queue, completion)) = held.asked.pop_front() {
            let Completion::Upcall {
                question,
                migrate,
                demands,
                ..
            } = completion
            else {
                continue;
            };
            let offsets = if migrate {
                Vec::new()
            } else {
                let mut free = self.free_places();
                demands
                    .iter()
                    .map(|demand| {
                        let places = free.entry(demand.arena).or_default();
                        (!places.is_empty()).then(|| places.remove(0))
                    })
                    .collect()
            };
            let answer = self.request_on(
                queue,
                Request::Reply {
                    question,
                    offsets,
                    moves: Vec::new(),
                },
            );
            apply(&mut self.pool, held, &answer)?;
        }
        Ok(())
    }

    /// The free places of each KV arena, as offsets into it in ascending order: its free units
    /// as the pool states them (an arena reserves no units: unit `i` is at offset `i` units).
    fn free_places(&self) -> BTreeMap<u32, Vec<u64>> {
        let stated = self.pool.replay_stated(&self.names, &[], 0);
        let mut places: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
        let free = stated
            .lines()
            .find_map(|line| line.strip_prefix("free "))
            .unwrap_or("");
        for token in free.split_whitespace() {
            let Some((region, span)) = token.split_once(':') else {
                continue;
            };
            let Ok(region) = region.parse::<u8>() else {
                continue;
            };
            if region != UNITS && !(self.shape.update && region == TARGET_UNITS) {
                continue;
            }
            let (first, last) = span.split_once('-').unwrap_or((span, span));
            let (Ok(first), Ok(last)) = (first.parse::<u64>(), last.parse::<u64>()) else {
                continue;
            };
            places
                .entry(u32::from(region))
                .or_default()
                .extend((first..=last).map(|unit| unit * KV_BYTES));
        }
        places
    }

    /// The copies in flight by the request that started each: those an
    /// worker runs, or the tasks, an import of no page among them.
    fn in_flight(&self, tasks: bool) -> Vec<((u32, u16), RequestId)> {
        self.pool.in_flight(tasks)
    }

    /// Whether a prefetch or a put is in flight.
    fn tier_task(&self) -> bool {
        self.pool.has_tier_task()
    }

    /// The steps the model's environment can take in this state.
    fn steps(&self) -> Vec<Step> {
        let shape = self.shape;
        // The prefill group's workers stamp: the model's `Stamping`.
        let masks = 2;
        let mut steps = vec![Step::Evict];
        let room = self.copies < shape.copies;
        for owner in 1..=shape.owners {
            if self.two_sessions() && owner == 2 && !self.target_open() {
                continue;
            }
            if owner == 1 && !self.pool.has_session(SESSION) {
                continue;
            }
            steps.extend((0..shape.groups).map(|group| Step::Attach(owner, group)));
            steps.extend((0..shape.groups).map(|group| Step::Allocate(owner, group)));
            steps.push(Step::Pin(owner));
            if room {
                steps.extend([
                    Step::Clone(owner),
                    Step::Load(owner),
                    Step::Save(owner),
                    Step::Restore(owner),
                ]);
            }
            for mask in 0..masks {
                steps.extend([
                    Step::Release(owner, mask),
                    Step::Detach(owner, mask),
                    Step::Commit(owner, mask),
                ]);
                if shape.crossings {
                    steps.push(Step::Replicate(owner, mask));
                }
                if shape.handoffs {
                    steps.push(Step::Lend(owner, mask));
                }
            }
            if shape.handoffs {
                let other = shape.owners + 1 - owner;
                for pages in [true, false] {
                    steps.extend([
                        Step::Import(owner, Some(other), pages),
                        Step::Import(owner, None, pages),
                    ]);
                }
                steps.extend([
                    Step::GiveBack(owner),
                    Step::Borrow(owner),
                    Step::ReleaseBorrows(Some(owner)),
                ]);
            }
        }
        if shape.handoffs {
            steps.push(Step::ReleaseBorrows(None));
        }
        for group in 0..shape.groups {
            if room {
                steps.push(Step::Store(group));
            }
            for client in [SESSION, TARGET] {
                if self
                    .pool
                    .group_completed(client, GroupId(group))
                    .is_some_and(|completed| completed < MAX_COMPLETED)
                {
                    steps.push(Step::Advance(client, group));
                }
            }
        }
        if shape.update {
            // Memory moves by a unit at a time between the two regions, and
            // in `resize` slot rows into and out of the target's slot region.
            let mut regions = vec![(UNITS, shape.units), (TARGET_UNITS, shape.units)];
            if shape.resize_rows {
                regions.push((TARGET_ROWS, shape.rows));
            }
            for (region, room) in regions {
                if region != UNITS && !self.target_open() {
                    continue;
                }
                let now = self.pool.region_units(region);
                if now > 0 {
                    steps.push(Step::Resize(region, now - 1));
                }
                if now < room {
                    steps.push(Step::Resize(region, now + 1));
                }
            }
            match self.pool.trial_state(2) {
                Some(true) if self.target_open() => steps.push(Step::Publish),
                Some(true) => steps.push(Step::RollBack),
                _ => {}
            }
        }
        if shape.loss {
            // A session ends: its engine is lost. In an update's shape only
            // the target's engine is.
            let losable: &[u32] = if shape.update {
                &[TARGET]
            } else {
                &[SESSION, TARGET]
            };
            for client in losable {
                if self.pool.has_session(*client) {
                    steps.push(Step::Close(*client));
                }
            }
        }
        for copy in 0..self.in_flight(false).len() {
            for mask in 0..masks {
                steps.extend([
                    Step::Finish(copy, true, mask),
                    Step::Finish(copy, false, mask),
                ]);
            }
        }
        if shape.tiers {
            steps.push(Step::Deadline);
            if !self.tier_task() {
                steps.extend([Step::Prefetch, Step::Put]);
            }
        }
        for (index, task) in self.in_flight(true).into_iter().enumerate() {
            // An import's task copies no keys: it ends, or its executor is lost first (the
            // model's `ImportLost`; its end after the loss is `LostEnd`).
            if self.pool.has_import(&task) {
                steps.push(Step::Lost(index));
            } else if !self.pool.lost_import(&task) {
                steps.push(Step::Done(index));
            }
            steps.extend([Step::Ended(index, true), Step::Ended(index, false)]);
        }
        steps
    }

    /// Takes a step: the input it is in this state, acted on as the buffer
    /// pool's thread acts on it. Returns the input.
    fn apply(&mut self, step: Step) -> Result<Input, String> {
        // An owner's request goes on its session's queue pair, under its
        // number there.
        let named = match step {
            Step::Attach(o, _)
            | Step::Allocate(o, _)
            | Step::Pin(o)
            | Step::Clone(o)
            | Step::Load(o)
            | Step::Save(o)
            | Step::Restore(o)
            | Step::Release(o, _)
            | Step::Detach(o, _)
            | Step::Commit(o, _)
            | Step::Replicate(o, _)
            | Step::Lend(o, _)
            | Step::Import(o, ..)
            | Step::GiveBack(o)
            | Step::Borrow(o)
            | Step::ReleaseBorrows(Some(o)) => Some(self.queue_of(o)),
            _ => None,
        };
        let queue = match step {
            Step::Resize(TARGET_UNITS | TARGET_ROWS, _) => TARGET_QUEUE,
            Step::Finish(copy, ..) => self.in_flight(false)[copy].0,
            _ => named.map_or(QUEUE, |(queue, _)| queue),
        };
        let owner = |_: u64| named.map_or(OwnerId(0), |(_, owner)| owner);
        let request = match step {
            Step::Attach(o, group) => Request::Attach {
                owner: owner(o),
                group: GroupId(group),
            },

            Step::Allocate(o, group) => {
                let client = named.map_or(SESSION, |(queue, _)| queue.0);
                let completed = self
                    .pool
                    .group_completed(client, GroupId(group))
                    .unwrap_or(0);
                Request::Grow {
                    group: GroupId(group),
                    stamp: completed + 1,
                    items: vec![(owner(o), vec![(KV, 1)])],
                }
            }
            Step::Pin(o) => Request::Pin {
                owner: owner(o),
                class: KV,
                at: 0,
                keys: vec![key()],
            },
            Step::Clone(o) => Request::Clone {
                owner: owner(o),
                class: KV,
                at: 0,
                key: key(),
            },
            Step::Load(o) => Request::Load {
                owner: owner(o),
                class: KV,
                at: 0,
                keys: vec![key()],
            },
            Step::Save(o) => Request::Save {
                owner: owner(o),
                key: key(),
                units: 1,
            },
            Step::Restore(o) => Request::Restore {
                owner: owner(o),
                key: key(),
            },
            Step::Store(group) => Request::Store {
                group: GroupId(group),
                keys: vec![key()],
                tier: Medium::Host,
                reservation: None,
            },
            Step::Evict => Request::Evict { keys: vec![key()] },
            Step::Release(o, mask) => Request::Release {
                owner: owner(o),
                class: KV,
                at: 0,
                count: 1,
                after: stamps(mask),
            },
            Step::Detach(o, mask) => Request::Detach {
                owner: owner(o),
                after: stamps(mask),
            },
            Step::Commit(o, mask) => Request::Commit {
                owner: owner(o),
                class: KV,
                at: 0,
                key: key(),
                tokens: 64,
                after: stamps(mask),
            },
            Step::Replicate(o, mask) => Request::Replicate {
                owner: owner(o),
                class: KV,
                at: 0,
                from: UNITS,
                group: GroupId(1),
                after: stamps(mask),
            },
            Step::Lend(o, mask) => Request::Lend {
                owner: owner(o),
                lease: 1_000,
                after: stamps(mask),
            },
            Step::Import(o, lender, pages) => Request::Import {
                owner: owner(o),
                tables: if pages { vec![(KV, 0, 1)] } else { Vec::new() },
                // A lend of this pool is its owner's in this session; another host's is
                // reached at its server's endpoint.
                lender: match lender {
                    Some(lender) => Lender {
                        endpoint: None,
                        session: self.queue_of(lender).0.0,
                        owner: self.queue_of(lender).1,
                    },
                    None => Lender {
                        endpoint: Some("peer:1".to_owned()),
                        session: SESSION,
                        owner: OwnerId(1),
                    },
                },
                follow: false,
                transport: storage::runtime::TransportCode(0),
                trace: 0,
            },
            Step::GiveBack(o) => return self.acted(Input::GiveBack(queue.0, owner(o))),
            Step::Borrow(o) => return self.acted(Input::Borrow(PEER, queue.0, owner(o))),
            Step::ReleaseBorrows(Some(o)) => {
                return self.acted(Input::ReleaseBorrows(PEER, (queue.0, owner(o))));
            }
            // The peer's connection closes: the pool holds each borrow for its revocation,
            // which nothing here reads past, so each is answered at once, in the one step.
            Step::ReleaseBorrows(None) => {
                let mut held = Held::default();
                let gone = Input::BorrowerGone(PEER);
                self.act_with(&mut held, &gone)?;
                let lends: Vec<_> = held.revoking.iter().map(|revoke| revoke.lend()).collect();
                for lend in lends {
                    self.act_with(&mut held, &Input::Revoked(PEER, lend))?;
                }
                return Ok(gone);
            }
            Step::Finish(copy, ok, mask) => Request::Finish {
                copy: self.in_flight(false)[copy].1,
                ok,
                after: stamps(mask),
            },
            Step::Prefetch => Request::Prefetch {
                group: GroupId(0),
                class: KV,
                units: 0,
                keys: vec![key()],
                deadline: u64::MAX - 1,
            },
            Step::Put => Request::Store {
                group: GroupId(0),
                keys: vec![key()],
                tier: Medium::Remote,
                reservation: None,
            },
            Step::Advance(client, group) => {
                let completed = self
                    .pool
                    .group_completed(client, GroupId(group))
                    .unwrap_or(0);
                return self.acted(Input::Completed(client, GroupId(group), completed + 1));
            }
            Step::Resize(region, units) => {
                // The shapes' unit regions have units of 64 bytes, their slot regions rows of 8.
                let part = if matches!(region, UNITS | TARGET_UNITS) {
                    64
                } else {
                    8
                };
                Request::SetTarget {
                    arena: u32::from(region),
                    bytes: u64::from(units) * part,
                }
            }
            Step::Publish => return self.acted(Input::Publish(2)),
            Step::Close(client) => return self.acted(Input::Close(client, usize::MAX)),
            Step::RollBack => return self.acted(Input::RollBack(2, usize::MAX)),
            Step::Deadline => return self.acted(Input::Tick(u64::MAX - 1)),
            Step::Done(task) => return self.acted(Input::Done(self.in_flight(true)[task], 64)),
            Step::Ended(task, ok) => {
                return self.acted(Input::Ended(self.in_flight(true)[task], ok));
            }
            Step::Lost(task) => return self.acted(Input::Lost(self.in_flight(true)[task])),
        };
        let input = self.request_on(queue, request);
        self.acted(input)
    }

    fn acted(&mut self, input: Input) -> Result<Input, String> {
        self.act(&input)?;
        Ok(input)
    }

    /// The state in the terms of the design model, one line per fact.
    fn state(&self) -> String {
        let owners: Vec<_> = (1..=self.shape.owners)
            .map(|number| self.queue_of(number))
            .collect();
        self.pool.replay_stated(&self.names, &owners, self.copies)
    }

    /// What tells two states of the enumeration apart: the state in the
    /// model's terms, and what the model does not state and a later step
    /// depends on, in lines that start with `#`, which the states for the
    /// model's states leave out. The model has one kind of block and frees
    /// any row; the buffer pool keeps a key's class and the order in which
    /// rows were given back.
    fn identity(&self) -> String {
        let mut identity = format!(
            "{}\n{}",
            self.state(),
            self.pool.replay_classes(&self.names)
        );
        self.pool.append_returned_rows(&mut identity);
        identity
    }

    /// A transition the model does not allow, made by hand: a commit takes
    /// effect while the stamp it waits for is not reached (R3). The step check
    /// of `tools/verification/buffer-pool/scripts/agreement_steps.sh` is to report it.
    fn forged() -> Result<String, String> {
        let mut driver = Self::new(SHAPES[0])?;
        driver.apply(Step::Attach(1, 0))?;
        driver.apply(Step::Allocate(1, 0))?;
        let before = driver.state();

        // The commit waits for the stamp 1 of the group; it is made due with
        // `completed` at 1 and left with `completed` at 0.
        let commit = driver.apply(Step::Commit(1, 1))?;
        driver
            .pool
            .set_group_completed(SESSION, GroupId(0), MAX_COMPLETED)?;
        driver.pool.settle_for_verification();
        driver.pool.set_group_completed(SESSION, GroupId(0), 0)?;
        driver.pool.settle_for_verification();
        while driver.pool.next_completion().is_some() {}
        Ok(format!(
            "{}state 0\n{before}\n\nstate 1\n{}\n\nstep 0 1 {}\n",
            driver.pool.replay_layout(&SessionNames::default()),
            driver.state(),
            stated_input(&driver.pool, &SessionNames::default(), &commit)
        ))
    }

    /// Every request sequence of one configuration ([`enumerate`]): the distinct states reached
    /// and the distinct transitions between two of them.
    /// Every request sequence of one configuration, driven through the shared
    /// [`hlse_core::harness::enumerate`] harness.
    fn enumerate_shape(shape: Shape, directory: Option<&Path>) -> Result<(usize, usize), String> {
        struct StepMachine {
            driver: Driver,
            last_input: Option<String>,
            error: Option<String>,
        }

        impl Machine for StepMachine {
            type Input = Step;
            type Output = String;

            fn take(&mut self, step: Step) {
                let pre_text = |driver: &Driver, input: &Input| {
                    stated_input(&driver.pool, &driver.names, input)
                };
                // Capture `stated_input` against the pre-state before mutating `driver.pool` so
                // session names match `tools/verification/buffer-pool/scripts/steps.py`.
                let pre_pool = super::serde_image::to_newest(&self.driver.pool).ok();
                let pre_names = self.driver.names.clone();
                match self.driver.apply(step) {
                    Ok(input) => {
                        let text = match pre_pool
                            .and_then(|bytes| super::serde_image::from_slice(&bytes).ok())
                        {
                            Some((pool, _)) => stated_input(&pool, &pre_names, &input),
                            None => pre_text(&self.driver, &input),
                        };
                        self.last_input = Some(text);
                    }
                    Err(err) => self.error = Some(err),
                }
            }

            fn next(&mut self) -> Option<String> {
                self.last_input.take()
            }
        }

        #[derive(Clone)]
        struct Snapshot {
            identity: String,
            image: Vec<u8>,
            copies: u32,
            number: u64,
            names: SessionNames,
            shape: Shape,
        }

        let start = Self::new(shape)?;
        let layout = start.pool.replay_layout(&SessionNames::default());
        let mut index = BTreeMap::from([(start.identity(), 0usize)]);
        let mut transitions = BTreeSet::new();
        let mut steps = BTreeSet::new();
        let mut most_copies = 0u32;

        let initial = StepMachine {
            driver: start,
            last_input: None,
            error: None,
        };

        let capture = |m: &StepMachine| {
            #[expect(
                clippy::expect_used,
                reason = "enumeration must fail loudly on image encoding defects rather than masking them with empty bytes"
            )]
            let image = super::serde_image::to_newest(&m.driver.pool)
                .expect("buffer pool image encoding failed during enumeration");
            Snapshot {
                identity: m.driver.identity(),
                image,
                copies: m.driver.copies,
                number: m.driver.number,
                names: m.driver.names.clone(),
                shape: m.driver.shape,
            }
        };
        let rebuild = |s: &Snapshot, _path: &[Step]| {
            #[expect(
                clippy::expect_used,
                reason = "enumeration must fail loudly on image decoding defects rather than substituting an empty pool"
            )]
            let (pool, _) = super::serde_image::from_slice(&s.image)
                .expect("buffer pool image decoding failed during enumeration");
            StepMachine {
                driver: Driver {
                    shape: s.shape,
                    pool,
                    names: s.names.clone(),
                    number: s.number,
                    copies: s.copies,
                },
                last_input: None,
                error: None,
            }
        };

        harness::enumerate(
            initial,
            usize::MAX,
            harness::Exploration {
                capture,
                rebuild,
                state_key: |s: &Snapshot| s.identity.clone(),
                alphabet: |m: &StepMachine| m.driver.steps(),
                check: |m: &StepMachine| {
                    if let Some(err) = &m.error {
                        return Err(err.clone());
                    }
                    m.driver.pool.check().map_err(|inconsistency| {
                        format!(
                            "{}: {inconsistency} at
{}",
                            shape.name,
                            m.driver.state()
                        )
                    })
                },
                visit: |t: harness::Transition<Snapshot, Step, String>| {
                    most_copies = most_copies.max(t.post.copies);
                    let source = {
                        let known = index.len();
                        *index.entry(t.pre.identity).or_insert(known)
                    };
                    let target = {
                        let known = index.len();
                        *index.entry(t.post.identity).or_insert(known)
                    };
                    if target != source {
                        transitions.insert((source, target));
                        if let Some(input_text) = t.outputs.into_iter().next() {
                            steps.insert((source, target, input_text));
                        }
                    }
                },
            },
        )
        .map_err(|err| format!("{}: {err:?}", shape.name))?;

        if most_copies < shape.copies {
            return Err(format!(
                "{}: the sequences made at most {most_copies} copies, short of the bound {}",
                shape.name, shape.copies
            ));
        }

        if let Some(directory) = directory {
            let mut states: Vec<(&String, &usize)> = index.iter().collect();
            states.sort_unstable_by_key(|(_, number)| **number);
            let (mut text, mut with_inputs) = (String::new(), layout);
            for (state, number) in states {
                let stated: Vec<&str> = state
                    .lines()
                    .filter(|line| !line.starts_with('#'))
                    .collect();
                let _ = writeln!(
                    text,
                    "state {number}
{}
",
                    stated.join(
                        "
"
                    )
                );
                let lines: Vec<&str> = state.lines().filter(|line| !line.is_empty()).collect();
                let _ = writeln!(
                    with_inputs,
                    "state {number}
{}
",
                    lines.join(
                        "
"
                    )
                );
            }
            for (source, target) in &transitions {
                let _ = writeln!(text, "step {source} {target}");
            }
            for (source, target, input) in &steps {
                let _ = writeln!(with_inputs, "step {source} {target} {input}");
            }
            for (extension, contents) in [("txt", text), ("steps", with_inputs)] {
                let path = directory.join(format!("{}.{extension}", shape.name));
                std::fs::write(&path, contents)
                    .map_err(|error| format!("{}: {error}", path.display()))?;
            }
        }
        Ok((index.len(), transitions.len()))
    }
}

/// The names of the configurations, in the order [`enumerate`] takes them.
pub fn shapes() -> impl Iterator<Item = &'static str> {
    SHAPES.iter().map(|shape| shape.name)
}

/// L1: every request sequence of the configurations `names` (every
/// configuration when empty) keeps the pool's invariants, and reaches the model's bounds: a
/// configuration whose sequences make copies reaches a state that made as many as its bound
/// (`MaxCopies`). With `states` a directory, each configuration's states and the transitions
/// between them are written there for the comparison with the model's states (`<shape>.txt`),
/// and with the input of each transition and the layout for the comparison with the model's
/// steps (`<shape>.steps`, and a transition the model does not allow as `forged.steps`).
///
/// Returns, per configuration enumerated in that order, the name of its `MC_Pool` configuration
/// (`core` is `MC_PoolCore`) with the distinct states it reached and the distinct transitions
/// between two of them.
///
/// # Errors
///
/// The first inconsistency, with the step and the state it arose from; a configuration that
/// does not reach its bound; a name of no configuration; or a file that cannot be written.
#[expect(
    clippy::type_complexity,
    reason = "each configuration's name with the two counts its enumeration reached"
)]
pub fn enumerate(
    names: &[String],
    states: Option<&Path>,
) -> Result<Vec<(&'static str, (usize, usize))>, String> {
    if let Some(unknown) = names
        .iter()
        .find(|name| !shapes().any(|shape| shape == *name))
    {
        return Err(format!("no configuration is named {unknown}"));
    }
    let chosen = SHAPES
        .iter()
        .filter(|shape| names.is_empty() || names.iter().any(|name| name == shape.name));
    let mut reached = Vec::new();
    for shape in chosen {
        reached.push((shape.name, Driver::enumerate_shape(*shape, states)?));
    }
    if let Some(directory) = states {
        let path = directory.join("forged.steps");
        std::fs::write(&path, Driver::forged()?)
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(reached)
}

#[cfg(test)]
mod tests {
    use super::enumerate;

    /// L1 on the smallest configuration, on every build of the tests: every request sequence of
    /// `core` keeps the invariants. `buffer-pool-verify enumerate` takes every configuration.
    #[test]
    fn every_request_sequence_of_the_core_configuration_keeps_the_invariants() {
        let reached = enumerate(&["core".to_owned()], None).unwrap();
        assert_eq!(reached.len(), 1);
        let (_, (_, transitions)) = reached[0];
        assert!(transitions > 0, "{reached:?}");
    }
}
