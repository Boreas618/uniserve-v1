//! The built-in allocator in the built-in packages' module, under the runtime and the fuel a
//! scheduler hosts it with: every call of a workload's replay crosses the module boundary and
//! runs within the instructions a schedule's call may execute.

use hlse::abi;
use hlse::allocator::{Allocator, Arena, Demand, Medium, Move, Page, Room};
use hlse::objects::Scheduler;

use crate::replay::{Model, replay};
use crate::trace::{self, SEEDS};
use crate::{ARENA, INTERVAL, assert_valid_replay, replayed};

/// The base's answers to the allocator's base functions: the comparison's arena, which holds no
/// page before the allocator names it.
struct Host;

impl Scheduler for Host {
    fn arenas(&self) -> Vec<Arena> {
        vec![Arena {
            index: 0,
            medium: Medium::Device,
            bytes: ARENA,
            pages: Vec::new(),
            granularity: 2 << 20,
            fenced: Vec::new(),
        }]
    }

    fn held(&self, _arena: u32, _from: u64) -> Vec<Page> {
        Vec::new()
    }
}

/// The allocator the built-in packages' module registers at `allocator`, called through the
/// registry as a scheduler calls it.
struct Hosted {
    registry: registry::Registry,
    /// When true, scale each call's fuel by `items.div_ceil(FETCH_SIZE).max(1)` matching the
    /// scheduler's production fuel contract (`backends/engine/src/scheduler/allocator.rs`).
    scale_fuel: bool,
}

impl Hosted {
    fn arm_fuel(&mut self, items: usize) {
        if self.scale_fuel {
            let budgets = (items as u64).div_ceil(FETCH_SIZE).max(1);
            self.registry
                .set_fuel(registry::Budget::SCHEDULE.fuel.saturating_mul(budgets));
        }
    }

    /// The reply of the call of `method` just made, once the call's lent handles ended.
    fn reply<R>(&mut self, method: u32, reply: registry::Result<R>) -> R {
        self.registry.end_call();

        reply.unwrap_or_else(|error| panic!("Allocator method {method}: {error}"))
    }
}

impl hlse::Checkpointable for Hosted {}

impl Allocator for Hosted {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        self.arm_fuel(demands.len());
        let method = abi::allocator::ALLOCATE;
        let reply = self
            .registry
            .call("Allocator", "allocator", method, &(demands,));
        self.reply(method, reply)
    }

    fn deallocate(&mut self, pages: &[Page]) {
        self.arm_fuel(pages.len());
        let method = abi::allocator::DEALLOCATE;
        let reply: registry::Result<()> =
            self.registry
                .call("Allocator", "allocator", method, &(pages,));
        self.reply(method, reply)
    }

    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
        self.arm_fuel(unplaced.len());
        let method = abi::allocator::MIGRATE;
        let reply = self
            .registry
            .call("Allocator", "allocator", method, &(unplaced,));
        self.reply(method, reply)
    }
    fn holds(&self, _arenas: &[Arena], _pages: &[Room]) -> bool {
        unreachable!("the fuel replay asks the hosted allocator nothing read-only")
    }
}

/// Every call the replay of the fixed workload asks of the built-in allocator, admissions of
/// 16,384-token prompts into the 4064 slabs of a full arena and the migrations that make room
/// among them, runs within the fuel of a schedule's call, and the module answers as the native
/// package does.
#[test]
fn the_built_in_allocator_answers_every_call_within_a_schedules_fuel() {
    let mut objects = registry::Objects::new(
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Discard),
        std::sync::Arc::new(registry::Unreachable),
    );
    objects.register_service::<dyn Scheduler>(Box::new(Host), registry::Access::Read);
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let registry =
        registry::Registry::with_builtins(builtins, None, objects, registry::Budget::SCHEDULE)
            .expect("the built-in packages instantiate");

    let measures_of = replay(
        &trace::shifting(SEEDS[0]),
        &Model::qwen36(),
        ARENA,
        &mut Hosted {
            registry,
            scale_fuel: true,
        },
    );

    let native = replayed(SEEDS[0], &mut allocators::slab::Slabs::new(INTERVAL));
    assert_valid_replay("slab-wasm", SEEDS[0], &measures_of);
    assert_eq!(measures_of, native);
}

/// The items a scheduler gives one schedule's fuel for: an allocator call runs within
/// `Budget::SCHEDULE.fuel` for every this many of the demands, held pages and arena granules it is
/// asked about (the engine's `FETCH_SIZE`), and one at least.
const FETCH_SIZE: u64 = 512;

/// The base's answers for one arena of the bytes it states, which holds no page before the
/// allocator names it.
struct Sized(u64);

impl Scheduler for Sized {
    fn arenas(&self) -> Vec<Arena> {
        vec![Arena {
            index: 0,
            medium: Medium::Device,
            bytes: self.0,
            // No page size stated: the arena's cell is one slab, so each size keeps a run of its
            // own span and the windows of the 28-slab page cross the two-slab runs.
            pages: Vec::new(),
            granularity: 2 << 20,
            fenced: Vec::new(),
        }]
    }

    fn held(&self, _arena: u32, _from: u64) -> Vec<Page> {
        Vec::new()
    }
}

/// A migration that finds no window to empty answers within the fuel its items are given. An
/// arena of 4096 slabs is filled with 4 MiB pages, a run of two slabs each, and 13 of them, far
/// apart, are given back: a 56 MiB page asks a window of 28 slabs, whose 14 runs (13 beside a free
/// pair) need more free pairs outside it than the 13 (or 12) there are. No window can be emptied,
/// so the migration moves nothing, and judging each window takes a bounded share of the call's
/// fuel rather than a trial of its pages against the whole arena.
#[test]
fn a_migration_that_empties_no_window_answers_within_its_fuel() {
    const MIB: u64 = 1 << 20;
    const SLABS: u64 = 4096;
    const FREED: u64 = 13;

    let mut objects = registry::Objects::new(
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Discard),
        std::sync::Arc::new(registry::Unreachable),
    );
    objects.register_service::<dyn Scheduler>(
        Box::new(Sized(SLABS * (2 * MIB))),
        registry::Access::Read,
    );
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    // The arena is filled without a bound on the calls' fuel: only the migration is measured.
    let unbounded = registry::Budget {
        fuel: u64::MAX / 2,
        deadline_ms: 0,
        ..registry::Budget::SCHEDULE
    };
    let registry = registry::Registry::with_builtins(builtins, None, objects, unbounded)
        .expect("the built-in packages instantiate");
    let mut hosted = Hosted {
        registry,
        scale_fuel: false,
    };

    let demand = |bytes: u64| Demand {
        request: hlse::request::Request::new(hlse::request::RequestId(1), None),
        context: 0,
        arena: 0,
        bytes,
        align: 2 * MIB,
        position: 64,
        optional: false,
        copy_of: None,
    };
    let pages: Vec<Demand> = (0..SLABS / 2).map(|_| demand(4 * MIB)).collect();
    let placed: Vec<u64> = hosted.allocate(&pages).into_iter().flatten().collect();
    assert_eq!(placed.len() as u64, SLABS / 2, "the pages fill the arena");
    let stride = placed.len() as u64 / FREED;
    let freed: Vec<Page> = (0..FREED)
        .map(|k| Page {
            arena: 0,
            offset: placed[(k * stride + stride / 2) as usize],
            bytes: 4 * MIB,
        })
        .collect();
    hosted.deallocate(&freed);

    // The fuel a scheduler gives the migration: its demand, the pages held and the arena's
    // granules.
    let items = 1 + (placed.len() as u64 - FREED) + SLABS;
    let share = registry::Budget::SCHEDULE.fuel * items.div_ceil(FETCH_SIZE);
    hosted.registry.set_fuel(share);
    let moves = hosted.migrate(&[demand(56 * MIB)]);

    assert!(moves.is_empty(), "{moves:?}");
}
