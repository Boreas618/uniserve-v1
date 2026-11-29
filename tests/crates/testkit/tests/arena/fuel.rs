//! The built-in allocator in the built-in packages' module, under the runtime and the fuel a
//! scheduler hosts it with: every call of a workload's replay crosses the module boundary and
//! runs within the instructions a schedule's call may execute.

use evoserve::abi;
use evoserve::allocator::{Allocator, Arena, Demand, Medium, Move, Page};
use evoserve::objects::AllocatorHostObject;

use crate::replay::{Model, replay};
use crate::trace::{self, SEEDS};
use crate::{ARENA, SLAB, measures};

/// The base's answers to the allocator's base functions: the comparison's arena, which holds no
/// page before the allocator names it.
struct Host;

impl AllocatorHostObject for Host {
    fn arenas(&self) -> Vec<Arena> {
        vec![Arena {
            index: 0,
            medium: Medium::Device,
            bytes: ARENA,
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
}

impl Hosted {
    /// The reply of the call of `method` just made, once the call's lent handles ended.
    fn reply<R>(&mut self, method: u32, reply: registry::Result<R>) -> R {
        self.registry.end_call();

        reply.unwrap_or_else(|error| panic!("Allocator method {method}: {error}"))
    }
}

impl Allocator for Hosted {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        let method = abi::allocator::ALLOCATE;
        let reply = self
            .registry
            .call("Allocator", "allocator", method, &(demands,));
        self.reply(method, reply)
    }

    fn deallocate(&mut self, pages: &[Page]) {
        let method = abi::allocator::DEALLOCATE;
        let reply: registry::Result<()> =
            self.registry
                .call("Allocator", "allocator", method, &(pages,));
        self.reply(method, reply)
    }

    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
        let method = abi::allocator::MIGRATE;
        let reply = self
            .registry
            .call("Allocator", "allocator", method, &(unplaced,));
        self.reply(method, reply)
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
    objects.register_service::<dyn AllocatorHostObject>(Box::new(Host), registry::Access::Read);
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let registry =
        registry::Registry::with_builtins(builtins, None, objects, registry::Budget::SCHEDULE)
            .expect("the built-in packages instantiate");

    let measures_of = replay(
        &trace::shifting(SEEDS[0]),
        &Model::qwen36(),
        ARENA,
        &mut Hosted { registry },
    );

    assert_eq!(measures_of, measures(SLAB[0]));
}
