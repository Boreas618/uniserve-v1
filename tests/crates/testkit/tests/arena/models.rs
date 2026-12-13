//! Every model's pages through the core's buffer pool with each allocator: a short mixed workload
//! over an arena that holds about eight of its longest requests, which the pool's arena ledger
//! checks offset by offset.

use hlse::allocator::{Allocator, Arena, Medium};
use hlse_testing::Base;

use crate::replay::{Arrival, Measures, Model, replay};

/// 240 requests, eight a step: a third long (2048 to 4096 prompt positions, 256 to 512 output),
/// the rest short (64 to 512 and 64 to 256), from a fixed linear congruential sequence.
fn trace() -> Vec<Arrival> {
    let mut state: u64 = 20261129;
    let mut next = |low: u32, high: u32| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let pages = low / 64 + ((state >> 33) as u32) % ((high - low) / 64 + 1);
        pages * 64
    };

    (0..240)
        .map(|index| {
            let long = index % 3 == 0;
            let (prompt, output) = if long {
                (next(2048, 4096), next(256, 512))
            } else {
                (next(64, 512), next(64, 256))
            };
            Arrival {
                arrival: index / 8,
                prompt,
                output,
            }
        })
        .collect()
}

/// An arena of whole 2 MiB granules that holds about eight long requests of `model` at their
/// longest.
fn arena_for(model: &Model) -> u64 {
    let block: u64 = model.per_block.iter().sum();
    let request: u64 = model.per_request.iter().sum();
    let bytes = 8 * ((4096 + 512) / 64 * block + request);

    bytes.div_ceil(2 << 20) * (2 << 20)
}

/// Replays the workload for `model` with `allocator`, its base serving the model's arena.
fn run(model: &Model, allocator: &mut dyn Allocator) -> Measures {
    let arena = arena_for(model);
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: arena,
        pages: Vec::new(),
        granularity: 2 << 20,
        fenced: Vec::new(),
    });

    base.run(|| replay(&trace(), model, arena, allocator))
}

/// Every model the packages declare places every page with either allocator: the core refuses
/// nothing and every request runs.
#[test]
fn every_model_places_its_pages_with_either_allocator() {
    for model in Model::all() {
        for (name, measures) in [
            ("slab", run(&model, &mut allocators::slab::Slabs::new(64))),
            ("bands", run(&model, &mut allocators::bands::Bands::new(0))),
        ] {
            assert_eq!(
                measures.refused, 0,
                "{} with {name}: {measures:?}",
                model.name
            );
            assert!(
                measures.peak_running > 0,
                "{} with {name}: {measures:?}",
                model.name
            );
        }
    }
}
