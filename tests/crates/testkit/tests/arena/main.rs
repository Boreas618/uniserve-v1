//! The allocator packages over the core's buffer pool: shifting long/short workloads replayed
//! through the pool's arena ledger, which asks the allocator every question and checks every
//! offset and move against its invariants (non-overlap, alignment, bounds, capacity conservation),
//! with each allocator called natively via `hlse_testing::Base`.

#![cfg(test)]

mod fuel;
mod models;
mod replay;
mod scan;
mod trace;

use hlse::allocator::{Allocator, Arena, Demand, Medium, Move, Page, Room};
use hlse_testing::Base;

use replay::{Measures, Model, replay};
use trace::SEEDS;

/// Arena capacity sized as 4064 whole 2 MiB granules (`8.52 GB` class device arena) for the
/// shifting long/short stress replay.
const ARENA: u64 = 4064 * (2 << 20);

/// Recurrent-state checkpoint interval for the built-in `slab` allocator; the shifting workload
/// asks no optional copy.
const INTERVAL: u32 = 256;

/// Replays the shifting workload of `seed` with `allocator`, serving its base functions from a
/// host holding `ARENA`.
fn replayed(seed: u32, allocator: &mut dyn Allocator) -> Measures {
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: ARENA,
        pages: Vec::new(),
        granularity: 2 << 20,
        fenced: Vec::new(),
    });

    base.run(|| replay(&trace::shifting(seed), &Model::qwen36(), ARENA, allocator))
}

/// Runs `replay` for every seed concurrently, returning results in seed order.
fn every_seed<R: Send>(replay: impl Fn(u32) -> R + Sync) -> Vec<R> {
    let replay = &replay;
    std::thread::scope(|scope| {
        let replays: Vec<_> = SEEDS
            .iter()
            .map(|&seed| scope.spawn(move || replay(seed)))
            .collect();
        replays
            .into_iter()
            .map(|replay| replay.join().unwrap())
            .collect()
    })
}

/// Asserts observable allocator invariants for a completed shifting replay: zero offsets or moves
/// refused by the core's arena ledger, forward progress across the workload, and valid capacity
/// utilization.
fn assert_valid_replay(label: &str, seed: u32, measures: &Measures) {
    assert_eq!(
        measures.refused, 0,
        "{label} seed {seed}: core arena ledger refused offsets/moves: {measures:?}"
    );
    assert!(
        measures.steps > 0 && measures.peak_running > 0 && measures.mean_running > 0.0,
        "{label} seed {seed}: workload failed to make progress: {measures:?}"
    );
    assert!(
        measures.held_at_peak > 0.0 && measures.held_at_peak <= 1.0,
        "{label} seed {seed}: invalid peak held share: {measures:?}"
    );
}

/// `slab` serves every shifting workload to completion with zero offsets or moves refused by the
/// core's arena ledger.
#[test]
fn slab_serves_every_shifting_workload_within_invariants() {
    let replays = every_seed(|seed| replayed(seed, &mut allocators::slab::Slabs::new(INTERVAL)));

    for (seed, measures) in SEEDS.into_iter().zip(&replays) {
        assert_valid_replay("slab", seed, measures);
    }
}

/// `bands` serves every shifting workload to completion with zero offsets or moves refused by the
/// core's arena ledger.
#[test]
fn bands_serves_every_shifting_workload_within_invariants() {
    let replays = every_seed(|seed| replayed(seed, &mut allocators::bands::Bands::new(0)));

    for (seed, measures) in SEEDS.into_iter().zip(&replays) {
        assert_valid_replay("bands", seed, measures);
    }
}

/// Asks the indexed allocator and the scanning rule every question of a replay, and requires
/// the same answer of both.
struct Lockstep {
    indexed: allocators::slab::Slabs,
    scanning: scan::Slabs,
    /// The calls asked so far, which names the first that differs.
    calls: u64,
}

impl hlse::Checkpointable for Lockstep {}

impl Allocator for Lockstep {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        self.calls += 1;
        let offsets = self.indexed.allocate(demands);
        assert_eq!(
            offsets,
            self.scanning.allocate(demands),
            "allocate, call {}",
            self.calls
        );
        offsets
    }

    fn deallocate(&mut self, pages: &[Page]) {
        self.calls += 1;
        self.indexed.deallocate(pages);
        self.scanning.deallocate(pages);
    }

    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
        self.calls += 1;
        let moves = self.indexed.migrate(unplaced);
        assert_eq!(
            moves,
            self.scanning.migrate(unplaced),
            "migrate, call {}",
            self.calls
        );
        moves
    }
    fn holds(&self, arenas: &[Arena], pages: &[Room]) -> bool {
        let holds = self.indexed.holds(arenas, pages);
        assert_eq!(holds, self.scanning.holds(arenas, pages), "holds");
        holds
    }
}

/// The indexed `slab` places every page and names every move identically to the reference rule
/// that scans every slab for every page, call for call, on every shifting workload.
#[test]
#[ignore = "[hw:benchmark] the scanning rule takes about fifteen CPU-minutes a workload in an optimized build: \
            cargo test -p testkit --test arena --config profile.dev.package.testkit.opt-level=3 \
            --config profile.dev.package.allocators.opt-level=3 -- --ignored"]
fn slab_answers_every_call_as_the_scan_of_every_slab() {
    let replays = every_seed(|seed| {
        let mut lockstep = Lockstep {
            indexed: allocators::slab::Slabs::new(INTERVAL),
            scanning: scan::Slabs::new(INTERVAL),
            calls: 0,
        };
        let measures = replayed(seed, &mut lockstep);
        println!("seed {seed}: {} calls answered alike", lockstep.calls);
        measures
    });

    for (seed, measures) in SEEDS.into_iter().zip(&replays) {
        assert_valid_replay("slab-lockstep", seed, measures);
    }
}
