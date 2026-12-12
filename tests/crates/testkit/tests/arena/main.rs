//! The allocator packages over the core's buffer pool: the shifting workload of the comparison
//! with SGLang's unified memory replayed for Qwen3.6-35B-A3B on one GPU through the pool's arena
//! ledger, which asks the allocator every question and checks its every answer, each allocator
//! called natively with its base functions served by `hlse_testing::Base`. Each replay
//! reproduces the published measures of its workload, every model's pages are placed with either
//! allocator with no offset refused, and the indexed `slab` answers every call
//! as the scanning rule it implements does.

#![cfg(test)]

mod fuel;
mod models;
mod replay;
mod scan;
mod trace;

use hlse::allocator::{Allocator, Arena, Demand, Medium, Move, Page, Room};
use hlse_testing::Base;
use sha2::{Digest, Sha256};

use replay::{Measures, Model, replay};
use trace::SEEDS;

/// The device arena of the comparison: the one SGLang sizes for 262,144 tokens and 48 state
/// slots of Qwen3.6-35B-A3B on one GPU, 4064 slabs.
const ARENA: u64 = 8_523_776_000;

/// The interval of the built-in `slab`'s recurrent state copies; the workload asks no optional
/// copy, so it decides nothing here.
const INTERVAL: u32 = 256;

/// The published measures of a workload (steps, mean running, peak running, preemptions, moved
/// bytes, held share at the peak).
type Row = (u64, f64, usize, u64, u64, f64);

/// The published measures of `slab` on each workload of [`SEEDS`].
const SLAB: [Row; 4] = [
    (763, 25.56, 42, 124, 16_457_891_840, 0.9217491590581451),
    (755, 25.98, 43, 120, 14_953_316_352, 0.9153099471407977),
    (752, 25.51, 43, 110, 13_514_539_008, 0.8519557904853435),
    (731, 25.92, 44, 87, 16_081_289_216, 0.9136376741950986),
];

/// The published measures of `bands` on each workload of [`SEEDS`].
const BANDS: [Row; 4] = [
    (793, 24.58, 46, 73, 11_858_067_456, 0.9545795290725613),
    (780, 25.14, 53, 67, 13_545_717_760, 0.9607111965401249),
    (777, 24.67, 56, 75, 12_765_675_520, 0.9598462277751081),
    (758, 24.99, 47, 65, 12_388_925_440, 0.9781259010091302),
];

/// The measures a row states, with no offset refused.
fn measures(
    (steps, mean_running, peak_running, preempted, moved_bytes, held_at_peak): Row,
) -> Measures {
    Measures {
        steps,
        mean_running,
        peak_running,
        preempted,
        moved_bytes,
        refused: 0,
        held_at_peak,
    }
}

/// Replays the workload of `seed` with `allocator`, serving its base functions from a base whose
/// host has the comparison's arena.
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

/// Runs `replay` for every seed at once, each on a thread of its own, in seed order.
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

/// The workloads are the published traces: their JSON lines digest to the traces' SHA-256.
#[test]
fn the_workloads_are_the_published_traces() {
    let published = [
        "7a274c6b7e963a588fae3cdb35dae83766b942f333de7c1c96626c93aebc3d63",
        "50bfae21827856789f74dd62877fa12d814d6bb83547f10d22bdcc5ff1a8d91d",
        "87e24ce4e0f85a741a514da4f29ad6aa45930125f177743d6eb35bdcefccf788",
        "18203c9a8c3d91070271769db4059304bf0597c8d24567186d6e66c9a9f8434a",
    ];

    for (seed, published) in SEEDS.into_iter().zip(published) {
        let digest = Sha256::digest(trace::lines(&trace::shifting(seed)));
        let digest: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(digest, published, "the workload of seed {seed}");
    }
}

/// `slab` serves every workload with the published measures, the core refusing no offset.
#[test]
fn slab_serves_every_workload_as_published() {
    let replays = every_seed(|seed| replayed(seed, &mut allocators::slab::Slabs::new(INTERVAL)));

    assert_eq!(replays, SLAB.map(measures));
}

/// `bands` serves every workload with the published measures, the core refusing no offset.
#[test]
fn bands_serves_every_workload_as_published() {
    let replays = every_seed(|seed| replayed(seed, &mut allocators::bands::Bands::new(0)));

    assert_eq!(replays, BANDS.map(measures));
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

/// The indexed `slab` places every page and names every move as the rule that scans every slab
/// for every page, call for call, on every workload.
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

    assert_eq!(replays, SLAB.map(measures));
}
