//! Standalone Rust safety harness for dual-arena shortage isolation, zero-page preemption
//! protection, shortage-wait exclusion/wake, and zero-placed withheld-deadline guards in
//! `hlse_core::serving` (`DualArenaRelief.tla` / `DualArenaReliefProps.tla`).
//!
//! Driven by `tools/verification/scheduler/scripts/rust_hazards.py`: must exit 0 against the
//! unmutated shipped source and emit `VIOLATED:<PropertyName>` when any of the 5 Track 1A
//! serving guards is mutated.

use std::num::NonZeroU32;

use hlse_core::contexts::{ContextDecl, Kind};
use hlse_core::decision::{Candidates, Pick};
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::violate;
use hlse_core::requests::Stop;
use hlse_core::scheduler::Budget;
use hlse_core::serving::{
    Answer, ArenaRole, Arrival, Input, Output, ReliefCandidate, Serving, ServingConfig,
    ShortageContext, cache_role_reclaimable, plan_shortage_relief,
    reclaim_unheld_after_preempt_allowed,
};

fn make_serving() -> Serving {
    Serving::try_new(ServingConfig {
        groups: 1,
        budget: Budget {
            tokens: 64,
            requests: 8,
            queue_depth: 2,
            call_window: 2,
        },
        stall: 1000,
        block_size: 4,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        snapshots: Vec::new(),
    })
    .expect("valid Serving parameters")
}

fn arrive(s: &mut Serving, request: u64, prompt: &[u32], max_tokens: u32) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
        prompt: prompt.to_vec(),
        seed: 0,
        stop: Stop {
            max_tokens,
            min_tokens: 0,
            eos: vec![99],
            ignore_eos: false,
        },
        home: 0,
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: false,
        import: None,
        chain: None,
    }));
    drain(s)
}

fn answer_next(s: &mut Serving, outputs: Vec<Output>, positions: u32) {
    for out in outputs {
        if let Output::Next(next) = out {
            s.take(next.answer(Some((0, positions))));
            let _ = drain(s);
        }
    }
}

fn check_dual_arena_relief_isolation() {
    if cache_role_reclaimable(ArenaRole::Mutable, ArenaRole::Immutable) {
        violate(
            "DualArenaReliefIsolation",
            "EvictRoCacheOnRwShortage: rw shortage permitted evicting ro prefix cache",
        );
    }
    if reclaim_unheld_after_preempt_allowed(ArenaRole::Immutable) {
        violate(
            "DualArenaReliefIsolation",
            "CreditRoEvictToRw: post-preemption reclaim_unheld permitted on ro cache",
        );
    }

    let cands = vec![
        ReliefCandidate {
            request: 1,
            held_rw: 0,
            held_ro: 2,
            is_continuation: false,
            oversized: true,
            waiting_room: true,
        },
        ReliefCandidate {
            request: 2,
            held_rw: 4,
            held_ro: 2,
            is_continuation: false,
            oversized: true,
            waiting_room: true,
        },
    ];
    let plan = plan_shortage_relief(&ShortageContext {
        short_req: 1,
        short_is_continuation: false,
        shortage_role: ArenaRole::Mutable,
        cache_role: ArenaRole::Immutable,
        candidates: &cands,
        growing: true,
        import_deadlock: false,
        alone: false,
        returning: false,
    });
    if plan.evict_cache {
        violate(
            "DualArenaReliefIsolation",
            "EvictRoCacheOnRwShortage: plan_shortage_relief enabled evict_cache on rw shortage",
        );
    }
    if plan.reclaim_unheld_after_preempt {
        violate(
            "DualArenaReliefIsolation",
            "CreditRoEvictToRw: plan_shortage_relief enabled post-preempt reclaim_unheld on ro",
        );
    }
    if plan.victims.contains(&1) {
        violate(
            "NoZeroPagePreemption",
            "PreemptZeroPageVictim: selected a candidate holding 0 rw pages as victim",
        );
    }
    assert_eq!(plan.victims, vec![2]);
}

fn check_short_wait_exclusion_and_wake() {
    let mut s = make_serving();
    let out1 = arrive(&mut s, 1, &[1, 2, 3, 4], 8);
    answer_next(&mut s, out1, 4);
    let out2 = arrive(&mut s, 2, &[5, 6, 7, 8], 8);
    answer_next(&mut s, out2, 4);

    s.take(Input::DeferShortage { request: 1 });
    let _ = drain(&mut s);

    let (cands, _) = s.candidates();
    if cands.contains(&1) {
        violate(
            "ShortWaitExclusionAndWake",
            "StarveDecodeBehindGrowingShortage: shortage-parked request stayed in scheduler candidates",
        );
    }
    if !cands.contains(&2) {
        violate(
            "ShortWaitExclusionAndWake",
            "StarveDecodeBehindGrowingShortage: ready decode peer disappeared from candidates",
        );
    }

    s.take(Input::WakeShortage { group: Some(0) });
    let _ = drain(&mut s);
    let (cands_after, _) = s.candidates();
    if !cands_after.contains(&1) {
        violate(
            "ShortWaitExclusionAndWake",
            "WakeShortage failed to restore parked request to scheduler candidates",
        );
    }
}

fn check_no_zero_placed_busy_spin() {
    let mut s = make_serving();
    let out1 = arrive(&mut s, 1, &[1, 2, 3, 4], 8);
    answer_next(&mut s, out1, 4);

    // Open a decision whose sole row has NOT been placed yet (`placed == 0`).
    s.dispatch(|reqs: Candidates<'_, u64>, groups: Candidates<'_, u32>| -> Answer<'_> {
        let g = groups.split().into_iter().next().unwrap().0;
        let work: Vec<(Pick<'_, u64>, NonZeroU32)> = reqs
            .split()
            .into_iter()
            .map(|(p, _)| (p, NonZeroU32::new(4).unwrap()))
            .collect();
        vec![(g, work)]
    });
    let _ = drain(&mut s);

    if s.withheld_due_at(false, Some(100), 50).is_some() {
        violate(
            "NoZeroPlacedBusySpin",
            "SpinOnZeroPlaced: withheld_due_at returned Some when zero open rows were placed",
        );
    }
}

fn main() {
    check_dual_arena_relief_isolation();
    check_short_wait_exclusion_and_wake();
    check_no_zero_placed_busy_spin();
}
