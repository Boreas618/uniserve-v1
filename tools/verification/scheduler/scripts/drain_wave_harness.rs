//! Standalone Rust safety harness for `hlse_core::serving::Serving` single-wave
//! full-concurrency lending drain (`DrainWave.tla`).
//!
//! Driven by `tools/verification/scheduler/scripts/rust_hazards.py` against both
//! the unmutated shipped `core/src/serving/` (exiting 0) and single-guard mutations
//! (`DoubleLend`, `SingleWaveCapped`, `ExpandDuringDrain`, `NoDeadlineFallback`),
//! each printing `VIOLATED:<PropertyName>` and exiting non-zero.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use hlse_core::contexts::{ContextDecl, Kind};
use hlse_core::fault::RequestId;
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::violate;
use hlse_core::requests::Stop;
use hlse_core::scheduler::Budget;
use hlse_core::serving::{Arrival, Input, Launch, Output, RowOutcome, Serving, ServingConfig};

fn make_serving() -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 1,
    };
    Serving::try_new(ServingConfig {
        groups: 4,
        budget,
        stall: 1000,
        block_size: 4,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        snapshots: Vec::new(),
    })
    .expect("valid serving parameters")
}

fn stop_spec() -> Stop {
    Stop {
        max_tokens: 100,
        min_tokens: 0,
        eos: vec![99],
        ignore_eos: false,
    }
}

fn answer_next(s: &mut Serving, outputs: Vec<Output>, positions: u32) {
    for out in outputs {
        if let Output::Next(next) = out {
            s.take(next.answer(Some((0, positions))));
            let _ = drain(s);
        }
    }
}

fn dispatch_one(s: &mut Serving, req: RequestId, group: u32, tokens: u32) -> Launch {
    let mut picked = false;
    s.dispatch(|requests, groups| {
        let g_pick = groups
            .split()
            .into_iter()
            .find(|(_, gid)| *gid == group)
            .map(|(p, _)| p);
        let r_pick = requests
            .split()
            .into_iter()
            .find(|(_, rid)| *rid == req)
            .map(|(p, _)| p);
        match (g_pick, r_pick) {
            (Some(gp), Some(rp)) => {
                picked = true;
                vec![(gp, vec![(rp, NonZeroU32::new(tokens).unwrap())])]
            }
            _ => Vec::new(),
        }
    });
    assert!(picked, "dispatch request {req}");
    let mut launch = None;
    let mut extra = Vec::new();
    for o in drain(s) {
        match o {
            Output::Grow(g) => {
                s.take(g.placed());
                for o2 in drain(s) {
                    match o2 {
                        Output::Launch(l) => launch = Some(l),
                        other => extra.push(other),
                    }
                }
            }
            Output::Launch(l) => launch = Some(l),
            other => extra.push(other),
        }
    }
    answer_next(s, extra, 1);
    launch.expect("launch")
}

fn finish_launch(s: &mut Serving, launch: Launch, token: u32) -> Vec<Output> {
    s.take(launch.finished(vec![RowOutcome::Done {
        tokens: vec![token],
        named: BTreeMap::new(),
    }]));
    drain(s)
}

fn setup_four_idle() -> Serving {
    let mut s = make_serving();
    for req in 1u64..=4 {
        let group = (req - 1) as u32;
        s.take(Input::Arrived(Arrival {
            request: req,
            prompt: vec![req as u32, req as u32 + 10, req as u32 + 20, req as u32 + 30],
            seed: 0,
            stop: stop_spec(),
            home: group,
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            continues: false,
            import: None,
            chain: None,
        }));
        let out = drain(&mut s);
        answer_next(&mut s, out, 4);
        let launch = dispatch_one(&mut s, req, group, 4);
        let out = finish_launch(&mut s, launch, 10 + req as u32);
        answer_next(&mut s, out, 1);
    }
    s
}

/// Checks `NoExpandDuringDrain`, single-wave full concurrency (`wave_limit: Some(usize::MAX)`),
/// `LendAtMostOnce`, and `LendReturned` accounting.
fn check_single_wave_drain() {
    let mut s = setup_four_idle();
    if !s.allows_arena_expansion() {
        violate("UncordonRestores", "uncordoned serving forbade expansion");
    }

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(100),
        wave_limit: Some(usize::MAX),
    });
    if s.allows_arena_expansion() {
        violate(
            "NoExpandDuringDrain",
            "allows_arena_expansion() returned true while cordoned",
        );
    }

    let out = drain(&mut s);
    let mut lent_once = BTreeSet::new();
    let mut wave1 = Vec::new();
    for o in out {
        if let Output::Lend(l) = o {
            let r = l.request();
            if !lent_once.insert(r) {
                violate("LendAtMostOnce", "request lent twice in Wave 1");
            }
            wave1.push(l);
        }
    }
    if wave1.len() != 4 || s.wave_active().len() != 4 || s.wave_limit() != usize::MAX {
        violate(
            "SingleWaveFull",
            &format!(
                "single-wave full drain expected 4 lends and usize::MAX cap, got lends={} active={:?} limit={}",
                wave1.len(),
                s.wave_active(),
                s.wave_limit(),
            ),
        );
    }

    // Calling Tick while Wave 1 is still active must NEVER double-lend any request.
    s.take(Input::Tick { now: 10 });
    for o in drain(&mut s) {
        if let Output::Lend(l) = o {
            if !lent_once.insert(l.request()) {
                violate("LendAtMostOnce", "Tick re-lent an already-lent request");
            }
            violate("LendAtMostOnce", "Tick emitted unexpected lend after full wave");
        }
    }

    // Check uniqueness in `wave_active` (DoubleLend guard).
    let unique_active: BTreeSet<u64> = s.wave_active().iter().copied().collect();
    if unique_active.len() != s.wave_active().len() {
        violate("LendAtMostOnce", "duplicate request id inside wave_active");
    }

    // Acknowledge and return every single-wave lend -> wave_active empties and wave_done == 4.
    let ids: Vec<u64> = wave1.iter().map(|l| l.request()).collect();
    for l in wave1 {
        s.take(l.taken());
        for o in drain(&mut s) {
            if let Output::Lend(dup) = o {
                if !lent_once.insert(dup.request()) {
                    violate("LendAtMostOnce", "request lent twice after taken()");
                }
            }
        }
    }
    for id in ids {
        s.take(Input::LendReturned { request: id });
        for o in drain(&mut s) {
            if let Output::Lend(dup) = o {
                if !lent_once.insert(dup.request()) {
                    violate("LendAtMostOnce", "request lent twice after LendReturned");
                }
            }
        }
    }
    if !s.wave_active().is_empty() || s.wave_done() != 4 {
        violate(
            "SingleWaveFull",
            &format!(
                "expected empty wave_active and wave_done == 4, got active={:?} done={}",
                s.wave_active(),
                s.wave_done(),
            ),
        );
    }
}

/// Checks `DeadlineFallbackSafe` / `DrainFinality`: once `now >= fallback`, every
/// remaining running request is lent immediately even when a bounded wave stalled.
fn check_hard_fallback() {
    let mut s = setup_four_idle();
    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(50),
        wave_limit: Some(1),
    });
    let mut lent = BTreeSet::new();
    for o in drain(&mut s) {
        if let Output::Lend(l) = o {
            let r = l.request();
            if !lent.insert(r) {
                violate("LendAtMostOnce", "duplicate lend before fallback");
            }
            s.take(l.taken());
            let _ = drain(&mut s);
        }
    }
    assert_eq!(lent.len(), 1);

    // Advance clock to hard fallback without returning the stalled lend.
    s.take(Input::Tick { now: 50 });
    for o in drain(&mut s) {
        if let Output::Lend(l) = o {
            let r = l.request();
            if !lent.insert(r) {
                violate("LendAtMostOnce", "duplicate lend at hard fallback");
            }
            s.take(l.taken());
            let _ = drain(&mut s);
        }
    }
    if lent.len() != 4 {
        violate(
            "Progress",
            &format!(
                "NoDeadlineFallback: only {}/4 requests lent at hard fallback",
                lent.len()
            ),
        );
    }
}

/// Checks `UncordonRestores`: uncordoning clears wave state and restores held requests.
fn check_uncordon_restores() {
    let mut s = setup_four_idle();
    // Put a decode step in flight on request 4 so Wave 1 holds it (`lend_due = true`).
    let l4 = dispatch_one(&mut s, 4, 3, 1);
    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(100),
        wave_limit: Some(usize::MAX),
    });
    let _ = drain(&mut s);
    if !s.wave_active().contains(&4) {
        violate("SingleWaveFull", "expected request 4 held in single wave");
    }

    s.take(Input::Uncordon);
    let _ = drain(&mut s);
    if !s.allows_arena_expansion() || !s.wave_active().is_empty() || s.wave_done() != 0 {
        violate("UncordonRestores", "Uncordon left drain/wave state dirty");
    }

    let out = finish_launch(&mut s, l4, 77);
    if out.iter().any(|o| matches!(o, Output::Lend(_))) {
        violate("UncordonRestores", "Uncordoned request still lent after step finished");
    }
}

fn main() {
    check_single_wave_drain();
    check_hard_fallback();
    check_uncordon_restores();
}
