//! Dual-arena publish, lookahead expansion, and switch-time host tier offload lifecycle tests.

use std::time::Duration;

use crossbeam_channel::bounded;
use engine::scheduler::{Bounded, Message, Output};
use hlse_core::contexts::ContextDecl;
use proto::request::{Event, FinishReason, MigrationCause, RequestId};
use storage::runtime::{Completion, Location, Request};

use crate::harness::{BLOCK, Deployment, Harness, KV_UNIT, sharing, token};

use super::pause_flush_resize::{bound, flush, placed};

/// In dual-arena mode (`[kv-0, kv-0-ro]`), committed blocks publish asynchronously via
/// `Completion::Move` into `kv-0-ro` and free `kv-0`, enabling sequential requests whose combined
/// cached blocks exceed `kv-0` alone and serving prefix cache hits directly from `kv-0-ro`.
#[test]
fn dual_arena_publishes_committed_blocks_to_ro_frees_rw_and_hits_cache_from_ro() {
    // `kv-0` (rw) holds 6 units while `kv-0-ro` (ro) holds 24 units (total 30 units).
    let mut harness = Deployment::tokens()
        .kv_units(6)
        .dual_arena(24)
        .kv_limit(30)
        .build();
    let rw = u32::from(harness.region("kv-0"));
    let ro = u32::from(harness.region("kv-0-ro"));

    // Run 3 distinct 16-token prompts (4 blocks each = 12 blocks total > rw's 6 units).
    for seq in 1u64..=3 {
        let id = harness.submit(token(seq, 16, 2));
        harness.settle(200);
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "req {seq}: {:?}",
            harness.terminal(id)
        );
    }
    // Drain asynchronous background publish moves queued by the final request's commits.
    harness.run(20);

    // Verify `Move` completions relocated all 12 committed pages from `rw` into `ro`.
    let moves_rw_to_ro = harness
        .pool
        .completions()
        .iter()
        .filter(|(_, _, completion)| {
            matches!(
                completion,
                Completion::Move {
                    page,
                    to: storage::runtime::Location::Page(dst),
                    ..
                } if page.arena == rw && dst.arena == ro
            )
        })
        .count();
    assert!(
        moves_rw_to_ro >= 12,
        "expected >= 12 rw->ro publish moves, saw {moves_rw_to_ro}"
    );

    // A follow-up request sharing prompt 1 hits the prefix cache directly from `kv-0-ro`!
    let skip = harness.batches().len();
    let before_completions = harness.pool.completions().len();
    let hit = harness.submit(sharing(10, 1, 16, 2));
    harness.settle(200);
    assert!(harness.finished_with(hit, FinishReason::MaxTokens));
    let pinned_in_ro =
        harness.pool.completions()[before_completions..]
            .iter()
            .any(|(_, _, completion)| {
                matches!(
                    completion,
                    Completion::Pinned { blocks, .. }
                        if !blocks.is_empty()
                            && blocks.iter().flatten().all(|page| page.arena == ro)
                )
            });
    assert!(pinned_in_ro, "prefix cache hit must pin pages from kv-0-ro");
    let first_batch = harness
        .batches()
        .into_iter()
        .skip(skip)
        .find(|batch| batch.requests.contains(&hit))
        .expect("a batch for the cached request");
    let first_pos = crate::harness::row_positions(&first_batch, hit)[0];
    assert!(
        first_pos >= 12,
        "expected prefix cache hit from ro (first_pos >= 12), got {first_pos}"
    );
}

/// Under Option (A) (`kv-0` starts at a small seed, `kv-0-ro` starts at 0, and `PoolCapacity`
/// states the full shared pool of `N` units), the scheduler admits a prompt exceeding `seed_rw`,
/// emits `Output::ExpandArena` to grow `kv-0` and `kv-0-ro` lazily from the shared pool, and
/// completes the request once the engine resizes the arenas.
#[test]
fn dual_arena_pool_capacity_admits_long_prompt_and_emits_expand_arena() {
    let mut harness = Deployment::tokens()
        .kv_units(4)
        .dual_arena(0)
        .kv_limit(24)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    // Epoch-private `kv-0` already holds its full 24-unit space quota at `admit`; declare total = 24.
    harness.apply(Message::PoolCapacity(rw, 24, 1));

    // A 36-token prompt needs 9 blocks (> seed rw = 4, <= shared pool 24): must NOT be refused.
    let id = harness.submit(token(1, 36, 4));
    let mut saw_expand_rw = false;
    let mut saw_expand_ro = false;
    let mut seen_outputs = harness.outputs().len();
    let mut cur_rw: u32 = 4;
    let mut cur_ro: u32 = 0;
    for _ in 0..300 {
        harness.step();
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    ..
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        for (target, _donor, units) in pending {
            let free = 24u32.saturating_sub(cur_rw + cur_ro);
            let add = units.min(free);
            if add > 0 {
                if target == rw {
                    saw_expand_rw = true;
                    cur_rw += add;
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(rw, cur_rw, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                    cur_rw = rx.try_recv().unwrap_or(cur_rw);
                } else if target == ro {
                    saw_expand_ro = true;
                    cur_ro += add;
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(ro, cur_ro, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                    cur_ro = rx.try_recv().unwrap_or(cur_ro);
                }
            }
        }
        if harness.terminal(id).is_some() {
            break;
        }
    }
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "long prompt failed: {:?}",
        harness.terminal(id)
    );
    assert!(saw_expand_rw, "scheduler must emit ExpandArena for rw");
    assert!(saw_expand_ro, "scheduler must emit ExpandArena for ro");
    assert!(cur_rw + cur_ro <= 24);
}

/// Proactive lookahead fires coarse-batch `Output::ExpandArena` requests while free pool segments
/// remain, and once the pool is fully mapped (`free_pool == 0`), steady-state traffic moves
/// segments only across the frontier (shifts the test carries out as the update thread does) and
/// every request finishes.
#[test]
fn dual_arena_lookahead_batches_expansions_and_serves_steady_state_within_the_pool() {
    // 64-unit shared pool: `rw = 16`, `ro = 16`, 32 unmapped free segments -> batch = 16 units,
    // low watermark = 8 units.
    let mut harness = Deployment::tokens()
        .kv_units(16)
        .dual_arena(16)
        .kv_limit(64)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 64, 1));

    let mut cur_rw: u32 = 16;
    let mut cur_ro: u32 = 16;
    let mut seen_outputs = harness.outputs().len();
    let mut ramp_expansions: Vec<(u8, u32)> = Vec::new();

    // Ramp phase: run distinct 16-token prompts (4 blocks each) until all 32 free segments are
    // mapped into `ro` in coarse batches.
    for seq in 1u64..=12 {
        let id = harness.submit(token(seq, 16, 2));
        for _ in 0..200 {
            harness.step();
            let all_outputs = harness.outputs();
            let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
                .iter()
                .filter_map(|out| match out {
                    Output::ExpandArena {
                        target,
                        donor,
                        units,
                        ..
                    } => Some((*target, *donor, *units)),
                    _ => None,
                })
                .collect();
            seen_outputs = all_outputs.len();
            for (target, _donor, units) in pending {
                ramp_expansions.push((target, units));
                let free = 64u32.saturating_sub(cur_rw + cur_ro);
                let add = units.min(free);
                if add > 0 {
                    if target == rw {
                        cur_rw += add;
                        let (tx, rx) = bounded(1);
                        harness.apply(Message::Resize(rw, cur_rw, tx));
                        harness.run_until(20, |_| !rx.is_empty());
                        cur_rw = rx.try_recv().unwrap_or(cur_rw);
                    } else if target == ro {
                        cur_ro += add;
                        let (tx, rx) = bounded(1);
                        harness.apply(Message::Resize(ro, cur_ro, tx));
                        harness.run_until(20, |_| !rx.is_empty());
                        cur_ro = rx.try_recv().unwrap_or(cur_ro);
                    }
                }
            }
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(12);
    }
    assert_eq!(
        cur_rw + cur_ro,
        64,
        "free pool must be fully mapped after ramp (rw={cur_rw}, ro={cur_ro})"
    );
    assert!(
        !ramp_expansions.is_empty() && ramp_expansions.iter().all(|&(_, u)| u >= 1),
        "free-pool ramp must emit quantum-aligned ExpandArena batches: {ramp_expansions:?}"
    );

    // Steady state (`free_pool == 0`): drain any trailing outputs, then serve 6 more distinct
    // prompts; carry out every `rw -> ro` shift as the update thread does.
    harness.run(20);
    let mut seen_outputs = harness.outputs().len();
    let mut steady_expands = Vec::new();
    for seq in 13u64..=18 {
        let id = harness.submit(token(seq, 16, 2));
        for _ in 0..200 {
            harness.step();
            let all_outputs = harness.outputs();
            let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
                .iter()
                .filter_map(|out| match out {
                    Output::ExpandArena {
                        target,
                        donor,
                        units,
                        ..
                    } => Some((*target, *donor, *units)),
                    _ => None,
                })
                .collect();
            seen_outputs = all_outputs.len();
            for (target, donor, units) in pending {
                steady_expands.push((target, donor, units));
                // The update thread's cross-frontier shift: the donor shrinks its tail first,
                // then the target grows by what it gave.
                let (shrunk, grown, give) = if target == ro && donor == rw {
                    let give = units.min(cur_rw.saturating_sub(1));
                    cur_rw -= give;
                    cur_ro += give;
                    ((rw, cur_rw), (ro, cur_ro), give)
                } else if target == rw && donor == ro {
                    let give = units.min(cur_ro.saturating_sub(1));
                    cur_ro -= give;
                    cur_rw += give;
                    ((ro, cur_ro), (rw, cur_rw), give)
                } else {
                    continue;
                };
                if give > 0 {
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(shrunk.0, shrunk.1, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                    let _ = rx.try_recv();
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(grown.0, grown.1, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                    let _ = rx.try_recv();
                }
            }
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "steady-state req {id:?}: {:?} (rw={cur_rw}, ro={cur_ro}, expansions={steady_expands:?})",
            harness.terminal(id)
        );
        harness.run(12);
    }
    assert_eq!(
        cur_rw + cur_ro,
        64,
        "steady state moves segments across the frontier and maps none beyond the pool: \
         {steady_expands:?}"
    );
}

/// Offloading unheld tail blocks to the host tier via `Message::DemoteUnheld` and immediately
/// bounding the arena via `Message::Bound` must reach the bound via `Request::Resize` (whose
/// pool-side `evict_past` atomically evicts unheld tail blocks and triggers `relist_shrunk`),
/// leave zero kept/aside eviction retries (`asked == evicted` on every `Evict`), and complete with
/// zero refused allocator moves while keeping host-offloaded prefixes loadable afterwards.
#[test]
fn a_bound_after_demote_unheld_reaches_bound_without_kept_retries_or_refused_moves() {
    let mut harness = Deployment::tokens().kv_units(128).build();
    // Populate cached prompts filling the arena tail, then let all requests complete so tail
    // blocks are unheld (`holder_count == 0`).
    for id in 1..=8 {
        let req = harness.submit(token(id, 48, 2));
        harness.settle(200);
        assert!(harness.finished_with(req, FinishReason::MaxTokens));
    }
    let skip_tail = harness.responses().len();
    let tail_req = harness.submit(sharing(10, 10, 48, 2));
    harness.settle(200);
    assert!(harness.finished_with(tail_req, FinishReason::MaxTokens));

    let first_tail_offset = placed(&mut harness, skip_tail)
        .iter()
        .map(|page| page.offset)
        .min()
        .expect("tail prompt placed pages");
    let units = u32::try_from(first_tail_offset / KV_UNIT).unwrap();
    let region = harness.region("kv-0");

    let _host = harness.attach_switch_host("host-tail", 128);
    let copies_start = harness.responses().len();
    let (demote_tx, demote_rx) = bounded(1);
    harness.demote_unheld(region, units, demote_tx);
    harness.run_until(80, |_| !demote_rx.is_empty());
    let demoted = demote_rx.try_recv().expect("DemoteUnheld replied");
    assert!(demoted.blocks > 0);
    let mut copied = 0;
    for (request, completion) in harness.responses().into_iter().skip(copies_start) {
        if let (Request::Store { .. }, Completion::Copy { from, .. }) = (request, completion) {
            for page in from {
                assert!(
                    page.offset >= first_tail_offset,
                    "copied a retained page {page:?}"
                );
                copied += 1;
            }
        }
    }
    assert!(copied > 0 && copied < units);

    let responses_before = harness.responses().len();
    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    harness.run_until(80, |_| !replied.is_empty());
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("bound did not reach {units}: {other:?}"),
    }
    // Drain follow-up `relist_shrunk` listing and any idle ticks to prove zero retry loops remain.
    harness.run(20);

    let after = harness.responses();
    let mut saw_resize = false;
    for (req, comp) in after.iter().skip(responses_before) {
        match (req, comp) {
            (Request::Evict { keys: asked }, Completion::Evicted { keys: evicted }) => {
                assert_eq!(
                    asked.len(),
                    evicted.len(),
                    "every evicted key must succeed without landing in kept/aside: \
                     asked={} evicted={}",
                    asked.len(),
                    evicted.len()
                );
            }
            (Request::SetTarget { .. }, Completion::Resized { .. }) => {
                saw_resize = true;
            }
            _ => {}
        }
    }
    assert!(saw_resize, "expected Resize to reach the bound");
}

/// Detaching a temporary switch-time host region after `DemoteUnheld` + `Bound` must forget
/// detached host-tier keys from the scheduler's `Contexts.tier`:
/// 1. A subsequent arrival matching the detached prefix completes without issuing `Request::Load`
///    and without livelocking on vanished-block re-admissions (`blocks.rs:601`).
/// 2. A later switch attaching a fresh temporary host region actually issues `Request::Store` for
///    recomputed tail blocks instead of skipping them as stale tier hits.
#[test]
fn detach_host_clears_tier_state_without_vanished_livelock_and_allows_second_switch_offload() {
    // Steady-state `host_tier = false` (no permanent host region).
    let mut harness = Deployment::tokens().kv_units(64).build();
    for id in 1..=3 {
        let req = harness.submit(token(id, 48, 2));
        harness.settle(200);
        assert!(harness.finished_with(req, FinishReason::MaxTokens));
    }
    let skip_tail = harness.responses().len();
    let tail_req = harness.submit(sharing(10, 10, 48, 2));
    harness.settle(200);
    assert!(harness.finished_with(tail_req, FinishReason::MaxTokens));

    let first_tail_offset = placed(&mut harness, skip_tail)
        .iter()
        .map(|page| page.offset)
        .min()
        .expect("tail prompt placed pages");
    let units = u32::try_from(first_tail_offset / KV_UNIT).unwrap();
    let region = harness.region("kv-0");

    // Switch 1: attach temporary host region, inspect & offload unheld tail blocks, shrink arena,
    // lift bound, and detach the temporary host region.
    let _host1 = harness.attach_switch_host("switch-host-1", 64);
    let (inspect_tx, inspect_rx) = bounded(1);
    harness.apply(Message::InspectTail(region, units, inspect_tx));
    harness.run_until(40, |_| !inspect_rx.is_empty());
    let tail1 = inspect_rx.try_recv().expect("switch 1 InspectTail replied");
    assert!(
        tail1.past_unowned > 0,
        "the first switch must contain unheld pages: {tail1:?}"
    );
    let (demote_tx, demote_rx) = bounded(1);
    harness.demote_unheld(region, units, demote_tx);
    harness.run_until(80, |_| !demote_rx.is_empty());
    let demoted1 = demote_rx.try_recv().expect("switch 1 DemoteUnheld replied");
    assert!(
        demoted1.blocks > 0,
        "switch 1 must offload at least one tail block"
    );

    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    harness.run_until(80, |_| !replied.is_empty());
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("switch 1 bound failed: {other:?}"),
    }
    harness.apply(Message::LiftBound(Some(region)));
    harness.run(10);
    assert!(harness.detach_host_region("switch-host-1"));
    harness.resize("kv-0", 64);

    // Post-detach arrival matching the exact formerly-offloaded prompt must finish cleanly without
    // issuing any `Request::Load` against the detached host tier or looping on vanished pins.
    let taken_after_detach = harness.taken().len();
    let skip_repeat = harness.responses().len();
    let repeat_req = harness.submit(sharing(11, 10, 48, 2));
    harness.settle(200);
    assert!(
        harness.finished_with(repeat_req, FinishReason::MaxTokens),
        "post-detach request hitting formerly-offloaded prefix must not livelock"
    );
    let post_detach_loads: Vec<_> = harness
        .taken()
        .into_iter()
        .skip(taken_after_detach)
        .filter(|req| matches!(req, Request::Load { .. }))
        .collect();
    assert!(
        post_detach_loads.is_empty(),
        "detached host tier must not receive Request::Load: {post_detach_loads:?}"
    );

    // Switch 2: attach a fresh temporary host region and offload the recomputed tail blocks again.
    // Compute `units2` from where `repeat_req`'s recomputed blocks actually landed (which may be a
    // lower offset than Switch 1's `units`). Because `DetachHost` cleared `Contexts.tier`,
    // `DemoteUnheld` must actually submit `Request::Store` instead of treating the blocks as
    // already stored.
    let repeat_offset = placed(&mut harness, skip_repeat)
        .iter()
        .map(|page| page.offset)
        .min()
        .expect("repeat_req placed recomputed tail pages");
    let units2 = u32::try_from(repeat_offset / KV_UNIT).unwrap();
    let taken_before_switch2 = harness.taken().len();
    let _host2 = harness.attach_switch_host("switch-host-2", 64);
    let (demote2_tx, demote2_rx) = bounded(1);
    harness.demote_unheld(region, units2, demote2_tx);
    harness.run_until(80, |_| !demote2_rx.is_empty());
    let demoted2 = demote2_rx
        .try_recv()
        .expect("switch 2 DemoteUnheld replied");
    let switch2_stores = harness
        .taken()
        .into_iter()
        .skip(taken_before_switch2)
        .filter(|req| matches!(req, Request::Store { .. }))
        .count();
    assert!(
        demoted2.blocks > 0 && switch2_stores > 0,
        "switch 2 must store recomputed tail blocks into fresh host region: \
         demoted2={demoted2:?} stores={switch2_stores}"
    );
    assert!(harness.detach_host_region("switch-host-2"));
}

/// The mapped units of a dual pair `[rw, ro]` sharing a fully mapped pool, and the shifts carried
/// out between them in each direction.
struct Frontier {
    rw: u8,
    ro: u8,
    rw_mapped: u32,
    ro_mapped: u32,
    rw_to_ro: usize,
    ro_to_rw: usize,
    seen: usize,
}

impl Frontier {
    /// Carries out every `Output::ExpandArena` emitted since the last call as the update thread
    /// does once the pool is fully mapped: the donor shrinks its tail (`Message::Resize`, which
    /// evicts the unheld blocks there), then the target grows by what the donor gave.
    fn shift(&mut self, harness: &mut Harness) {
        let pending: Vec<(u8, u8, u32)> = harness.outputs()[self.seen..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    ..
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        self.seen = harness.outputs().len();
        for (target, donor, units) in pending {
            let (donor_units, target_units) = if target == self.ro && donor == self.rw {
                self.rw_to_ro += 1;
                (&mut self.rw_mapped, &mut self.ro_mapped)
            } else if target == self.rw && donor == self.ro {
                self.ro_to_rw += 1;
                (&mut self.ro_mapped, &mut self.rw_mapped)
            } else {
                continue;
            };
            let give = units.min(donor_units.saturating_sub(1));
            *donor_units -= give;
            *target_units += give;
            let (donor_now, target_now) = (*donor_units, *target_units);
            for (region, units) in [(donor, donor_now), (target, target_now)] {
                let (tx, rx) = bounded(1);
                harness.apply(Message::Resize(region, units, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let _ = rx.try_recv();
            }
        }
    }

    /// Steps `harness` until `ids` all ended, at most `steps` steps, carrying out the shifts the
    /// scheduler asks for after each step.
    fn serve(&mut self, harness: &mut Harness, ids: &[RequestId], steps: u64) {
        for _ in 0..steps {
            harness.step();
            self.shift(harness);
            if ids.iter().all(|&id| harness.terminal(id).is_some()) && harness.held() == 0 {
                break;
            }
        }
    }
}

/// When `free_pool == 0` and `ro` is full of unheld cached blocks, a burst of concurrent publishes
/// into `ro` may take `rw`'s surplus (`Output::ExpandArena { target: ro, donor: rw }`) and a
/// request short in `rw` gets segments back (`Output::ExpandArena { target: rw, donor: ro }`), both
/// carried out by the test as the update thread does: the cached blocks no request holds give way
/// to the running requests, and every burst request finishes rather than ending at the cache's
/// capacity.
#[test]
fn dual_arena_immutable_publish_takes_rw_surplus_without_starving_running_requests() {
    let pool_units = 64u32;
    let mut harness = Deployment::tokens()
        .kv_units(32)
        .dual_arena(32)
        .kv_limit(pool_units)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units, 1));
    let mut frontier = Frontier {
        rw,
        ro,
        rw_mapped: 32,
        ro_mapped: 32,
        rw_to_ro: 0,
        ro_to_rw: 0,
        seen: harness.outputs().len(),
    };

    // Fill `ro` completely with unheld cached blocks via distinct sequential prompts.
    for seq in 1u64..=10 {
        let id = harness.submit(token(seq, 16, 4));
        frontier.serve(&mut harness, &[id], 200);
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "fill req {id:?}: {:?}",
            harness.terminal(id)
        );
        harness.run(12);
        frontier.shift(&mut harness);
    }

    // Burst concurrent distinct prompts so publishes into the full `ro` ask for room while the
    // burst's requests decode in `rw`.
    let burst: Vec<_> = (20u64..=27)
        .map(|seq| harness.submit(token(seq, 16, 8)))
        .collect();
    frontier.serve(&mut harness, &burst, 600);
    for &id in &burst {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "burst req {id:?}: {:?} (rw={}, ro={}, rw->ro shifts={}, ro->rw shifts={})",
            harness.terminal(id),
            frontier.rw_mapped,
            frontier.ro_mapped,
            frontier.rw_to_ro,
            frontier.ro_to_rw
        );
    }
    assert_eq!(
        frontier.rw_mapped + frontier.ro_mapped,
        pool_units,
        "the shifts map no segment beyond the pool"
    );
}

/// A running request's published blocks that left its sliding window are cached blocks no
/// request holds, though the request that published them still runs. The read-only half gives
/// its tail to the writable half as the update thread shrinks a donor: it asks the tail's state
/// (`Message::InspectTail`) and resizes the half down to the units no running request's page
/// reaches past (`Message::Resize`). That tail state does not count the request's unheld blocks
/// as its pages, the resize evicts them, and the request decodes on to its last token with the
/// blocks of its window kept.
#[test]
fn a_running_request_s_blocks_past_its_window_leave_the_read_only_tail_to_a_shrink() {
    // The window spans two blocks; the request holds the published blocks that overlap it, at
    // most one block more.
    const WINDOW: usize = 2 * BLOCK as usize;
    const HELD: usize = WINDOW / BLOCK as usize + 1;
    // Each block is one page of one unit; the read-only half holds eight blocks, so the request
    // fills it and then recycles it, its least recently used unheld blocks first.
    const RO_UNITS: u32 = 8;
    const TARGET_UNITS: u32 = RO_UNITS / 2;
    const TOKENS: usize = 120;
    let mut harness = Deployment::tokens()
        .cache(&[(ContextDecl::windowed(WINDOW), BLOCK)])
        .kv_units(16)
        .dual_arena(RO_UNITS)
        .kv_limit(16 + RO_UNITS)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 16 + RO_UNITS, 1));

    let id = harness.submit(token(1, 8, TOKENS));
    let mut seen_outputs = harness.outputs().len();
    let mut shrunk = None;
    for _ in 0..2000 {
        harness.step();
        // The writable half gives the read-only half no segment, as when running requests pin
        // its tail: the update thread cancels every such expansion with the donor pinned, and
        // the read-only half recycles its own cached blocks.
        let flights: Vec<_> = harness.outputs()[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target, flight_id, ..
                } if *target == ro => Some(*flight_id),
                _ => None,
            })
            .collect();
        seen_outputs = harness.outputs().len();
        for flight_id in flights {
            harness.apply(Message::CancelExpand {
                target: ro,
                flight_id,
                free_units: None,
                donor_pinned: true,
            });
        }
        if harness.terminal(id).is_some() {
            break;
        }
        if shrunk.is_some() {
            continue;
        }

        // The pages of the request's latest publishes, those its window may still hold, each
        // the destination of a publish's move from the writable half.
        let published: Vec<u64> = harness
            .pool
            .completions()
            .iter()
            .filter_map(|(_, _, completion)| match completion {
                Completion::Move {
                    page,
                    to: Location::Page(dst),
                    ..
                } if page.arena == u32::from(rw) && dst.arena == u32::from(ro) => {
                    Some(dst.offset + dst.bytes)
                }
                _ => None,
            })
            .collect();
        let held_reach = published.iter().rev().take(HELD).max().copied();
        let recycled = published.len() > RO_UNITS as usize + HELD;
        if !recycled || held_reach.is_none_or(|reach| reach > u64::from(TARGET_UNITS) * KV_UNIT) {
            continue;
        }

        // Every block past the target is one the request published and no longer holds.
        let (inspect_tx, inspect_rx) = bounded(1);
        harness.apply(Message::InspectTail(ro, TARGET_UNITS, inspect_tx));
        harness.run_until(20, |_| !inspect_rx.is_empty());
        let tail = inspect_rx.try_recv().expect("InspectTail replied");
        assert!(
            tail.running_reach <= TARGET_UNITS,
            "blocks the running request no longer holds count as its pages: {tail:?}"
        );
        let (resize_tx, resize_rx) = bounded(1);
        harness.apply(Message::Resize(ro, TARGET_UNITS, resize_tx));
        harness.run_until(20, |_| !resize_rx.is_empty());
        let reached = resize_rx.try_recv().expect("Resize replied");
        // The segments the read-only half gave up move to the writable half.
        let (grow_tx, grow_rx) = bounded(1);
        harness.apply(Message::Resize(rw, 16 + RO_UNITS - reached, grow_tx));
        harness.run_until(20, |_| !grow_rx.is_empty());
        let _ = grow_rx.try_recv();
        shrunk = Some(reached);
    }

    let reached = shrunk.expect("the request recycled the read-only half below the target");
    assert!(
        reached <= TARGET_UNITS,
        "the read-only half kept unheld blocks past the target: {reached}"
    );
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "{:?}\n{}",
        harness.terminal(id),
        harness.summary()
    );
    assert_eq!(harness.tokens(id).len(), TOKENS);
    assert_eq!(harness.failure(), None);
}

/// When `rw` hits a shortage and `ExpandArena { target: rw, donor: ro }` returns unchanged
/// capacity (simulating a donor tail pinned by running requests), the verified `DualExpandPolicy`
/// marks `ro` pinned deterministically without wall-clock timers, falls back to preemption, and
/// completes every request without livelock.
#[test]
fn dual_arena_pinned_donor_waits_for_donor_freed_without_livelock() {
    let mut harness = Deployment::tokens()
        .kv_units(4)
        .dual_arena(32)
        .kv_limit(36)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 36, 1));

    let mut seen_outputs = harness.outputs().len();
    let mut answer_pinned_expand = |harness: &mut Harness| -> usize {
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8)> = all_outputs[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena { target, donor, .. } => Some((*target, *donor)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        let mut attempts = 0usize;
        for (target, donor) in pending {
            if target == rw && donor == ro {
                attempts += 1;
                // Simulate `epoch::expand_arena` finding `freed_segs == 0` (donor tail pinned by
                // running requests) and replying with unchanged `Resize(rw, 4)`.
                let (tx, rx) = bounded(1);
                harness.apply(Message::Resize(rw, 4, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let _ = rx.try_recv();
            }
        }
        attempts
    };

    // Populate `ro` with unheld cached blocks first so `ro` has prefix-cache pressure.
    for seq in 1u64..=6 {
        let id = harness.submit(token(seq, 12, 2));
        for _ in 0..200 {
            harness.step();
            let _ = answer_pinned_expand(&mut harness);
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(12);
    }

    // Submit 8 concurrent requests whose live pages exceed `rw = 4` simultaneously (zero clock
    // advance required: deterministic event-driven backoff via `DualExpandPolicy`).
    let mut rw_expand_attempts = 0usize;
    let ids: Vec<_> = (10u64..=17)
        .map(|seq| harness.submit(token(seq, 12, 8)))
        .collect();

    let mut total_steps = 0usize;
    for _ in 0..1200 {
        total_steps += 1;
        harness.step();
        rw_expand_attempts += answer_pinned_expand(&mut harness);
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "pinned-donor req {id:?} must finish via preemption without livelock: {:?} (attempts={rw_expand_attempts}, steps={total_steps})\n{}",
            harness.terminal(id),
            harness.summary()
        );
    }
    assert!(
        (1..=24).contains(&rw_expand_attempts) && rw_expand_attempts * 4 < total_steps,
        "expected bounded event-driven ExpandArena attempts without per-step spin \
         (attempts={rw_expand_attempts}, steps={total_steps})"
    );
}

/// While a dual-arena deployment is draining (`Message::Drain`, including rolling-wave lending
/// drains during a cross-layout switch), the scheduler must never emit `Output::ExpandArena` even
/// when unmapped free-pool segments exist or running requests are decoding and publishing blocks.
#[test]
fn dual_arena_drain_suppresses_expand_arena() {
    let mut harness = Deployment::tokens()
        .kv_units(8)
        .dual_arena(8)
        .kv_limit(64)
        .build();
    let rw = harness.region("kv-0");
    harness.apply(Message::PoolCapacity(rw, 64, 1));

    let req1 = harness.submit(token(1, 16, 12));
    let req2 = harness.submit(token(2, 16, 12));
    harness.run_until(50, |h| {
        !h.tokens(req1).is_empty() && !h.tokens(req2).is_empty()
    });

    // Begin draining with shrink while `free_pool = 48` units remain unmapped: active decode steps
    // and publish moves must emit strictly zero `Output::ExpandArena`.
    let drain_start = harness.outputs().len();
    let drain_done = harness.drain_to(harness.now() + Duration::from_secs(10), true);
    harness.run_until(400, |_| !drain_done.is_empty());
    assert!(
        drain_done.try_recv().is_ok(),
        "dual-arena drain did not complete"
    );

    let expands_during_drain: Vec<_> = harness.outputs()[drain_start..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { .. }))
        .collect();
    assert!(
        expands_during_drain.is_empty(),
        "draining dual-arena scheduler must emit zero ExpandArena requests, got: {expands_during_drain:?}"
    );
}

/// Under `ExpandSingleSession`:
/// 1. While both halves of the dual-arena pair are shared (`RegionSessions(ro, 2)` and
///    `RegionSessions(rw, 2)`), the scheduler emits strictly zero `Output::ExpandArena` (`free == 0`).
/// 2. While `ro` is shared (`RegionSessions(ro, 2)`) and `rw` is epoch-private (`RegionSessions(rw, 1)`)
///    with `rw_mapped < pool_ceiling_units`, the scheduler may emit one non-spinning epoch-private
///    quota `ExpandArena` for `rw` (never touching shared `ro`), and once settled by `CancelExpand`
///    emits zero further expansions until sessions change.
/// 3. As soon as `RegionSessions(ro, 1)` restores exclusive ownership, `rw` pressure resumes
///    emitting cross-frontier `ExpandArena { target: rw, donor: ro }`.
#[test]
fn dual_arena_shared_session_blocks_cross_frontier_shift() {
    let mut harness = Deployment::tokens()
        .kv_units(4)
        .dual_arena(32)
        .kv_limit(36)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 36, 1));
    harness.apply(Message::RegionSessions(rw, 2, 1));
    harness.apply(Message::RegionSessions(ro, 2, 1));

    // 1. Both halves shared: pressure `rw` with concurrent prompts; every request finishes cleanly
    // (via preemption) with strictly zero `ExpandArena` emitted.
    let shared_start = harness.outputs().len();
    let wave1: Vec<_> = (1u64..=4)
        .map(|seq| harness.submit(token(seq, 12, 4)))
        .collect();
    harness.settle(600);
    for &id in &wave1 {
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
    }
    let expands_while_shared: Vec<_> = harness.outputs()[shared_start..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { .. }))
        .collect();
    assert!(
        expands_while_shared.is_empty(),
        "fully shared dual-arena session must emit zero ExpandArena, got: {expands_while_shared:?}"
    );

    // 2. Shared `ro` + epoch-private `rw` (`rw_mapped = 4 < pool_ceiling_units = 36`): `rw` may
    // emit a single non-spinning quota-backed `ExpandArena`, and once settled via `CancelExpand`
    // emits no further expansions while `ro` stays shared.
    harness.apply(Message::RegionSessions(rw, 1, 2));
    let private_start = harness.outputs().len();
    let wave_private: Vec<_> = (5u64..=8)
        .map(|seq| harness.submit(token(seq, 12, 4)))
        .collect();
    let mut private_flight = None;
    for _ in 0..400 {
        harness.step();
        if let Some(flight_id) = harness.outputs()[private_start..]
            .iter()
            .find_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    flight_id,
                    ..
                } if *target == rw && *donor == ro => Some(*flight_id),
                _ => None,
            })
        {
            private_flight = Some(flight_id);
            break;
        }
        if wave_private
            .iter()
            .all(|&id| harness.terminal(id).is_some())
        {
            break;
        }
    }
    let private_flight = private_flight
        .expect("epoch-private rw under shared ro must emit one quota-backed ExpandArena");
    harness.apply(Message::CancelExpand {
        target: rw,
        flight_id: private_flight,
        free_units: Some((0, 2)),
        donor_pinned: false,
    });
    let after_exhaust = harness.outputs().len();
    harness.settle(600);
    for &id in &wave_private {
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
    }
    let expands_after_exhaust: Vec<_> = harness.outputs()[after_exhaust..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { .. }))
        .collect();
    assert!(
        expands_after_exhaust.is_empty(),
        "exhausted private rw under shared ro must not spin ExpandArena, got: {expands_after_exhaust:?}"
    );

    // 3. Once exclusive ownership returns (`RegionSessions(ro, 1)`), `rw` pressure emits a
    // cross-frontier `ExpandArena { target: rw, donor: ro }`.
    harness.apply(Message::RegionSessions(ro, 1, 2));
    let sole_start = harness.outputs().len();
    let wave2: Vec<_> = (10u64..=15)
        .map(|seq| harness.submit(token(seq, 12, 4)))
        .collect();
    let mut saw_shift = false;
    for _ in 0..400 {
        harness.step();
        if harness.outputs()[sole_start..].iter().any(|out| {
            matches!(
                out,
                Output::ExpandArena { target, donor, .. } if *target == rw && *donor == ro
            )
        }) {
            saw_shift = true;
            break;
        }
        if wave2.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }
    assert!(
        saw_shift,
        "after RegionSessions(ro, 1), rw pressure must resume emitting cross-frontier ExpandArena"
    );
}

/// In dual-arena mode (`[kv_rw, kv_ro]`), offloading unheld tail blocks via `DemoteUnheld`
/// (`Input::Demote`) and issuing a non-preempting `Message::Bound` on `kv_ro` must evict the
/// offloaded unheld tail blocks, evict below-bound LRU room in `kv_ro` via `refill_immutable`,
/// compact live held tail pages below the bound via `evacuate_tail`, and reach `Bounded::Reached`
/// while active decode continues uninterrupted in `kv_rw` with zero preemptions and zero
/// `ExpandArena { target: ro, .. }` requests, while preserving host-tier reload of demoted blocks.
#[test]
fn dual_arena_ro_bound_compacts_live_tail_with_demote_unheld_without_stalling_rw_decode() {
    let mut harness = Deployment::tokens()
        .kv_units(32)
        .dual_arena(48)
        .kv_limit(80)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 80, 1));

    // Fill offsets `0..32` of `kv_ro` with four unheld completed prompts (4 * 8 = 32 blocks), then
    // place `live_prefix_req` (8 blocks) at `32..40` and `unheld_tail_req` (8 blocks) at `40..48`
    // so both tail prompts sit strictly past `kept_units = 32` without wrap-around.
    for id in 1u64..=4 {
        let req = harness.submit(token(id, 32, 2));
        harness.settle(200);
        assert!(harness.finished_with(req, FinishReason::MaxTokens));
    }
    let live_prefix_req = harness.submit(sharing(20, 20, 32, 2));
    harness.settle(200);
    assert!(harness.finished_with(live_prefix_req, FinishReason::MaxTokens));

    // A completed request may still have outstanding immutable publish
    // moves. Wait for the tail block addresses before starting the reader.
    let unheld_tail_req = harness.submit(sharing(30, 30, 32, 2));
    harness.settle(200);
    assert!(harness.finished_with(unheld_tail_req, FinishReason::MaxTokens));
    harness.run_until(200, |harness| {
        harness
            .pool
            .completions()
            .iter()
            .filter(|(_, _, completion)| {
                matches!(completion, Completion::Move {
                page, to: storage::runtime::Location::Page(dst), ..
            } if page.arena == u32::from(rw) && dst.arena == u32::from(ro))
            })
            .count()
            == 48
    });

    // Start a long-running decode request pinned to `live_prefix_req`'s published blocks in `kv_ro`
    // so live held pages sit past `kept_units` while it decodes in `kv_rw`. With `32` prompt
    // tokens (8 blocks) + `88` completion tokens (22 blocks) = 30 blocks <= `kept_units` (32), it
    // remains running through `DemoteUnheld` and compaction even under heavy CI load and finishes
    // completely inside the shrunk `kv_ro`.
    let active = harness.submit(sharing(40, 20, 32, 88));
    // Run a few steps so `active` maps the tail prefix in `kv_ro` and begins decoding in `kv_rw`.
    harness.run(4);
    assert!(
        harness.terminal(active).is_none(),
        "active decode request must still be running when kv_ro bound begins"
    );

    // Attach temporary switch host tier (steady-state `host_tier = false`), inspect authoritative
    // unheld tail occupancy on the scheduler, then offload and demote unheld tail blocks via
    // `DemoteUnheld`.
    let _switch_host = harness.attach_switch_host("switch-host-ro", 256);
    let kept_units = 32u32;
    let (inspect_tx, inspect_rx) = bounded(1);
    harness.apply(Message::InspectTail(ro, kept_units, inspect_tx));
    harness.run_until(40, |_| !inspect_rx.is_empty());
    let tail = inspect_rx.try_recv().expect("InspectTail replied");
    assert!(
        tail.past_unowned > 0,
        "expected unheld cached blocks in kv_ro tail past {kept_units} units: {tail:?}"
    );

    let taken_before_demote = harness.taken().len();
    let (demote_tx, demote_rx) = bounded(1);
    harness.demote_unheld(ro, kept_units, demote_tx);
    harness.run_until(80, |_| !demote_rx.is_empty());
    let demoted = demote_rx.try_recv().expect("DemoteUnheld replied");
    assert!(
        demoted.blocks > 0,
        "DemoteUnheld must offload unheld kv_ro tail blocks"
    );
    // Let the pool drain the `Request::Evict` batch written on `Lane::Cold` by `flush_evicts()`
    // when `DemoteUnheld` completes.
    harness.run_until(40, |harness| {
        harness
            .taken()
            .into_iter()
            .skip(taken_before_demote)
            .any(|r| matches!(r, Request::Evict { .. }))
    });
    let demote_reqs: Vec<_> = harness
        .taken()
        .into_iter()
        .skip(taken_before_demote)
        .collect();
    assert!(
        demote_reqs
            .iter()
            .any(|r| matches!(r, Request::Store { .. })),
        "DemoteUnheld must submit Request::Store to host tier"
    );
    assert!(
        demote_reqs
            .iter()
            .any(|r| matches!(r, Request::Evict { .. })),
        "DemoteUnheld (Input::Demote) must evict stored unheld tail blocks from device"
    );

    // Issue a non-preempting bound on `kv_ro` while `active` continues decoding in `kv_rw`.
    let taken_before_bound = harness.taken().len();
    let outputs_before_bound = harness.outputs().len();
    let active_batches_before_bound = harness.batches_of(active).len();
    let (bound_tx, bound_rx) = bounded(1);
    harness.apply(Message::Bound(
        ro,
        kept_units,
        Some(harness.now() + Duration::from_secs(600)),
        engine::scheduler::BoundMode::Wait,
        bound_tx,
    ));
    harness.run_until(120, |_| !bound_rx.is_empty());
    match bound_rx.try_recv() {
        Ok(Bounded::Reached(reached)) => {
            assert!(
                reached <= kept_units,
                "kv_ro bound reached {reached} > {kept_units}"
            );
        }
        other => panic!(
            "kv_ro bound must compact and reach {kept_units} while active decodes: {other:?}"
        ),
    }
    assert!(
        harness
            .taken()
            .into_iter()
            .skip(taken_before_bound)
            .any(|req| matches!(req, Request::Moved { .. })),
        "kv_ro bound must relocate live held tail pages below {kept_units} via BufferPool Move"
    );
    assert!(
        harness.terminal(active).is_none(),
        "kv_ro bound must reach {kept_units} while active decode request is still running"
    );
    // `refill_immutable` must never try to expand `ro` while `ro` is actively shrinking.
    let bad_ro_expands: Vec<_> = harness.outputs()[outputs_before_bound..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { target, .. } if *target == ro))
        .collect();
    assert!(
        bad_ro_expands.is_empty(),
        "bounded shrinking kv_ro must emit zero ExpandArena requests, got: {bad_ro_expands:?}"
    );
    let active_batches_during_bound = &harness.batches_of(active)[active_batches_before_bound..];
    assert!(
        !active_batches_during_bound.is_empty(),
        "active decode in kv_rw must continue stepping during kv_ro bound"
    );
    assert!(
        active_batches_during_bound
            .iter()
            .all(|batch| batch.function == "decode"),
        "active decode in kv_rw must suffer zero preemptions/re-prefills during kv_ro bound"
    );
    let preempted: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.preempted_requests)
        .sum();
    assert_eq!(
        preempted, 0,
        "scheduler reports must record zero preemptions during kv_ro bound"
    );

    // Let `active` finish cleanly, then verify a repeat arrival matching `unheld_tail_req` reloads
    // from host tier cleanly.
    harness.settle(300);
    assert!(harness.finished_with(active, FinishReason::MaxTokens));

    harness.apply(Message::LiftBound(Some(ro)));
    harness.resize("kv-0-ro", 48);
    let taken_before_reload = harness.taken().len();
    let reload_req = harness.submit(sharing(50, 30, 32, 2));
    harness.settle(200);
    assert!(harness.finished_with(reload_req, FinishReason::MaxTokens));
    assert!(
        harness
            .taken()
            .into_iter()
            .skip(taken_before_reload)
            .any(|req| matches!(req, Request::Load { .. })),
        "demoted unheld tail block must remain loadable from host tier"
    );
}

/// In steady-state dual-arena mode (`free_pool == 0`), when `kv_ro` fills with pinned blocks of
/// active requests and `kv_rw` holds spare segments, `RwToRo` shifts expand `kv_ro` past the
/// historical `2 * low_watermark + batch` wall down to the compact `rw_keep` floor without
/// triggering `RoToRw` ping-pong, and all concurrent requests complete cleanly.
#[test]
fn dual_arena_steady_state_rw_to_ro_expands_without_ping_pong() {
    let pool_units = 128u32;
    let mut rw_mapped = 104u32;
    let mut ro_mapped = 24u32;
    let mut harness = Deployment::tokens()
        .batch(8, 16)
        .chunk(16)
        .kv_units(rw_mapped)
        .dual_arena(ro_mapped)
        .kv_limit(pool_units)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units, 1));

    // Submit 8 concurrent decode-heavy requests (each prefills 3 blocks and decodes 8 more blocks,
    // pinning ~88 blocks in `kv_ro` while holding only active decode tails in `kv_rw` — expanding
    // `kv_ro` well past initial `ro_mapped = 24` and past the historical `rw_high` wall).
    let ids: Vec<_> = (1u64..=8)
        .map(|seq| harness.submit(token(seq, 12, 32)))
        .collect();

    let mut seen_outputs = harness.outputs().len();
    let mut rw_to_ro_shifts = 0usize;
    let mut ro_to_rw_shifts = 0usize;
    let mut trace = Vec::new();
    for _ in 0..800 {
        harness.step();
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    ..
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        for (target, donor, units) in pending {
            trace.push((target, donor, units, rw_mapped, ro_mapped));
            if target == ro && donor == rw {
                let shift = units.min(rw_mapped.saturating_sub(1));
                rw_to_ro_shifts += 1;
                rw_mapped -= shift;
                ro_mapped += shift;
                let (tx_rw, rx_rw) = bounded(1);
                harness.apply(Message::Resize(rw, rw_mapped, tx_rw));
                let (tx_ro, rx_ro) = bounded(1);
                harness.apply(Message::Resize(ro, ro_mapped, tx_ro));
                harness.run_until(20, |_| !rx_rw.is_empty() && !rx_ro.is_empty());
                let _ = rx_rw.try_recv();
                let _ = rx_ro.try_recv();
            } else if target == rw && donor == ro {
                ro_to_rw_shifts += 1;
                let (tx_rw, rx_rw) = bounded(1);
                harness.apply(Message::Resize(rw, rw_mapped, tx_rw));
                harness.run_until(20, |_| !rx_rw.is_empty());
                let _ = rx_rw.try_recv();
            }
        }
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "steady-state dual-arena request {id:?} must finish cleanly: {:?}",
            harness.terminal(id)
        );
    }
    assert!(
        rw_to_ro_shifts > 0 && ro_mapped > 24,
        "expected kv_ro to expand from spare kv_rw segments (shifts={rw_to_ro_shifts}, ro_mapped={ro_mapped}, trace={trace:?})"
    );
    assert_eq!(
        ro_to_rw_shifts, 0,
        "steady-state RwToRo expansion must not trigger RoToRw ping-pong while kv_rw stays above headroom; trace={trace:?}"
    );
}

/// In dual-arena mode (`[kv_rw, kv_ro]`) with a host tier, concurrent requests whose host-cached
/// prefixes exceed total device capacity must relocate reloaded blocks into `kv_ro` (and reclaim
/// unheld blocks if `kv_ro` shrinks to its donor floor) so every request finishes cleanly without
/// spinning on `kv_rw` shortage.
#[test]
fn dual_arena_host_hits_beyond_device_cache_finish_without_starvation() {
    let pool_units = 48u32;
    let mut rw_mapped = 16u32;
    let mut ro_mapped = 32u32;
    let mut harness = Deployment::tokens()
        .batch(8, 16)
        .chunk(16)
        .kv_units(rw_mapped)
        .dual_arena(ro_mapped)
        .kv_limit(pool_units)
        .host(256)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units, 1));

    let mut seen_outputs = harness.outputs().len();
    let answer_expands = |harness: &mut Harness,
                          rw_mapped: &mut u32,
                          ro_mapped: &mut u32,
                          seen: &mut usize| {
        let all = harness.outputs();
        let pending: Vec<(u8, u8, u32)> = all[*seen..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    ..
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        *seen = all.len();
        for (target, donor, units) in pending {
            // Mirror `epoch::expand_arena`: shrink `donor` via a non-preempting `Bound` first
            // so any live pages past the target boundary are evacuated/reclaimed before
            // shifting freed segments to `target` via `Resize`.
            let (donor_cur, target_cur) = if target == rw && donor == ro {
                (*ro_mapped, *rw_mapped)
            } else if target == ro && donor == rw {
                (*rw_mapped, *ro_mapped)
            } else {
                continue;
            };
            let want_shift = units.min(donor_cur.saturating_sub(1));
            let target_bound = donor_cur.saturating_sub(want_shift);
            let (bound_tx, bound_rx) = bounded(1);
            harness.apply(Message::Bound(
                donor,
                target_bound,
                Some(harness.now() + Duration::from_secs(60)),
                engine::scheduler::BoundMode::Wait,
                bound_tx,
            ));
            for _ in 0..400 {
                if !bound_rx.is_empty() {
                    break;
                }
                harness.step();
            }
            let reached = match bound_rx.try_recv() {
                Ok(Bounded::Reached(u)) => u,
                _ => donor_cur,
            };
            // `Message::Bound` already shrunk `donor` in the pool to `reached`.
            harness.apply(Message::LiftBound(Some(donor)));
            let freed = donor_cur.saturating_sub(reached);
            let (new_donor, new_target) = (donor_cur - freed, target_cur + freed);
            if target == rw {
                *ro_mapped = new_donor;
                *rw_mapped = new_target;
            } else {
                *rw_mapped = new_donor;
                *ro_mapped = new_target;
            }
            let (tx_t, rx_t) = bounded(1);
            harness.apply(Message::Resize(target, new_target, tx_t));
            for _ in 0..400 {
                if !rx_t.is_empty() {
                    break;
                }
                harness.step();
            }
            let got_t = rx_t.try_recv();
            assert!(
                got_t.is_ok(),
                "target resize failed ({got_t:?}): target={target} donor={donor} units={units} cur_d={donor_cur} cur_t={target_cur} reached={reached} freed={freed} new_d={new_donor} new_t={new_target}\nsummary:\n{}",
                harness.summary()
            );
        }
    };

    // Populate 4 distinct prompts (16 blocks = 64 tokens each => 64 blocks > 48 total device units)
    // sequentially so all 64 blocks are stored in the host tier.
    for seq in 1u64..=4 {
        let id = harness.submit(sharing(seq, seq, 64, 1));
        for _ in 0..400 {
            harness.step();
            answer_expands(
                &mut harness,
                &mut rw_mapped,
                &mut ro_mapped,
                &mut seen_outputs,
            );
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(20);
    }

    // Flush the device cache so every subsequent hit must load from the host tier.
    flush(&mut harness);
    harness.run(10);

    let taken_before = harness.taken().len();
    let concurrent: Vec<_> = (1u64..=4)
        .map(|seq| harness.submit(sharing(10 + seq, seq, 64, 4)))
        .collect();
    for _ in 0..2000 {
        harness.step();
        answer_expands(
            &mut harness,
            &mut rw_mapped,
            &mut ro_mapped,
            &mut seen_outputs,
        );
        if concurrent.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }
    for &id in &concurrent {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "dual-arena host-hit request {id:?} must finish without livelock: {:?}",
            harness.terminal(id)
        );
    }
    let taken_after: Vec<_> = harness.taken().into_iter().skip(taken_before).collect();
    assert!(
        taken_after
            .iter()
            .any(|req| matches!(req, Request::Load { .. })),
        "expected concurrent requests after flush to load prefixes from host tier"
    );
    assert!(
        taken_after
            .iter()
            .any(|req| matches!(req, Request::Moved { ok: true, .. })),
        "expected host-loaded prefix blocks in dual-arena mode to relocate into kv_ro via Move"
    );
}

/// When `kv_ro` sits at its 1-segment donor floor (`ro_size == ro_part`, `free_pool == 0`) and
/// cannot accept or donate segments while unheld published blocks remain in `kv_rw`, shortage
/// relief and page reserve must reclaim those unheld blocks from `kv_rw` instead of spinning
/// forever while treating the class as purely immutable.
#[test]
fn dual_arena_rw_shortage_reclaims_unheld_blocks_stuck_in_rw_when_ro_at_floor() {
    let mut harness = Deployment::tokens()
        .batch(4, 16)
        .chunk(16)
        .kv_units(15)
        .dual_arena(1)
        .kv_limit(16)
        .build();
    let rw = harness.region("kv-0");
    harness.apply(Message::PoolCapacity(rw, 16, 1));

    // Publish 12 blocks (48 tokens): at most 1 block fits in `kv_ro = 1`, leaving the remaining
    // unheld published blocks stuck in `kv_rw`.
    let seed = harness.submit(sharing(1, 1, 48, 1));
    harness.settle(400);
    assert!(
        harness.finished_with(seed, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );

    // Submit a non-caching request needing 13 blocks in `kv_rw` while `kv_ro` stays pinned at its
    // 1-unit floor (`free_pool == 0`). Without reclaiming unheld published blocks stuck in
    // `kv_rw`, this request livelocks on `kv_rw` shortage.
    let taken_before = harness.taken().len();
    let mut req = sharing(2, 2, 48, 4);
    req.cache.write = false;
    let id = harness.submit(req);
    harness.settle(600);
    assert_eq!(harness.failure(), None);
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "request must finish by reclaiming unheld published blocks stuck in kv_rw: {:?}",
        harness.terminal(id)
    );
    assert!(
        harness
            .taken()
            .into_iter()
            .skip(taken_before)
            .any(|r| matches!(r, Request::Evict { .. })),
        "expected kv_rw shortage to evict unheld published blocks stuck in kv_rw when kv_ro is at floor"
    );
}

/// Regression test for W-2 (cross-representation import dedup probe + shortage reclamation of
/// unheld `imported_sources`):
/// 1. When a tight `kv_rw` holds unheld (`refs == 1`) `imported_sources` blocks from an earlier
///    cross-layout import while the lender session is still open, a subsequent local
///    cross-representation continuation whose nominal size exceeds `kv_rw` free bytes probes
///    `BufferPool::import` (`in_flight == 0`) so shared-prefix blocks hit `imported_sources` and
///    only the unique suffix allocates, landing without waiting or recomputing.
/// 2. When a later cross-representation continuation has zero prefix overlap and genuinely exceeds
///    `kv_rw` free bytes, the probe's `Completion::Shortage` triggers pool-side reclamation of
///    unheld `imported_sources` (`Completion::Freed` after `Shortage`), freeing `kv_rw` and
///    letting the retry land cleanly without recomputing.
#[test]
fn cross_repr_import_probes_imported_sources_and_reclaims_unheld_on_shortage() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const BUDGET: usize = 3;

    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([1; 32])
        .kv_units(64)
        .lease(Duration::from_secs(600))
        .build();

    let mut lend_from = |req: proto::request::GenerationRequest| {
        let mut r = req;
        r.transfer = true;
        let id = src.submit(r.clone());
        src.run_until(80, |h| h.terminal(id).is_some());
        let Some(Event::Migratable {
            cause: MigrationCause::Handoff,
            lend: Some(lend),
            ..
        }) = src.terminal(id)
        else {
            panic!("src did not lend {}: {:?}", id.0, src.events(id));
        };
        let generated = src.tokens(id);
        r.transfer = false;
        r.generated_token_ids = generated;
        r.lend = Some(lend);
        r
    };

    // Request 1 & Request 2 share the exact 3-block prefix (`sharing(_, 1, ...)`) with distinct
    // final suffix tokens; Request 3 has a completely disjoint prompt (`sharing(_, 99, ...)`).
    let mut r1 = sharing(1, 1, PROMPT, BUDGET);
    let mut r2 = sharing(2, 1, PROMPT, BUDGET);
    *r2.prompt_token_ids.last_mut().unwrap() += 777;
    let r3 = sharing(3, 99, PROMPT, BUDGET);
    r1.prompt_token_ids.truncate(PROMPT as usize);

    let cont1 = lend_from(r1);
    let cont2 = lend_from(r2);
    let cont3 = lend_from(r3);

    // Destination has a different encoding (`[2; 32]`) and only 5 device blocks in `kv_rw`:
    // enough for one 4-block request, NOT enough for nominal 4 blocks once 3 shared prefix blocks
    // stay occupied in `imported_sources`.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([2; 32])
            .kv_units(5)
            .kv_limit(16)
            .lease(Duration::from_secs(600)),
    );

    let run_continuation = |dst: &mut Harness, cont: proto::request::GenerationRequest| {
        let before_batches = dst.batches().len();
        let before_taken = dst.taken().len();
        let id = dst.submit(cont);
        dst.run_until(200, |h| h.terminal(id).is_some());
        assert!(
            dst.finished_with(id, FinishReason::MaxTokens),
            "continuation {} did not finish: {:?}\n{}",
            id.0,
            dst.events(id),
            dst.summary()
        );
        let batches = dst.batches();
        let first = batches[before_batches..]
            .iter()
            .find(|b| {
                (b.function == "prefill" || b.function == "decode") && b.requests.contains(&id)
            })
            .expect("continuation must run at least one batch");
        assert_eq!(
            first.function, "decode",
            "continuation {} recomputed instead of importing",
            id.0
        );
        assert!(
            dst.taken()[before_taken..]
                .iter()
                .any(|req| matches!(req, Request::Import { .. })),
            "continuation {} did not submit Request::Import",
            id.0
        );
        dst.run(10);
    };

    // 1. Seed `imported_sources` with the 3 shared prefix blocks; when `cont1` finishes, its 3
    //    committed prefix blocks remain in `imported_sources` (`refs == 1`) because `src` is open,
    //    leaving only 2/5 blocks free in `dst`.
    run_continuation(&mut dst, cont1);

    // 2. `cont2` shares the 3-block prefix (nominal 4 blocks > 2 free): dedup probe hits
    //    `imported_sources` and allocates only 1 unique suffix block, landing on the first try.
    run_continuation(&mut dst, cont2);

    // 3. `cont3` has 0% prefix overlap (needs 4 fresh blocks > 2 free): probe hits `Shortage`,
    //    which reclaims all 3 unheld `imported_sources` blocks (`Completion::Freed`), and the
    //    retry lands immediately without recomputing.
    run_continuation(&mut dst, cont3);
    assert_eq!(dst.failure(), None);
}

/// Regression test for W-2: when a pending continuation's `Import` exceeds current `kv_rw` room
/// while dual-arena partner `kv_ro` holds free segments beyond its 1-segment floor,
/// `submit_roomed_imports` emits `Output::ExpandArena { target: rw, donor: ro, .. }`, expands
/// `kv_rw`, submits `Request::Import`, and finishes the continuation without recomputing.
#[test]
fn dual_arena_import_shortage_expands_rw_from_free_ro_and_lands() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const BUDGET: usize = 3;

    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([5; 32])
        .kv_units(64)
        .lease(Duration::from_secs(600))
        .build();
    let mut req = token(1, PROMPT, BUDGET);
    req.transfer = true;
    let id = src.submit(req.clone());
    src.run_until(80, |h| h.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = src.terminal(id)
    else {
        panic!("src did not lend: {:?}", src.events(id));
    };
    let generated = src.tokens(id);

    // Destination `kv_rw` starts with 2 blocks (< 4 needed) while `kv_ro` holds 8 free blocks.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([5; 32])
            .kv_units(2)
            .dual_arena(8)
            .kv_limit(10)
            .lease(Duration::from_secs(600)),
    );
    let rw = dst.region("kv-dst-0");
    let ro = dst.region("kv-dst-0-ro");
    dst.apply(Message::PoolCapacity(rw, 10, 1));

    let mut rw_mapped = 2u32;
    let mut ro_mapped = 8u32;
    let mut seen_outputs = dst.outputs().len();
    let mut saw_ro_to_rw = false;

    let mut cont = req;
    cont.transfer = false;
    cont.generated_token_ids = generated;
    cont.lend = Some(lend);
    let before_batches = dst.batches().len();
    let cid = dst.submit(cont);

    for _ in 0..400 {
        dst.step();
        let all = dst.outputs();
        let pending: Vec<(u8, u8, u32)> = all[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    ..
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        seen_outputs = all.len();
        for (target, donor, units) in pending {
            if target == rw && donor == ro {
                saw_ro_to_rw = true;
                let shift = units.min(ro_mapped.saturating_sub(1));
                let new_ro = ro_mapped - shift;
                let (btx, brx) = bounded(1);
                dst.apply(Message::Bound(
                    ro,
                    new_ro,
                    Some(dst.now() + Duration::from_secs(60)),
                    engine::scheduler::BoundMode::Wait,
                    btx,
                ));
                for _ in 0..100 {
                    if !brx.is_empty() {
                        break;
                    }
                    dst.step();
                }
                let reached = match brx.try_recv() {
                    Ok(Bounded::Reached(u)) => u,
                    _ => ro_mapped,
                };
                dst.apply(Message::LiftBound(Some(ro)));
                let freed = ro_mapped.saturating_sub(reached);
                ro_mapped -= freed;
                rw_mapped += freed;
                let (rtx, rrx) = bounded(1);
                dst.apply(Message::Resize(rw, rw_mapped, rtx));
                for _ in 0..100 {
                    if !rrx.is_empty() {
                        break;
                    }
                    dst.step();
                }
                let _ = rrx.try_recv();
            }
        }
        if dst.terminal(cid).is_some() {
            break;
        }
    }

    assert!(
        saw_ro_to_rw,
        "import shortage in kv_rw must emit Output::ExpandArena(target=rw, donor=ro)"
    );
    assert!(
        dst.finished_with(cid, FinishReason::MaxTokens),
        "continuation did not finish after kv_rw expansion: {:?}\n{}",
        dst.events(cid),
        dst.summary()
    );
    let batches = dst.batches();
    let first = batches[before_batches..]
        .iter()
        .find(|b| (b.function == "prefill" || b.function == "decode") && b.requests.contains(&cid))
        .expect("continuation ran at least one batch");
    assert_eq!(first.function, "decode");
    assert_eq!(dst.failure(), None);
}

/// Regression test for W-2: an unsubmitted pending import whose target arena never grows past its
/// shortage must time out once `self.config.lease` elapses, fail cleanly to prompt recomputation,
/// clear `has_pending_imports()`, and unblock waiting non-continuation requests.
#[test]
fn unsubmitted_import_times_out_at_lease_and_unblocks_waiting_requests() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const LEASE: Duration = Duration::from_millis(50);

    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([5; 32])
        .kv_units(64)
        .lease(Duration::from_secs(600))
        .build();
    let mut req = token(1, PROMPT, 3);
    req.transfer = true;
    let id = src.submit(req.clone());
    src.run_until(80, |h| h.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = src.terminal(id)
    else {
        panic!("src did not lend: {:?}", src.events(id));
    };
    let generated = src.tokens(id);

    // Destination starts with 2 blocks (`< 4` needed) and never expands, while `kv_limit = 16`
    // keeps `numbered_holds == true` so the import stays pending until the lease expires.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([5; 32])
            .kv_units(2)
            .kv_limit(16)
            .lease(LEASE),
    );

    let mut cont = req;
    cont.transfer = false;
    cont.generated_token_ids = generated;
    cont.lend = Some(lend);
    let cid = dst.submit(cont);
    let waiter = dst.submit(token(2, 2, 2));

    // Before the lease passes, `cid`'s pending import gates non-continuation `waiter`.
    dst.run(5);
    assert!(
        dst.terminal(waiter).is_none(),
        "waiting non-continuation should stay gated while pending import is within lease"
    );

    // Once the lease elapses, `submit_roomed_imports` fails the stalled unsubmitted import,
    // clearing `has_pending_imports()` and unblocking `waiter` to finish cleanly.
    dst.advance(LEASE + Duration::from_millis(10));
    dst.run_until(120, |h| h.terminal(waiter).is_some());
    assert!(
        dst.finished_with(waiter, FinishReason::MaxTokens),
        "waiting request must finish once stalled import times out: {:?}\n{}",
        dst.events(waiter),
        dst.summary()
    );
    assert!(
        dst.terminal(cid).is_some(),
        "expired continuation must leave pending_imports and terminate (rather than stalling): {:?}",
        dst.events(cid)
    );
    assert_eq!(dst.failure(), None);
    assert_eq!(dst.failure(), None);
}

/// While a request that already ran in the writable half has been preempted and awaits
/// readmission, the read-only half must not take segments from the writable half's newly freed
/// surplus (`Output::ExpandArena { target: ro, donor: rw }`): it must evict its own unheld
/// cached blocks instead so the preempted request can resume cleanly.
#[test]
fn read_only_half_takes_no_writable_segment_while_a_preempted_request_waits_for_readmission() {
    let pool_units = 28u32;
    let mut harness = Deployment::tokens()
        .batch(8, 128)
        .chunk(128)
        .kv_units(20)
        .dual_arena(8)
        .kv_limit(pool_units)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units, 1));
    struct Expands {
        rw: u8,
        ro: u8,
        rw_mapped: u32,
        ro_mapped: u32,
        rw_to_ro: usize,
        ro_to_rw: usize,
        seen: usize,
    }
    impl Expands {
        fn drive(&mut self, harness: &mut Harness) -> usize {
            let pending: Vec<_> = harness.outputs()[self.seen..]
                .iter()
                .filter_map(|out| match out {
                    Output::ExpandArena {
                        target,
                        donor,
                        units,
                        flight_id,
                    } => Some((*target, *donor, *units, *flight_id)),
                    _ => None,
                })
                .collect();
            self.seen = harness.outputs().len();
            let mut rw_to_ro_now = 0usize;
            for (target, donor, units, flight_id) in pending {
                let donor_cur = if donor == self.rw {
                    self.rw_mapped
                } else {
                    self.ro_mapped
                };
                let target_cur = if target == self.rw {
                    self.rw_mapped
                } else {
                    self.ro_mapped
                };
                let want = donor_cur.saturating_sub(units).max(1);
                let (tx, rx) = bounded(1);
                harness.apply(Message::Resize(donor, want, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let reached = rx.try_recv().unwrap_or(donor_cur).min(donor_cur);
                let freed = donor_cur.saturating_sub(reached);
                if freed == 0 {
                    harness.apply(Message::CancelExpand {
                        target,
                        flight_id,
                        free_units: None,
                        donor_pinned: true,
                    });
                    continue;
                }
                if target == self.ro && donor == self.rw {
                    self.rw_mapped = reached;
                    self.ro_mapped = target_cur + freed;
                    self.rw_to_ro += 1;
                    rw_to_ro_now += 1;
                } else if target == self.rw && donor == self.ro {
                    self.ro_mapped = reached;
                    self.rw_mapped = target_cur + freed;
                    self.ro_to_rw += 1;
                }
                let (tx, rx) = bounded(1);
                harness.apply(Message::Resize(target, target_cur + freed, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let _ = rx.try_recv();
            }
            rw_to_ro_now
        }
    }
    let mut expands = Expands {
        rw,
        ro,
        rw_mapped: 20,
        ro_mapped: 8,
        rw_to_ro: 0,
        ro_to_rw: 0,
        seen: harness.outputs().len(),
    };

    // Fill `ro` (8/8 units) with a shared 8-block prefix that `reader` will hold throughout,
    // pinning `ro` completely so `ro -> rw` cannot expand `rw`.
    let seed = harness.submit(sharing(1, 100, 32, 1));
    for _ in 0..200 {
        harness.step();
        let _ = expands.drive(&mut harness);
        if harness.terminal(seed).is_some() && harness.held() == 0 {
            break;
        }
    }
    assert!(harness.finished_with(seed, FinishReason::MaxTokens));
    harness.run(12);
    let _ = expands.drive(&mut harness);
    assert_eq!(expands.rw_mapped, 20);
    assert_eq!(expands.ro_mapped, 8);

    // Pin all 8 blocks of `ro` with a running reader and start the caching `publisher` first so
    // LIFO preemption targets `no_cache_b` (submitted last) once both `no_cache_a` and `no_cache_b`
    // are decoding. Freeing `no_cache_b`'s 12 blocks leaves large surplus in `rw` (`rw_held ~ 9`,
    // `rw_mapped = 20`) yet still too little to readmit `no_cache_b` until `no_cache_a` finishes,
    // while `publisher` keeps publishing blocks into full `ro`.
    // Hold half of `ro`'s 8 cached blocks with `reader` (leaving 4 unheld cached blocks in `ro`
    // that `ro` can evict in place instead of taking a writable segment).
    let mut reader_req = sharing(2, 100, 16, 32);
    reader_req.cache.write = false;
    let reader = harness.submit(reader_req);
    harness.run(2);
    let _ = expands.drive(&mut harness);
    assert_eq!(expands.rw_mapped, 20);
    assert_eq!(expands.ro_mapped, 8);

    // Submit the caching `publisher` first (so LIFO preemption targets `no_cache_b`, submitted
    // last) together with `no_cache_a` and `no_cache_b` in one prefill batch (`3 + 28 + 41 = 72
    // <= chunk(128)`). Giving `publisher` a 3-token prompt keeps block 0 incomplete during prefill
    // so `ro` stays completely full (`8/8`) entering decode step 1. On decode step 1, `no_cache_a`
    // (`28 = 7 * 4`) needs block 8 and preempts `no_cache_b` (`41 = 10 * 4 + 1`, 11 blocks),
    // dropping `rw_held` from 20 to 10 (leaving 10 free blocks: too little to readmit `no_cache_b`
    // yet large surplus over `rw_high`) while `publisher` completes its first 4-token block and
    // publishes into full `ro`.
    let publisher = harness.submit(token(3, 3, 40));
    let mut no_cache_a = token(10, 28, 24);
    no_cache_a.cache.write = false;
    let mut no_cache_b = token(11, 41, 24);
    no_cache_b.cache.write = false;
    let ids = [
        reader,
        publisher,
        harness.submit(no_cache_a),
        harness.submit(no_cache_b),
    ];

    let mut total_preempts = 0u64;
    let mut total_readmits = 0u64;
    let mut active_preempted = 0u64;
    let mut rw_to_ro_while_preempted = 0usize;
    let mut decoded_once: Vec<RequestId> = Vec::new();
    let mut seen_batches = harness.batches().len();

    for _step in 0..2000 {
        harness.step();
        let rw_to_ro_delta = expands.drive(&mut harness);

        // Track every preemption via scheduler reports and every readmission via a request that
        // already decoded re-entering a prefill batch, counting `rw -> ro` shifts during any
        // window where a preempted request awaits readmission.
        harness.next_report();
        let reports_preempts: u64 = harness
            .reports()
            .into_iter()
            .map(|r| r.preempted_requests)
            .sum();
        if reports_preempts > total_preempts {
            active_preempted = active_preempted.saturating_add(reports_preempts - total_preempts);
            total_preempts = reports_preempts;
        }

        let batches = harness.batches();
        for batch in &batches[seen_batches..] {
            if batch.function == "decode" {
                for &req in &batch.requests {
                    if !decoded_once.contains(&req) {
                        decoded_once.push(req);
                    }
                }
            } else if batch.function == "prefill" && active_preempted > 0 {
                let readmitted = batch
                    .requests
                    .iter()
                    .filter(|req| decoded_once.contains(req))
                    .count() as u64;
                if readmitted > 0 {
                    total_readmits = total_readmits.saturating_add(readmitted);
                    active_preempted = active_preempted.saturating_sub(readmitted);
                }
            }
        }
        seen_batches = batches.len();

        if active_preempted > 0 {
            rw_to_ro_while_preempted += rw_to_ro_delta;
        }
        if ids.iter().all(|&id| harness.terminal(id).is_some()) && harness.held() == 0 {
            break;
        }
    }

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "request {id:?} did not finish cleanly: {:?}\n{}",
            harness.terminal(id),
            harness.summary()
        );
    }
    assert!(
        total_preempts > 0 && total_readmits > 0,
        "test setup must preempt and readmit at least one request (total_preempts={total_preempts}, total_readmits={total_readmits}, rw={}, ro={}, rw->ro={}, ro->rw={})",
        expands.rw_mapped,
        expands.ro_mapped,
        expands.rw_to_ro,
        expands.ro_to_rw
    );
    assert_eq!(
        rw_to_ro_while_preempted, 0,
        "read-only half must not take a writable segment while a preempted request awaits readmission (total_preempts={total_preempts}, total_readmits={total_readmits}, rw={}, ro={}, rw->ro={}, ro->rw={})",
        expands.rw_mapped, expands.ro_mapped, expands.rw_to_ro, expands.ro_to_rw
    );
    assert_eq!(harness.failure(), None);
}

/// Drives dual-arena `Output::ExpandArena` requests using the production donor-shrink contract:
/// shrinking `kv_ro` uses `BoundMode::Compact` (below-bound eviction + tail compaction before
/// giving up on pinned tail pages), while shrinking `kv_rw` inspects the tail and shrinks only
/// unpinned tail segments.
struct ExpandThread {
    rw: u8,
    ro: u8,
    rw_mapped: u32,
    ro_mapped: u32,
    rw_to_ro: usize,
    ro_to_rw: usize,
    seen: usize,
    log: Vec<String>,
}

impl ExpandThread {
    fn expand(&mut self, harness: &mut Harness) {
        let pending: Vec<_> = harness.outputs()[self.seen..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    flight_id,
                } => Some((*target, *donor, *units, *flight_id)),
                _ => None,
            })
            .collect();
        self.seen = harness.outputs().len();
        for (target, donor, units, flight_id) in pending {
            let current = if donor == self.rw {
                self.rw_mapped
            } else {
                self.ro_mapped
            };
            let cancel = |harness: &mut Harness| {
                harness.apply(Message::CancelExpand {
                    target,
                    flight_id,
                    free_units: None,
                    donor_pinned: true,
                });
            };
            if current <= 1 {
                self.log
                    .push(format!("floor target={target} donor={donor}"));
                cancel(harness);
                continue;
            }
            let bound = current.saturating_sub(units).max(1);
            let (kept, resized) = if donor == self.ro {
                let (tx, rx) = bounded(1);
                harness.apply(Message::Bound(
                    donor,
                    bound,
                    None,
                    engine::scheduler::BoundMode::Compact,
                    tx,
                ));
                harness.run_until(400, |_| !rx.is_empty());
                match rx.try_recv().expect("compact bound replied") {
                    Bounded::Reached(reached) => (reached.max(bound).min(current), true),
                    Bounded::Held { reach, .. } => {
                        let partial = reach.max(bound).min(current);
                        if partial < current {
                            let (rtx, rrx) = bounded(1);
                            harness.apply(Message::Resize(donor, partial, rtx));
                            harness.run_until(20, |_| !rrx.is_empty());
                            let reached = rrx.try_recv().unwrap();
                            (reached.max(bound).min(current), true)
                        } else {
                            (current, false)
                        }
                    }
                    Bounded::Ended(_) | Bounded::Unkept { .. } | Bounded::Short { .. } => {
                        (current, false)
                    }
                }
            } else {
                let (tx, rx) = bounded(1);
                harness.apply(Message::InspectTail(donor, bound, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let tail = rx.try_recv().unwrap();
                let achievable = bound.max(tail.running_reach).min(current);
                if achievable >= current {
                    self.log.push(format!(
                        "inspect-pinned target={target} donor={donor} current={current} bound={bound} {tail:?}"
                    ));
                    cancel(harness);
                    continue;
                }
                let (tx, rx) = bounded(1);
                harness.apply(Message::Resize(donor, achievable, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let reached = rx.try_recv().unwrap();
                (reached.max(bound).min(current), true)
            };
            let freed = current - kept;
            if freed == 0 {
                self.log.push(format!(
                    "pinned target={target} donor={donor} current={current} bound={bound} kept={kept}"
                ));
                if resized {
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(donor, current, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                }
                cancel(harness);
                continue;
            }
            if donor == self.rw {
                self.rw_mapped = kept;
                self.ro_mapped += freed;
                self.rw_to_ro += 1;
            } else {
                self.ro_mapped = kept;
                self.rw_mapped += freed;
                self.ro_to_rw += 1;
            }
            let target_now = if target == self.rw {
                self.rw_mapped
            } else {
                self.ro_mapped
            };
            let (tx, rx) = bounded(1);
            harness.apply(Message::Resize(target, target_now, tx));
            harness.run_until(20, |_| !rx.is_empty());
            let _ = rx.try_recv();
            self.log.push(format!(
                "shifted target={target} donor={donor} freed={freed} rw={} ro={}",
                self.rw_mapped, self.ro_mapped
            ));
        }
    }
}

/// After an epoch succession commits with the read-only half grown almost to the whole pool and
/// holding cached blocks whose tail is pinned by a running request, the read-only donor must evict
/// unheld cached blocks below the bound and compact held tail pages below it (`BoundMode::Compact`)
/// so segments return to the writable half and the running request finishes cleanly rather than
/// hitting capacity.
#[test]
fn read_only_donor_evicts_and_compacts_tail_to_return_segments_to_writable_half() {
    let pool = 24u32;
    let mut serving = Deployment::tokens()
        .private_writable()
        .kv_units(pool - 1)
        .dual_arena(1)
        .kv_limit(pool)
        .lease(Duration::from_secs(600))
        .build();
    let rw = serving.region("kv-0-e1");
    let ro = serving.region("kv-0-ro");
    serving.apply(Message::PoolCapacity(rw, pool, 1));
    let mut thread = ExpandThread {
        rw,
        ro,
        rw_mapped: pool - 1,
        ro_mapped: 1,
        rw_to_ro: 0,
        ro_to_rw: 0,
        seen: serving.outputs().len(),
        log: Vec::new(),
    };
    // Populate distinct unheld cached blocks at the bottom of `kv-0-ro` so the read-only half
    // fills near pool capacity with real distinct prefixes (unheld filler below, held prefix-1
    // blocks at the tail) even with cross-epoch `kv_ro` deduplication active.
    let filler = sharing(10, 2, 24, 4);
    let filler_id = serving.submit(filler);
    for _ in 0..400 {
        serving.step();
        thread.expand(&mut serving);
        if serving.terminal(filler_id).is_some() && serving.held() == 0 {
            break;
        }
    }
    assert!(serving.finished_with(filler_id, FinishReason::MaxTokens));

    let request = sharing(1, 1, 8, 60);
    let id = serving.submit(request.clone());
    for _ in 0..400 {
        serving.step();
        thread.expand(&mut serving);
        if serving.tokens(id).len() >= 24 {
            break;
        }
    }
    let replied = serving.drain_lending(serving.now());
    for _ in 0..200 {
        serving.step();
        thread.expand(&mut serving);
        if serving.terminal(id).is_some() {
            break;
        }
    }
    let Some(Event::Migratable {
        lend: Some(lend), ..
    }) = serving.terminal(id)
    else {
        panic!("not lent: {:?}", serving.events(id));
    };
    let generated = serving.tokens(id);
    let _ = replied;
    thread.log.push(format!(
        "epoch 1 lent {} tokens rw={} ro={}",
        generated.len(),
        thread.rw_mapped,
        thread.ro_mapped
    ));

    let ro_now = thread.ro_mapped;
    let mut target = serving.beside(
        Deployment::tokens()
            .private_writable()
            .kv_units(pool - ro_now)
            .dual_arena(ro_now)
            .kv_limit(pool)
            .lease(Duration::from_secs(600)),
    );
    let rw = target.region("kv-0-e2");
    target.apply(Message::PoolCapacity(rw, pool, 1));
    thread.rw = rw;
    thread.rw_mapped = pool - ro_now;
    thread.seen = target.outputs().len();
    let mut continuation = request.clone();
    continuation.cache.resume = Some(proto::request::CacheResume {
        epoch: 1,
        request_id: continuation.request_id.0,
        num_computed_tokens: lend.tokens,
    });
    continuation.lend = Some(lend);
    continuation.generated_token_ids = generated.clone();
    let continued = target.submit(continuation);
    let ro_to_rw_at_epoch2_start = thread.ro_to_rw;
    let mut ro_peak = thread.ro_mapped;
    let mut committed = false;
    for _ in 0..4000 {
        target.step();
        thread.expand(&mut target);
        ro_peak = ro_peak.max(thread.ro_mapped);
        if !committed && target.tokens(continued).len() >= 8 {
            target.commit();
            committed = true;
        }
        if target.terminal(continued).is_some() && target.held() == 0 {
            break;
        }
    }
    let mut tokens = generated.clone();
    tokens.extend(target.tokens(continued));
    thread.log.push(format!(
        "epoch 2 continuation: {:?} tokens={} rw={} ro={}",
        target.terminal(continued),
        tokens.len(),
        thread.rw_mapped,
        thread.ro_mapped
    ));

    let reference = sharing(3, 1, 8, 60);
    target.sample(reference.request_id, &tokens);
    let id = target.submit(reference);
    for _ in 0..4000 {
        target.step();
        thread.expand(&mut target);
        ro_peak = ro_peak.max(thread.ro_mapped);
        if target.terminal(id).is_some() && target.held() == 0 {
            break;
        }
    }
    thread.log.push(format!(
        "epoch 2 reference: {:?} tokens={} rw={} ro={}",
        target.terminal(id),
        target.tokens(id).len(),
        thread.rw_mapped,
        thread.ro_mapped
    ));
    assert!(
        target.finished_with(id, FinishReason::MaxTokens),
        "reference request after epoch succession must finish with MaxTokens, got {:?} (tokens={}, rw={}, ro={}):\n{}",
        target.terminal(id),
        target.tokens(id).len(),
        thread.rw_mapped,
        thread.ro_mapped,
        thread.log.join("\n")
    );
    assert_eq!(
        target.tokens(id).len(),
        60,
        "reference request must generate all 60 tokens:\n{}",
        thread.log.join("\n")
    );
    assert!(
        thread.ro_to_rw > ro_to_rw_at_epoch2_start && thread.ro_mapped < ro_peak,
        "read-only donor must return segments to writable half (ro_peak={ro_peak}, ro_after={}, ro_to_rw_delta={}):\n{}",
        thread.ro_mapped,
        thread.ro_to_rw - ro_to_rw_at_epoch2_start,
        thread.log.join("\n")
    );
    assert_eq!(target.failure(), None);
}

/// Regression for staggered identical decode streams in a dual-arena pool with an attached host
/// tier: duplicate block commits while an earlier owner's `kv_rw -> kv_ro` external publish move
/// is still in flight must never emit `Completion::Repoint` targeting the moving `kv_rw` page or
/// alias a subsequently allocated writable decode block as read-only.
#[test]
fn staggered_identical_decode_requests_with_host_tier_in_dual_arena_all_finish() {
    let mut harness = Deployment::tokens()
        .batch(8, 32)
        .chunk(32)
        .kv_units(24)
        .dual_arena(24)
        .kv_limit(48)
        .host(256)
        .build();
    let rw = harness.region("kv-0");
    harness.apply(Message::PoolCapacity(rw, 48, 1));

    // Identical generated token stream for all 8 staggered requests (matching concurrent identical
    // deterministic decode streams that commit duplicate blocks while `kv_rw -> kv_ro` publishes
    // and host-tier stores interleave).
    let shared_tokens: Vec<u32> = (100u32..300u32).collect();
    let mut ids = Vec::new();
    let submit_one = |harness: &mut Harness, idx: u64| {
        let req = sharing(idx, 1, 8, 64);
        harness.sample(req.request_id, &shared_tokens);
        harness.submit(req)
    };
    ids.push(submit_one(&mut harness, 1));
    harness.run(4);
    ids.push(submit_one(&mut harness, 2));
    harness.run(4);
    ids.push(submit_one(&mut harness, 3));
    harness.run(2);
    for idx in 4u64..=8 {
        ids.push(submit_one(&mut harness, idx));
    }

    for _ in 0..800 {
        harness.step();
        if harness.failure().is_some() || !harness.fake.violations().is_empty() {
            break;
        }
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }
    assert_eq!(harness.failure(), None, "summary:\n{}", harness.summary());
    assert!(
        harness.fake.violations().is_empty(),
        "violations: {:?}\nsummary:\n{}",
        harness.fake.violations(),
        harness.summary()
    );
    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "request {id:?} did not finish: {:?}\nsummary:\n{}",
            harness.terminal(id),
            harness.summary()
        );
    }
}

/// Regression for concurrent host-tier prefix hits exceeding dual-arena device capacity: when an
/// evicted dual-arena block still resides unpublished in `kv_rw` (recorded in `Reserve` under
/// `kv_ro`), `Reserve::arrived` must clear the pending eviction via the dual-arena partner so
/// `BoundMode::Compact` never deadlocks waiting on a phantom `kv_ro` eviction while expanding
/// `kv_rw` for concurrent host loads.
#[test]
fn concurrent_host_hits_beyond_dual_arena_device_cache_all_finish() {
    let pool_units = 48u32;
    let seg_units = 4u32;
    let mut harness = Deployment::tokens()
        .batch(8, 32)
        .chunk(32)
        .kv_units(12)
        .dual_arena(36)
        .kv_limit(pool_units)
        .host(512)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units, 1));

    struct ActiveExpand {
        target: u8,
        donor: u8,
        flight_id: engine::scheduler::ExpandFlightId,
        phase: ExpandPhase,
    }
    enum ExpandPhase {
        WaitingBound(crossbeam_channel::Receiver<engine::scheduler::Bounded>),
        WaitingDonorResize(crossbeam_channel::Receiver<u32>),
        DelayMigrate {
            remaining: usize,
            freed: u32,
            new_donor: u32,
            new_target: u32,
        },
        WaitingTargetResize(crossbeam_channel::Receiver<u32>),
    }
    struct AsyncExpands {
        rw: u8,
        ro: u8,
        seg_units: u32,
        rw_mapped: u32,
        ro_mapped: u32,
        seen: usize,
        active: Option<ActiveExpand>,
        log: Vec<String>,
    }
    impl AsyncExpands {
        fn tick(&mut self, harness: &mut Harness) {
            if let Some(mut act) = self.active.take() {
                let mut done = false;
                let mut next_phase = None;
                match &act.phase {
                    ExpandPhase::WaitingBound(rx) => {
                        if let Ok(got) = rx.try_recv() {
                            let donor_cur = if act.donor == self.rw {
                                self.rw_mapped
                            } else {
                                self.ro_mapped
                            };
                            match got {
                                engine::scheduler::Bounded::Reached(u) => {
                                    let kept = u.div_ceil(self.seg_units).max(1) * self.seg_units;
                                    let freed = donor_cur.saturating_sub(kept);
                                    let target_cur = if act.target == self.rw {
                                        self.rw_mapped
                                    } else {
                                        self.ro_mapped
                                    };
                                    if freed == 0 {
                                        self.log.push(format!(
                                            "cancel-bound-0 target={} donor={}",
                                            act.target, act.donor
                                        ));
                                        harness.apply(Message::CancelExpand {
                                            target: act.target,
                                            flight_id: act.flight_id,
                                            free_units: None,
                                            donor_pinned: true,
                                        });
                                        done = true;
                                    } else {
                                        next_phase = Some(ExpandPhase::DelayMigrate {
                                            remaining: 4,
                                            freed,
                                            new_donor: kept,
                                            new_target: target_cur + freed,
                                        });
                                    }
                                }
                                engine::scheduler::Bounded::Held { reach, .. } => {
                                    let kept =
                                        reach.div_ceil(self.seg_units).max(1) * self.seg_units;
                                    if kept < donor_cur {
                                        let (tx, rrx) = bounded(1);
                                        harness.apply(Message::Resize(act.donor, kept, tx));
                                        next_phase = Some(ExpandPhase::WaitingDonorResize(rrx));
                                    } else {
                                        self.log.push(format!(
                                            "cancel-held target={} donor={} reach={reach}",
                                            act.target, act.donor
                                        ));
                                        harness.apply(Message::CancelExpand {
                                            target: act.target,
                                            flight_id: act.flight_id,
                                            free_units: None,
                                            donor_pinned: true,
                                        });
                                        done = true;
                                    }
                                }
                                other => {
                                    self.log.push(format!(
                                        "cancel-other target={} donor={} {other:?}",
                                        act.target, act.donor
                                    ));
                                    harness.apply(Message::CancelExpand {
                                        target: act.target,
                                        flight_id: act.flight_id,
                                        free_units: None,
                                        donor_pinned: true,
                                    });
                                    done = true;
                                }
                            }
                        }
                    }
                    ExpandPhase::WaitingDonorResize(rx) => {
                        if let Ok(u) = rx.try_recv() {
                            let donor_cur = if act.donor == self.rw {
                                self.rw_mapped
                            } else {
                                self.ro_mapped
                            };
                            let kept = u.div_ceil(self.seg_units).max(1) * self.seg_units;
                            let freed = donor_cur.saturating_sub(kept);
                            let target_cur = if act.target == self.rw {
                                self.rw_mapped
                            } else {
                                self.ro_mapped
                            };
                            if freed == 0 {
                                self.log.push(format!(
                                    "cancel-resize-0 target={} donor={} u={u}",
                                    act.target, act.donor
                                ));
                                harness.apply(Message::CancelExpand {
                                    target: act.target,
                                    flight_id: act.flight_id,
                                    free_units: None,
                                    donor_pinned: true,
                                });
                                done = true;
                            } else {
                                next_phase = Some(ExpandPhase::DelayMigrate {
                                    remaining: 4,
                                    freed,
                                    new_donor: kept,
                                    new_target: target_cur + freed,
                                });
                            }
                        }
                    }
                    ExpandPhase::DelayMigrate {
                        remaining,
                        freed,
                        new_donor,
                        new_target,
                    } => {
                        if *remaining > 0 {
                            next_phase = Some(ExpandPhase::DelayMigrate {
                                remaining: *remaining - 1,
                                freed: *freed,
                                new_donor: *new_donor,
                                new_target: *new_target,
                            });
                        } else {
                            if act.target == self.ro {
                                self.rw_mapped = *new_donor;
                                self.ro_mapped = *new_target;
                            } else {
                                self.ro_mapped = *new_donor;
                                self.rw_mapped = *new_target;
                            }
                            self.log.push(format!(
                                "migrate target={} donor={} freed={} rw={} ro={}",
                                act.target, act.donor, freed, self.rw_mapped, self.ro_mapped
                            ));
                            let (tx, rrx) = bounded(1);
                            harness.apply(Message::Resize(act.target, *new_target, tx));
                            next_phase = Some(ExpandPhase::WaitingTargetResize(rrx));
                        }
                    }
                    ExpandPhase::WaitingTargetResize(rx) => {
                        if rx.try_recv().is_ok() {
                            done = true;
                        }
                    }
                }
                if let Some(p) = next_phase {
                    act.phase = p;
                }
                if !done {
                    self.active = Some(act);
                    return;
                }
            }

            let pending: Vec<_> = harness.outputs()[self.seen..]
                .iter()
                .filter_map(|out| match out {
                    Output::ExpandArena {
                        target,
                        donor,
                        units,
                        flight_id,
                    } => Some((*target, *donor, *units, *flight_id)),
                    _ => None,
                })
                .collect();
            self.seen = harness.outputs().len();
            if let Some((target, donor, units, flight_id)) = pending.into_iter().next() {
                let donor_cur = if donor == self.rw {
                    self.rw_mapped
                } else {
                    self.ro_mapped
                };
                let want_segs = units.div_ceil(self.seg_units).max(1);
                let cur_segs = donor_cur / self.seg_units;
                let keep_segs = cur_segs.saturating_sub(want_segs).max(1);
                let want = keep_segs * self.seg_units;
                self.log.push(format!(
                    "start target={target} donor={donor} units={units} want={want} rw={} ro={}",
                    self.rw_mapped, self.ro_mapped
                ));
                if keep_segs >= cur_segs {
                    harness.apply(Message::CancelExpand {
                        target,
                        flight_id,
                        free_units: None,
                        donor_pinned: true,
                    });
                    return;
                }
                let phase = if target == self.rw {
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Bound(
                        donor,
                        want,
                        None,
                        engine::scheduler::BoundMode::Compact,
                        tx,
                    ));
                    ExpandPhase::WaitingBound(rx)
                } else {
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(donor, want, tx));
                    ExpandPhase::WaitingDonorResize(rx)
                };
                self.active = Some(ActiveExpand {
                    target,
                    donor,
                    flight_id,
                    phase,
                });
            }
        }
    }

    let mut expands = AsyncExpands {
        rw,
        ro,
        seg_units,
        rw_mapped: 12,
        ro_mapped: 36,
        seen: 0,
        active: None,
        log: Vec::new(),
    };

    // Warm 4 disjoint 24-block prompts (each = 50% of total 48-unit dual pool) so all 4 are
    // stored to the host tier.
    let prompts: Vec<Vec<u32>> = (0..4u32)
        .map(|turn| {
            (0..(24 * BLOCK))
                .map(|k| 10_000 + turn * 1000 + k)
                .collect()
        })
        .collect();
    for (idx, prompt) in prompts.iter().enumerate() {
        let mut req = token(idx as u64 + 1, 1, 1);
        req.prompt_token_ids = prompt.clone();
        let id = harness.submit(req);
        for _ in 0..800 {
            harness.step();
            expands.tick(&mut harness);
            if harness.terminal(id).is_some() {
                break;
            }
        }
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "warm prompt {idx} failed: {:?}\nlog:\n{}\n{}",
            harness.terminal(id),
            expands.log.join("\n"),
            harness.summary()
        );
    }
    for _ in 0..120 {
        harness.step();
        expands.tick(&mut harness);
    }

    flush(&mut harness);

    let tail: Vec<u32> = (0..(4 * BLOCK)).map(|k| 90_000 + k).collect();
    let mut ids = Vec::new();
    for (idx, prompt) in prompts.iter().enumerate() {
        let mut full = prompt.clone();
        full.extend_from_slice(&tail);
        let mut req = token(100 + idx as u64, 1, 1);
        req.prompt_token_ids = full;
        ids.push(harness.submit(req));
    }

    for _ in 0..4000 {
        harness.step();
        expands.tick(&mut harness);
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }
    assert_eq!(
        harness.failure(),
        None,
        "log:\n{}\nsummary:\n{}",
        expands.log.join("\n"),
        harness.summary()
    );
    assert!(
        harness.fake.violations().is_empty(),
        "violations: {:?}\nlog:\n{}\nsummary:\n{}",
        harness.fake.violations(),
        expands.log.join("\n"),
        harness.summary()
    );
    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "request {id:?} did not finish (rw={}, ro={}, active={:?}): {:?}\nlog:\n{}\nsummary:\n{}",
            expands.rw_mapped,
            expands.ro_mapped,
            expands.active.as_ref().map(|a| match &a.phase {
                ExpandPhase::WaitingBound(_) => "WaitingBound",
                ExpandPhase::WaitingDonorResize(_) => "WaitingDonorResize",
                ExpandPhase::DelayMigrate { .. } => "DelayMigrate",
                ExpandPhase::WaitingTargetResize(_) => "WaitingTargetResize",
            }),
            harness.terminal(id),
            expands.log.join("\n"),
            harness.summary()
        );
    }
}

/// Regression for `#743`: on a hybrid model combining a large overwritten recurrent-state class
/// with small KV/state classes in a dual-arena pool (`free_pool == 0`), steady concurrent decode
/// across multiple checkpoint waves must account for both physical carved small-class slab cells
/// (`Slabs::occupied_bytes`) and active requests' upcoming checkpoint working set
/// (`writable_next_block_places`) so `RwToRo` and `RoToRw` never ping-pong and zero requests are
/// preempted.
#[test]
fn dual_arena_hybrid_overwritten_and_small_kv_stays_free_of_ping_pong() {
    let hybrid = [
        (ContextDecl::append(), BLOCK),    // kv
        (ContextDecl::overwrite(), BLOCK), // gdn (large overwritten state)
        (ContextDecl::overwrite(), BLOCK), // ple
        (ContextDecl::overwrite(), BLOCK), // ring
        (ContextDecl::append(), BLOCK),    // mtp
        (ContextDecl::overwrite(), BLOCK), // mtp_ring (tiny state)
    ];
    // Large overwritten class (3 MiB -> 4 MiB slab cell) + 5 small classes (2 KiB..64 KiB) that
    // carve 5 whole 4 MiB cells while holding tiny logical bytes.
    let shapes = [64 << 10, 3 << 20, 32 << 10, 8 << 10, 16 << 10, 2 << 10];
    let pool_units = 96u32;
    let mut rw_mapped = 48u32;
    let mut ro_mapped = 48u32;
    let mut harness = Deployment::tokens()
        .cache(&hybrid)
        .shapes(&shapes)
        .kv_units(rw_mapped)
        .dual_arena(ro_mapped)
        .kv_limit(pool_units)
        .batch(8, 32)
        .chunk(16)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units, 1));

    // Launch 6 concurrent decode requests crossing 6 checkpoint boundaries each (prompt 12,
    // decode 24 = 6 blocks of 4 tokens).
    let ids: Vec<_> = (1u64..=6)
        .map(|seq| harness.submit(token(seq, 12, 24)))
        .collect();

    let mut seen_outputs = harness.outputs().len();
    let mut rw_to_ro_shifts = 0usize;
    let mut ro_to_rw_shifts = 0usize;
    let mut trace = Vec::new();
    for _ in 0..1200 {
        harness.step();
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8, u32, engine::scheduler::ExpandFlightId)> = all_outputs
            [seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                    flight_id,
                } => Some((*target, *donor, *units, *flight_id)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        for (target, donor, units, flight_id) in pending {
            trace.push((target, donor, units, rw_mapped, ro_mapped));
            let donor_cur = if donor == rw { rw_mapped } else { ro_mapped };
            let shift = units.min(donor_cur.saturating_sub(1));
            if shift == 0 {
                harness.apply(Message::CancelExpand {
                    target,
                    flight_id,
                    free_units: None,
                    donor_pinned: true,
                });
                continue;
            }
            let new_donor = donor_cur - shift;
            let (tx_d, rx_d) = bounded(1);
            harness.apply(Message::Resize(donor, new_donor, tx_d));
            harness.run_until(40, |_| !rx_d.is_empty());
            let Ok(actual_donor) = rx_d.try_recv() else {
                harness.apply(Message::CancelExpand {
                    target,
                    flight_id,
                    free_units: None,
                    donor_pinned: true,
                });
                continue;
            };
            let freed = donor_cur.saturating_sub(actual_donor);
            if freed == 0 {
                harness.apply(Message::CancelExpand {
                    target,
                    flight_id,
                    free_units: None,
                    donor_pinned: true,
                });
                continue;
            }
            if target == ro {
                rw_to_ro_shifts += 1;
                rw_mapped = actual_donor;
                ro_mapped += freed;
            } else {
                ro_to_rw_shifts += 1;
                ro_mapped = actual_donor;
                rw_mapped += freed;
            }
            let new_target = if target == ro { ro_mapped } else { rw_mapped };
            let (tx_t, rx_t) = bounded(1);
            harness.apply(Message::Resize(target, new_target, tx_t));
            harness.run_until(40, |_| !rx_t.is_empty());
            let _ = rx_t.try_recv();
        }
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "hybrid dual-arena request {id:?} must finish cleanly (trace={trace:?}): {:?}",
            harness.terminal(id)
        );
    }
    assert!(
        rw_to_ro_shifts == 0 || ro_to_rw_shifts == 0,
        "hybrid dual-arena steady decode must not ping-pong between RwToRo ({rw_to_ro_shifts}) and RoToRw ({ro_to_rw_shifts}); trace={trace:?}"
    );
}
