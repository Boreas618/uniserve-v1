//! Bidirectional TLC `-simulate` -> Rust cross-check driver for `DualPool.tla`.
//!
//! Reads line-oriented trace steps emitted by `tools/verification/device/scripts/tlc_drive.py`
//! (zero `serde` dependency) and drives BOTH:
//!   1. `hlse_core::dual_pool::DualPool` (exact physical slot sequences, `GuardPage` isolation,
//!      two-phase non-blocking retire/migrate, owner-exact symmetrical detach/restore), AND
//!   2. `hlse_core::dual_pool::expand::DualExpandPolicy` (single-session cross-frontier gate,
//!      drain suppression, resize/bound exclusion, event-driven `donor_pinned`, RO-reclaimable
//!      protection).
//!
//! At every step, asserts element-for-element state agreement AND negative refusal checks on a
//! cloned policy whenever TLC's guards forbid expansion.

use std::fs;
use std::process;

use hlse_core::dual_pool::expand::{DualExpandPolicy, ExpandInput, ExpandOutput, ExpandRule};
use hlse_core::dual_pool::{
    DualPool, DualPoolInput, DualPoolOutput, DualPoolRule, MigrateDir, RetireKind, SlotHandle,
    Subregion,
};
use hlse_core::machine::Machine;

const RW_ARENA: u32 = 1;
const RO_ARENA: u32 = 2;
const POLICY_SCALE: u32 = 100;

fn parse_subregion(s: &str) -> Subregion {
    match s {
        "ro" => Subregion::Immutable,
        "rw" => Subregion::Mutable,
        other => panic!("unknown subregion: {other}"),
    }
}

fn parse_retire_kind(s: &str) -> RetireKind {
    match s {
        "migrate_ro_to_rw" => RetireKind::Migrate(MigrateDir::RoToRw),
        "migrate_rw_to_ro" => RetireKind::Migrate(MigrateDir::RwToRo),
        "park_ro" => RetireKind::Park(Subregion::Immutable),
        "park_rw" => RetireKind::Park(Subregion::Mutable),
        other => panic!("unknown retire kind: {other}"),
    }
}

fn parse_slots(s: &str) -> Vec<Subregion> {
    if s == "-" || s.is_empty() {
        Vec::new()
    } else {
        s.split(',').map(parse_subregion).collect()
    }
}

fn slot_owners(slots: &[SlotHandle]) -> Vec<Subregion> {
    slots.iter().map(|h| h.owner).collect()
}

fn drain_pool(pool: &mut DualPool) -> Vec<DualPoolOutput> {
    let mut out = Vec::new();
    while let Some(item) = pool.next() {
        out.push(item);
    }
    out
}

fn drain_policy(policy: &mut DualExpandPolicy) -> Vec<ExpandOutput> {
    let mut out = Vec::new();
    while let Some(item) = policy.next() {
        out.push(item);
    }
    out
}

fn make_handle(next_id: &mut u64, owner: Subregion) -> SlotHandle {
    let id = *next_id;
    *next_id += 1;
    let column = match owner {
        Subregion::Immutable => 0,
        Subregion::Mutable => 3,
    };
    SlotHandle {
        handle_id: id,
        owner,
        column,
    }
}

struct TraceState {
    pool: DualPool,
    policy: DualExpandPolicy,
    next_id: u64,
    mirror_version: u64,
    cap: usize,
    ro_reclaimable: bool,
    resizing: bool,
    bounded: bool,
    sessions: u32,
    draining: bool,
    ro_len_prev: u32,
    rw_len_prev: u32,
    total_len_prev: u32,
    flight_active: Option<(u32, u32, bool)>, // (target_arena, donor_arena, from_free)
}

impl TraceState {
    fn new(cap: usize) -> Self {
        let mut pool = DualPool::new(cap);
        let mut next_id = 1u64;
        let h_ro = make_handle(&mut next_id, Subregion::Immutable);
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: h_ro,
        });
        let _ = drain_pool(&mut pool);
        let rw_init = if cap >= 2 {
            let h_rw = make_handle(&mut next_id, Subregion::Mutable);
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: h_rw,
            });
            let _ = drain_pool(&mut pool);
            1u32
        } else {
            0u32
        };

        let mut policy = DualExpandPolicy::new();
        policy.take(ExpandInput::RegisterPair {
            rw_arena: RW_ARENA,
            ro_arena: RO_ARENA,
            rw_mapped: rw_init * POLICY_SCALE,
            ro_mapped: POLICY_SCALE,
            pool_units: (1 + rw_init) * POLICY_SCALE,
            quantum_units: 1,
        });
        let out = drain_policy(&mut policy);
        assert!(out.is_empty(), "RegisterPair unexpectedly emitted {out:?}");

        Self {
            pool,
            policy,
            next_id,
            mirror_version: 0,
            cap,
            ro_reclaimable: false,
            resizing: false,
            bounded: false,
            sessions: 1,
            draining: false,
            ro_len_prev: 1,
            rw_len_prev: rw_init,
            total_len_prev: 1 + rw_init,
            flight_active: None,
        }
    }

    fn next_version(&mut self) -> u64 {
        self.mirror_version += 1;
        self.mirror_version
    }

    fn sync_policy_geometry(&mut self) {
        let ro_u = (self.pool.ro_held() as u32) * POLICY_SCALE;
        let rw_u = (self.pool.rw_held() as u32) * POLICY_SCALE;
        let total_u = (self.pool.total_held() as u32) * POLICY_SCALE;
        if self.flight_active.is_none()
            && (ro_u != self.ro_len_prev * POLICY_SCALE
                || rw_u != self.rw_len_prev * POLICY_SCALE
                || total_u != self.total_len_prev * POLICY_SCALE)
        {
            self.policy.take(ExpandInput::Resized {
                arena: RO_ARENA,
                units: ro_u,
                given_units: self.ro_len_prev * POLICY_SCALE,
            });
            let _ = drain_policy(&mut self.policy);
            self.policy.take(ExpandInput::Resized {
                arena: RW_ARENA,
                units: rw_u,
                given_units: self.rw_len_prev * POLICY_SCALE,
            });
            let _ = drain_policy(&mut self.policy);
            let version = self.next_version();
            self.policy.take(ExpandInput::SetPoolCapacity {
                rw_arena: RW_ARENA,
                pool_units: total_u,
                version,
            });
            let _ = drain_policy(&mut self.policy);
            self.ro_len_prev = self.pool.ro_held() as u32;
            self.rw_len_prev = self.pool.rw_held() as u32;
            self.total_len_prev = self.pool.total_held() as u32;
        }
    }
}

fn check_state(
    st: &TraceState,
    trace_idx: usize,
    step_idx: usize,
    exp_ro: &[Subregion],
    exp_rw: &[Subregion],
    exp_free: &[Subregion],
    exp_pending: &str,
    exp_flight: &str,
    exp_pin_ro: bool,
    exp_pin_rw: bool,
) {
    let got_ro = slot_owners(st.pool.ro_slots());
    let got_rw = slot_owners(st.pool.rw_slots());
    let got_free = slot_owners(st.pool.free_slots());
    if got_ro != exp_ro || got_rw != exp_rw || got_free != exp_free {
        eprintln!(
            "FAIL trace={trace_idx} step={step_idx}: slot mismatch\n  expected ro={exp_ro:?} rw={exp_rw:?} free={exp_free:?}\n  got      ro={got_ro:?} rw={got_rw:?} free={got_free:?}"
        );
        process::exit(1);
    }
    assert!(st.pool.total_held() <= st.cap);
    assert_eq!(st.pool.guard_index(), st.cap);

    let got_pending = match st.pool.pending() {
        None => "none".to_string(),
        Some(p) => {
            let k = match p.kind {
                RetireKind::Migrate(MigrateDir::RoToRw) => "migrate_ro_to_rw",
                RetireKind::Migrate(MigrateDir::RwToRo) => "migrate_rw_to_ro",
                RetireKind::Park(Subregion::Immutable) => "park_ro",
                RetireKind::Park(Subregion::Mutable) => "park_rw",
            };
            format!("{k}:{}:{}:{}", p.count, p.lease_drained, p.publish_drained)
        }
    };
    if got_pending != exp_pending {
        eprintln!(
            "FAIL trace={trace_idx} step={step_idx}: pending mismatch expected={exp_pending} got={got_pending}"
        );
        process::exit(1);
    }

    let got_flight = match st.flight_active {
        None => {
            assert!(!st.policy.is_expanding(RW_ARENA) && !st.policy.is_expanding(RO_ARENA));
            "none".to_string()
        }
        Some((t_arena, d_arena, from_free)) => {
            assert!(st.policy.is_expanding(t_arena));
            let t = if t_arena == RO_ARENA { "ro" } else { "rw" };
            let d = if d_arena == RO_ARENA { "ro" } else { "rw" };
            format!("{t}:{d}:{from_free}")
        }
    };
    if got_flight != exp_flight {
        eprintln!(
            "FAIL trace={trace_idx} step={step_idx}: expandFlight mismatch expected={exp_flight} got={got_flight}"
        );
        process::exit(1);
    }
    let got_pin_ro = st.policy.donor_pinned(RO_ARENA);
    let got_pin_rw = st.policy.donor_pinned(RW_ARENA);
    if got_pin_ro != exp_pin_ro || got_pin_rw != exp_pin_rw {
        eprintln!(
            "FAIL trace={trace_idx} step={step_idx}: donorPinned mismatch expected=(ro={exp_pin_ro},rw={exp_pin_rw}) got=(ro={got_pin_ro},rw={got_pin_rw})"
        );
        process::exit(1);
    }

    // Negative refusal cross-checks on a cloned policy when flight is idle.
    if st.flight_active.is_none() {
        if st.draining {
            let mut probe = st.policy.clone();
            probe.take(ExpandInput::RequestExpand {
                target_arena: RW_ARENA,
                missing_units: 1,
                ro_has_reclaimable: st.ro_reclaimable,
                rw_held_units: 0,
                rw_reserve_units: 0,
            });
            let out = drain_policy(&mut probe);
            assert_eq!(
                out,
                vec![ExpandOutput::Refused {
                    rule: ExpandRule::Draining
                }]
            );
        } else if !st.resizing && !st.bounded && st.policy.free_units(RW_ARENA) == Some(0) {
            if st.sessions > 1 && st.pool.ro_held() > 0 {
                let mut probe = st.policy.clone();
                probe.take(ExpandInput::RequestExpand {
                    target_arena: RW_ARENA,
                    missing_units: 1,
                    ro_has_reclaimable: st.ro_reclaimable,
                    rw_held_units: 0,
                    rw_reserve_units: 0,
                });
                let out = drain_policy(&mut probe);
                assert_eq!(
                    out,
                    vec![ExpandOutput::Refused {
                        rule: ExpandRule::SharedSession
                    }]
                );
            } else if st.sessions <= 1 && st.ro_reclaimable && !got_pin_rw && st.pool.rw_held() > 0
            {
                let mut probe = st.policy.clone();
                probe.take(ExpandInput::RequestExpand {
                    target_arena: RO_ARENA,
                    missing_units: 1,
                    ro_has_reclaimable: true,
                    rw_held_units: 0,
                    rw_reserve_units: 0,
                });
                let out = drain_policy(&mut probe);
                assert_eq!(
                    out,
                    vec![ExpandOutput::Refused {
                        rule: ExpandRule::RoReclaimable
                    }]
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: driver <steps.txt>");
        process::exit(2);
    }
    let content = fs::read_to_string(&args[1]).expect("read steps file");
    let mut state: Option<TraceState> = None;
    let mut trace_idx = 0usize;
    let mut step_idx = 0usize;
    let mut total_traces = 0usize;
    let mut total_steps = 0usize;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        match parts[0] {
            "TRACE" => {
                trace_idx = parts[1].parse().expect("trace idx");
                let cap: usize = parts[2].parse().expect("cap");
                state = Some(TraceState::new(cap));
                step_idx = 0;
                total_traces += 1;
            }
            "STEP" => {
                let st = state.as_mut().expect("TRACE before STEP");
                step_idx += 1;
                total_steps += 1;
                let action = parts[1];
                let arg1 = parts[2];
                let arg2 = parts[3];
                let exp_ro = parse_slots(parts[4]);
                let exp_rw = parse_slots(parts[5]);
                let exp_free = parse_slots(parts[6]);
                let exp_pending = parts[7];
                let exp_flight = parts[8];
                let exp_pin_ro: bool = parts[9].parse().expect("pin_ro");
                let exp_pin_rw: bool = parts[10].parse().expect("pin_rw");
                let pre_pin_ro = st.policy.donor_pinned(RO_ARENA);
                let pre_pin_rw = st.policy.donor_pinned(RW_ARENA);

                match action {
                    "Init" => {}
                    "MapFree" => {
                        let target = parse_subregion(arg1);
                        let count: usize = arg2.parse().expect("count");
                        st.pool.take(DualPoolInput::MapFree { target, count });
                        let out = drain_pool(&mut st.pool);
                        assert!(
                            matches!(out.as_slice(), [DualPoolOutput::MapFree { .. }]),
                            "MapFree got {out:?}"
                        );
                        if st.flight_active.is_none() && !pre_pin_ro && !pre_pin_rw {
                            st.sync_policy_geometry();
                        }
                    }
                    "BeginRetire" => {
                        let kind = parse_retire_kind(arg1);
                        let count: usize = arg2.parse().expect("count");
                        st.pool.take(DualPoolInput::BeginRetire { kind, count });
                        let out = drain_pool(&mut st.pool);
                        assert!(
                            matches!(out.as_slice(), [DualPoolOutput::ShrinkExtent { .. }]),
                            "BeginRetire got {out:?}"
                        );
                    }
                    "ObserveLeaseDrain" => {
                        st.pool.take(DualPoolInput::ObserveLeaseDrain);
                        assert!(drain_pool(&mut st.pool).is_empty());
                    }
                    "ObservePublishDrain" => {
                        st.pool.take(DualPoolInput::ObservePublishDrain);
                        assert!(drain_pool(&mut st.pool).is_empty());
                    }
                    "CompleteRetire" => {
                        st.pool.take(DualPoolInput::CompleteRetire);
                        let out = drain_pool(&mut st.pool);
                        assert!(
                            matches!(
                                out.as_slice(),
                                [DualPoolOutput::MoveRange { .. }
                                    | DualPoolOutput::ParkRange { .. }]
                            ),
                            "CompleteRetire got {out:?}"
                        );
                        if st.flight_active.is_none() && !pre_pin_ro && !pre_pin_rw {
                            st.sync_policy_geometry();
                        }
                    }
                    "CancelRetire" => {
                        st.pool.take(DualPoolInput::CancelRetire);
                        let out = drain_pool(&mut st.pool);
                        assert!(matches!(
                            out.as_slice(),
                            [DualPoolOutput::RestoreExtent { .. }]
                        ));
                    }
                    "DetachOwnedTail" | "DetachWithPeerTail" | "DetachParkedOwned" => {
                        let sub = parse_subregion(arg1);
                        let owned = st.pool.owned_count(sub);
                        assert!(owned >= 1);
                        let mapped_before = st.pool.mapped_held(sub);
                        let mapped_after = st
                            .pool
                            .detach_mapped_after(sub, owned - 1)
                            .expect("design trace never detaches while peer borrows");
                        if mapped_after < mapped_before {
                            st.pool.take(DualPoolInput::Detach {
                                subregion: sub,
                                keep_owned: owned - 1,
                                bounded_mapped: mapped_after + 1,
                                lease_drained: true,
                                publish_drained: true,
                            });
                            let refused = drain_pool(&mut st.pool);
                            assert_eq!(
                                refused,
                                vec![DualPoolOutput::Refused {
                                    rule: DualPoolRule::UnboundedMappedSlot
                                }]
                            );
                        }
                        st.pool.take(DualPoolInput::Detach {
                            subregion: sub,
                            keep_owned: owned - 1,
                            bounded_mapped: mapped_after,
                            lease_drained: true,
                            publish_drained: true,
                        });
                        let out = drain_pool(&mut st.pool);
                        assert!(
                            matches!(out.as_slice(), [DualPoolOutput::Detached { .. }]),
                            "Detach got {out:?}"
                        );
                        if st.flight_active.is_none() && !pre_pin_ro && !pre_pin_rw {
                            st.sync_policy_geometry();
                        }
                    }
                    "RestoreOne" => {
                        let sub = parse_subregion(arg1);
                        let h = make_handle(&mut st.next_id, sub);
                        st.pool.take(DualPoolInput::Restore {
                            subregion: sub,
                            handles: vec![h],
                        });
                        let out = drain_pool(&mut st.pool);
                        assert!(
                            matches!(out.as_slice(), [DualPoolOutput::Restored { .. }]),
                            "Restore got {out:?}"
                        );
                        if st.flight_active.is_none() && !pre_pin_ro && !pre_pin_rw {
                            st.sync_policy_geometry();
                        }
                    }
                    "Rehome" => {
                        let target = parse_subregion(arg1);
                        st.pool.take(DualPoolInput::Rehome { target });
                        let out = drain_pool(&mut st.pool);
                        assert!(
                            matches!(out.as_slice(), [DualPoolOutput::Rehomed { .. }]),
                            "Rehome got {out:?}"
                        );
                    }
                    "SetSessions" => {
                        let n: u32 = arg1.parse().expect("sessions");
                        st.sessions = n;
                        let version = st.next_version();
                        st.policy.take(ExpandInput::SetSessions {
                            arena: RO_ARENA,
                            sessions: n,
                            version,
                        });
                        assert!(drain_policy(&mut st.policy).is_empty());
                        if n > 1 {
                            if let Some((_, _, from_free)) = st.flight_active {
                                if !from_free {
                                    st.flight_active = None;
                                }
                            }
                        }
                    }
                    "SetDraining" => {
                        let d: bool = arg1.parse().expect("draining");
                        st.draining = d;
                        st.policy.take(ExpandInput::SetDraining { draining: d });
                        assert!(drain_policy(&mut st.policy).is_empty());
                    }
                    "SetResizing" => {
                        let r: bool = arg1.parse().expect("resizing");
                        st.resizing = r;
                        st.policy.take(ExpandInput::SetResizing {
                            arena: RW_ARENA,
                            resizing: r,
                        });
                        assert!(drain_policy(&mut st.policy).is_empty());
                    }
                    "SetBounded" => {
                        let b: bool = arg1.parse().expect("bounded");
                        st.bounded = b;
                        st.policy.take(ExpandInput::SetBounded {
                            arena: RW_ARENA,
                            bounded: b,
                        });
                        assert!(drain_policy(&mut st.policy).is_empty());
                    }
                    "SetRoReclaimable" => {
                        st.ro_reclaimable = arg1.parse().expect("ro_reclaimable");
                    }
                    "DonorFreed" => {
                        let side = parse_subregion(arg1);
                        let arena = match side {
                            Subregion::Immutable => RO_ARENA,
                            Subregion::Mutable => RW_ARENA,
                        };
                        st.policy.take(ExpandInput::DonorFreed { arena });
                        assert!(drain_policy(&mut st.policy).is_empty());
                    }
                    "RequestExpand" => {
                        let side = parse_subregion(arg1);
                        let target_arena = match side {
                            Subregion::Immutable => RO_ARENA,
                            Subregion::Mutable => RW_ARENA,
                        };
                        st.policy.take(ExpandInput::RequestExpand {
                            target_arena,
                            missing_units: 1,
                            ro_has_reclaimable: st.ro_reclaimable,
                            rw_held_units: 0,
                            rw_reserve_units: 0,
                        });
                        let out = drain_policy(&mut st.policy);
                        match out.as_slice() {
                            [
                                ExpandOutput::Expand {
                                    target_arena: t,
                                    donor_arena: d,
                                    from_free,
                                    ..
                                },
                            ] => {
                                st.flight_active = Some((*t, *d, *from_free));
                            }
                            other => {
                                eprintln!(
                                    "FAIL trace={trace_idx} step={step_idx}: RequestExpand({arg1}) got {other:?}"
                                );
                                process::exit(1);
                            }
                        }
                    }
                    "ExpandResized" => {
                        let grew: bool = arg1.parse().expect("grew");
                        let (target_arena, _donor_arena, _from_free) =
                            st.flight_active.expect("flight active on ExpandResized");
                        let cur_mapped = if target_arena == RW_ARENA {
                            st.rw_len_prev * POLICY_SCALE
                        } else {
                            st.ro_len_prev * POLICY_SCALE
                        };
                        if grew && cur_mapped == 0 {
                            st.policy.take(ExpandInput::Resized {
                                arena: target_arena,
                                units: 1,
                                given_units: 0,
                            });
                            assert!(drain_policy(&mut st.policy).is_empty());
                            st.policy.take(ExpandInput::Resized {
                                arena: target_arena,
                                units: 0,
                                given_units: 0,
                            });
                            assert!(drain_policy(&mut st.policy).is_empty());
                            let version = st.next_version();
                            st.policy.take(ExpandInput::SetPoolCapacity {
                                rw_arena: RW_ARENA,
                                pool_units: st.total_len_prev * POLICY_SCALE,
                                version,
                            });
                            assert!(drain_policy(&mut st.policy).is_empty());
                        } else {
                            let (units, given_units) = if grew {
                                (cur_mapped, cur_mapped - 1)
                            } else {
                                (cur_mapped, cur_mapped)
                            };
                            st.policy.take(ExpandInput::Resized {
                                arena: target_arena,
                                units,
                                given_units,
                            });
                            assert!(drain_policy(&mut st.policy).is_empty());
                        }
                        st.flight_active = None;
                    }
                    other => panic!("unknown action {other}"),
                }

                check_state(
                    st,
                    trace_idx,
                    step_idx,
                    &exp_ro,
                    &exp_rw,
                    &exp_free,
                    exp_pending,
                    exp_flight,
                    exp_pin_ro,
                    exp_pin_rw,
                );
            }
            other => panic!("unknown command {other}"),
        }
    }

    println!("ok    tlc->rust dual-pool: {total_traces} traces, {total_steps} steps matched 1:1");
}
