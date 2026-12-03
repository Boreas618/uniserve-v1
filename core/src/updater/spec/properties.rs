//! The safety properties C1 to C3 and E1 to E4 (`ConvergenceSafety.tla`,
//! `RevisionsSafety.tla`), the initial state and the inductive invariant.

// The specification's imports, state and predicates.
use super::*;

verus! {

// -----------------------------------------------------------------------------
// Safety properties (C1, C2, C3, E1-E4 from ConvergenceSafety.tla & RevisionsSafety.tla)
// -----------------------------------------------------------------------------

/// C1a (`RevisionsSafety.tla` `CurrentConverged`): `current` names a stored, converged revision.
pub open spec fn spec_current_converged(s: SpecState) -> bool {
    s.cur != 0 ==> (s.revs.contains_key(s.cur) && s.revs[s.cur] == RevResult::Converged)
}

/// C1b (`RevisionsSafety.tla` `CurrentCommitted`): `current`'s update neither rolled back nor was abandoned.
pub open spec fn spec_current_committed(s: SpecState) -> bool {
    s.cur != 0 ==> !spec_update_failed(s.daemon, s.cur)
}

/// C1c (`RevisionsSafety.tla` `ServesCurrent`): while the leader runs, the deployment serves `current`.
pub open spec fn spec_serves_current(s: SpecState) -> bool {
    s.leader ==> s.serves == s.cur
}

/// C2a (`ConvergenceSafety.tla` `OneGeneration`): one batch runs one generation's graphs on every rank.
pub open spec fn spec_one_generation(s: SpecState) -> bool {
    forall|x: BatchRun, y: BatchRun|
        #[trigger] s.ran.contains(x) && #[trigger] s.ran.contains(y)
            && x.world == y.world && x.index == y.index
            ==> x.generation == y.generation
}

/// C2b (`ConvergenceSafety.tla` `HeldGraphs`): every batch runs on graphs the rank holds (installed, unreleased).
pub open spec fn spec_held_graphs(s: SpecState) -> bool {
    !s.misrun
}

/// C2c (`ConvergenceSafety.tla` `NoNewAfterRollback`): no batch runs a rolled-back generation and no
/// request computes on a rolled-back target.
pub open spec fn spec_no_new_after_rollback(s: SpecState) -> bool {
    &&& !s.late
    &&& forall|x: BatchRun| #[trigger] s.ran.contains(x) ==> {
        &&& s.stream.contains_key(x.world)
        &&& forall|j: int| 0 <= j < x.index && j < s.stream[x.world].len() ==> match #[trigger] s.stream[x.world][j] {
            StreamJob::Rollback { generation, .. } => generation != x.generation,
            _ => true,
        }
        &&& (s.rolled_at.contains_key(x.world) && s.rolled_at[x.world] != 0 && x.index >= s.rolled_at[x.world]
            ==> !s.rolled_gens.contains(x.generation))
    }
}

/// C2d (`ConvergenceSafety.tla` `ReleasedAfterCommit`): earlier graphs are released only after a commit
/// (or a rollback of that generation).
pub open spec fn spec_released_after_commit(s: SpecState) -> bool {
    forall|r: nat, g: nat|
        s.launches.contains(r) && s.released.contains_key(r) && #[trigger] s.released[r].contains(g) ==> {
            let w = s.head_of[r];
            ||| (s.stream.contains_key(w) && exists|j: int|
                    0 <= j < s.stream[w].len() && match #[trigger] s.stream[w][j] {
                        StreamJob::Rollback { generation, .. } => generation == g,
                        _ => false,
                    })
            ||| spec_commit_decided(s)
        }
}

/// C3a (`ConvergenceSafety.tla` `Faithful`): every block a request reads holds what its key names.
pub open spec fn spec_faithful(s: SpecState) -> bool {
    !s.misread
}

/// C3b (`ConvergenceSafety.tla` `Holding`): every request under way holds its page in its epoch's storage.
pub open spec fn spec_holding(s: SpecState) -> bool {
    forall|q: nat|
        s.requests.contains(q) && s.reqs.contains_key(q) && #[trigger] s.reqs[q].st == ReqState::Running ==> {
            let r = s.reqs[q];
            &&& s.pages.contains_key((r.host, r.page))
            &&& s.pages[(r.host, r.page)].owners.contains(r.epoch)
            &&& s.pages[(r.host, r.page)].holder == Some(q)
        }
}

/// E1 (`ConvergenceSafety.tla` `RoleOnly`): a role switch changes the role alone.
pub open spec fn spec_role_only(pre: SpecState, post: SpecState) -> bool {
    post.role != pre.role ==> (
        post.pages == pre.pages
        && post.reqs == pre.reqs
        && post.route == pre.route
    )
}

/// E2 (`ConvergenceSafety.tla` `SwitchMovesNoBlock`): a replica's switch to another epoch moves no block.
pub open spec fn spec_switch_moves_no_block(pre: SpecState, post: SpecState) -> bool {
    post.route != pre.route ==> post.pages == pre.pages
}

/// E3 (`ConvergenceSafety.tla` `KeptEpoch`): a request under way keeps the epoch it was routed to.
pub open spec fn spec_kept_epoch(pre: SpecState, post: SpecState) -> bool {
    forall|q: nat|
        pre.requests.contains(q) && pre.reqs.contains_key(q) && post.reqs.contains_key(q)
            && #[trigger] pre.reqs[q].st == ReqState::Running
            && post.reqs[q].st == ReqState::Running
            ==> post.reqs[q].epoch == pre.reqs[q].epoch
}

/// E4 (`ConvergenceSafety.tla` `OneAtATime`): replicas switch one at a time.
pub open spec fn spec_one_at_a_time(pre: SpecState, post: SpecState) -> bool {
    forall|r1: nat, r2: nat|
        pre.replicas.contains(r1) && pre.replicas.contains(r2)
            && pre.route.contains_key(r1) && post.route.contains_key(r1)
            && pre.route.contains_key(r2) && post.route.contains_key(r2)
            && #[trigger] post.route[r1] != pre.route[r1]
            && #[trigger] post.route[r2] != pre.route[r2]
            ==> r1 == r2
}

// -----------------------------------------------------------------------------
// Initial state & Inductive Invariant (`spec_init`, `spec_inv`)
// -----------------------------------------------------------------------------

/// Initial specification state (`Updater.tla` + `Convergence.tla` + `Revisions.tla` `Init`).
pub open spec fn spec_init(s: SpecState) -> bool {
    &&& s.daemon == spec_updater_init()
    &&& s.revs == Map::<nat, RevResult>::empty()
    &&& s.cur == 0
    &&& s.serves == 0
    &&& s.leader
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> s.launches.contains(w) && s.head_of.contains_key(w) && s.head_of[w] == w
    &&& forall|l: nat| #[trigger] s.launches.contains(l) ==> {
        &&& s.head_of.contains_key(l) && s.worlds.contains(s.head_of[l])
        &&& s.host_of.contains_key(l)
        &&& s.epoch_of.contains_key(l) && s.seed.contains_key(s.epoch_of[l])
        &&& s.replica_of.contains_key(l) && s.replicas.contains(s.replica_of[l])
        &&& s.eng_life.contains_key(l)
        &&& s.eng_gst.contains_key(l) && s.eng_gst[l] == GenState::Steady
        &&& s.eng_gen.contains_key(l) && s.eng_gen[l] == 1
        &&& s.eng_next.contains_key(l) && s.eng_next[l] == 0
        &&& s.eng_numbered.contains_key(l) && s.eng_numbered[l] == 1
        &&& s.pos.contains_key(l) && s.pos[l] == 0
        &&& s.graph.contains_key(l) && s.graph[l] == Map::new(s.buckets, |_b: nat| 1nat)
        &&& s.installed.contains_key(l)
            && (forall|b: nat| #[trigger] s.buckets.contains(b) ==> s.installed[l].contains((b, 1nat)))
        &&& s.released.contains_key(l) && s.released[l] == Set::<nat>::empty()
    }
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> {
        &&& s.stream.contains_key(w) && s.stream[w] == Seq::<StreamJob>::empty()
        &&& s.switching.contains_key(w) && s.switching[w] == Set::<nat>::empty()
        &&& s.rolled_at.contains_key(w) && s.rolled_at[w] == 0
    }
    &&& s.ran == Set::<BatchRun>::empty()
    &&& !s.misrun
    &&& s.rolled_gens == Set::<nat>::empty()
    &&& s.rolled_targets == Set::<nat>::empty()
    &&& !s.commit_decided
    &&& forall|hk: (nat, nat)| #[trigger] s.pages.contains_key(hk) ==> {
        &&& s.pages[hk].holder.is_none()
        &&& (s.pages[hk].key != PageContent::None ==> s.pages[hk].content == s.pages[hk].key)
    }
    &&& forall|q: nat| #[trigger] s.requests.contains(q) ==> {
        &&& s.reqs.contains_key(q)
        &&& s.reqs[q].st == ReqState::Idle
    }
    &&& forall|r: nat| #[trigger] s.replicas.contains(r) ==> {
        &&& s.route.contains_key(r) && s.seed.contains_key(s.route[r])
        &&& s.role.contains_key(r)
    }
    &&& !s.misread
    &&& !s.late
}

/// World-level stream invariant (`ConvergenceInductive.tla` `WorldStreamInv`).
pub open spec fn spec_world_stream_inv(s: SpecState, w: nat) -> bool {
    let st = s.stream[w];
    let len = st.len();
    &&& s.stream.contains_key(w)
    &&& s.switching.contains_key(w)
    &&& s.rolled_at.contains_key(w) && s.rolled_at[w] <= len
    &&& s.eng_gen[w] >= 1 && s.eng_gen[w] <= s.eng_numbered[w]
    &&& (forall|i: int| 0 <= i < len ==> match #[trigger] st[i] {
        StreamJob::Bucket { bucket, generation } =>
            s.buckets.contains(bucket)
            && forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((bucket, generation)),
        StreamJob::Rollback { kept, .. } =>
            forall|r: nat, b: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w && #[trigger] s.buckets.contains(b)
                ==> s.installed[r].contains((b, kept)),
        StreamJob::Batch { bucket } => s.buckets.contains(bucket),
        StreamJob::Release { .. } => spec_commit_decided(s),
        _ => true,
    })
    &&& (forall|r: nat, b: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w && #[trigger] s.buckets.contains(b)
        ==> s.installed[r].contains((b, s.eng_gen[w])))
    &&& (s.eng_gst[w] == GenState::Steady ==> {
        &&& s.eng_next[w] == 0
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_gen[w]
    })
    &&& ((s.eng_gst[w] == GenState::Preparing || s.eng_gst[w] == GenState::Prepared) ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_gen[w]
    })
    &&& (s.eng_gst[w] == GenState::Switching ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==>
            spec_graph_at(st, len, s.buckets)[b] == if s.switching[w].contains(b) { s.eng_next[w] } else { s.eng_gen[w] }
        &&& forall|b: nat, r: nat|
            #[trigger] s.buckets.contains(b) && s.switching[w].contains(b) && #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((b, s.eng_next[w]))
    })
    &&& (s.eng_gst[w] == GenState::Trial ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_next[w]
        &&& forall|b: nat, r: nat| #[trigger] s.buckets.contains(b) && #[trigger] s.launches.contains(r) && s.head_of[r] == w
            ==> s.installed[r].contains((b, s.eng_next[w]))
    })
    &&& !spec_released_at(st, len).contains(s.eng_gen[w])
    &&& (s.eng_gst[w] != GenState::Steady ==>
        forall|x: nat| #[trigger] spec_released_at(st, len).contains(x) ==> x < s.eng_next[w])
    &&& (forall|x: nat| #[trigger] spec_released_at(st, len).contains(x) ==> x <= s.eng_numbered[w])
    &&& (forall|k: nat, b: nat|
        #![trigger spec_graph_at(st, k, s.buckets)[b]]
        k <= len && s.buckets.contains(b) ==> {
            let g = spec_graph_at(st, k, s.buckets)[b];
            &&& !spec_released_at(st, k).contains(g)
            &&& forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((b, g))
        })
    &&& (s.rolled_at[w] != 0 ==> {
        &&& forall|k: nat, b: nat|
            #![trigger spec_graph_at(st, k, s.buckets)[b]]
            s.rolled_at[w] <= k <= len && s.buckets.contains(b)
                ==> !s.rolled_gens.contains(spec_graph_at(st, k, s.buckets)[b])
        &&& forall|x: nat| #[trigger] s.rolled_gens.contains(x) ==> x <= s.eng_numbered[w]
        &&& !s.rolled_gens.contains(s.eng_gen[w])
        &&& (s.eng_gst[w] != GenState::Steady ==> !s.rolled_gens.contains(s.eng_next[w]))
    })
}

/// Complete inductive invariant `spec_inv` (`RevisionsInductive` + `ConvergenceInductive` + `Updater.tla`).
pub open spec fn spec_inv(s: SpecState) -> bool {
    // 1. Daemon updater invariant & revision freshness.
    &&& spec_updater_inv(s.daemon)
    &&& spec_current_converged(s)
    &&& spec_current_committed(s)
    &&& spec_serves_current(s)
    &&& (s.cur != 0 ==> match s.daemon.active {
        Some(u) => u.number as nat != s.cur,
        None => true,
    })
    &&& (spec_commit_decided(s) ==> s.commit_decided)
    // 2. Topology & engine well-formedness.
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> s.launches.contains(w) && s.head_of.contains_key(w) && s.head_of[w] == w
    &&& forall|l: nat| #[trigger] s.launches.contains(l) ==> {
        &&& s.head_of.contains_key(l) && s.worlds.contains(s.head_of[l])
        &&& s.host_of.contains_key(l)
        &&& s.epoch_of.contains_key(l) && s.seed.contains_key(s.epoch_of[l])
        &&& s.replica_of.contains_key(l) && s.replicas.contains(s.replica_of[l])
        &&& s.eng_life.contains_key(l)
        &&& s.eng_gst.contains_key(l)
        &&& s.eng_gen.contains_key(l)
        &&& s.eng_next.contains_key(l)
        &&& s.eng_numbered.contains_key(l)
        &&& s.pos.contains_key(l) && s.pos[l] <= s.stream[s.head_of[l]].len()
        &&& s.graph.contains_key(l) && s.graph[l] == spec_graph_at(s.stream[s.head_of[l]], s.pos[l], s.buckets)
        &&& s.installed.contains_key(l)
        &&& s.released.contains_key(l) && s.released[l] == spec_released_at(s.stream[s.head_of[l]], s.pos[l])
    }
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> spec_world_stream_inv(s, w)
    &&& !s.misrun
    &&& forall|x: BatchRun| #[trigger] s.ran.contains(x) ==> {
        &&& s.worlds.contains(x.world)
        &&& x.index < s.stream[x.world].len()
        &&& match s.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } => {
                &&& s.buckets.contains(bucket)
                &&& x.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]
            }
            _ => false,
        }
    }
    // 3. Rolled-back targets are dead; no late compute.
    &&& !s.late
    &&& forall|l: nat| #[trigger] s.rolled_targets.contains(l) ==> s.launches.contains(l) && s.eng_life[l].dead()
    // 4. Page & request invariants (C3).
    &&& !s.misread
    &&& forall|hk: (nat, nat)| #[trigger] s.pages.contains_key(hk) ==> {
        s.pages[hk].key != PageContent::None ==> s.pages[hk].content == s.pages[hk].key
    }
    &&& forall|q: nat| #[trigger] s.requests.contains(q) ==> {
        &&& s.reqs.contains_key(q)
        &&& (s.reqs[q].st == ReqState::Running ==> {
            let r = s.reqs[q];
            &&& s.launches.contains(r.engine)
            &&& r.host == s.host_of[r.engine]
            &&& r.epoch == s.epoch_of[r.engine]
            &&& s.seed.contains_key(r.epoch)
            &&& (s.eng_life[r.engine] == EngLife::Serving || s.eng_life[r.engine] == EngLife::Draining)
            &&& s.pages.contains_key((r.host, r.page))
            &&& s.pages[(r.host, r.page)].owners.contains(r.epoch)
            &&& s.pages[(r.host, r.page)].holder == Some(q)
            &&& s.pages[(r.host, r.page)].content == spec_expected_content(s.seed, r)
        })
    }
    // 5. Replicas well-formed.
    &&& forall|r: nat| #[trigger] s.replicas.contains(r) ==> {
        &&& s.route.contains_key(r) && s.seed.contains_key(s.route[r])
        &&& s.role.contains_key(r)
    }
}

/// Frame predicate: all non-daemon fields of `SpecState` remain unchanged.
pub open spec fn spec_env_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.revs == pre.revs
    &&& post.cur == pre.cur
    &&& post.serves == pre.serves
    &&& post.leader == pre.leader
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.eng_life == pre.eng_life
    &&& post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen
    &&& post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered
    &&& post.stream == pre.stream
    &&& post.pos == pre.pos
    &&& post.graph == pre.graph
    &&& post.installed == pre.installed
    &&& post.released == pre.released
    &&& post.switching == pre.switching
    &&& post.ran == pre.ran
    &&& post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at
    &&& post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.pages == pre.pages
    &&& post.reqs == pre.reqs
    &&& post.route == pre.route
    &&& post.served_epoch == pre.served_epoch
    &&& post.role == pre.role
    &&& post.misread == pre.misread
    &&& post.late == pre.late
}

/// Frame predicate: all convergence environment fields unchanged (used by revision actions).
pub open spec fn spec_convergence_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.daemon == pre.daemon
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.eng_life == pre.eng_life
    &&& post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen
    &&& post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered
    &&& post.stream == pre.stream
    &&& post.pos == pre.pos
    &&& post.graph == pre.graph
    &&& post.installed == pre.installed
    &&& post.released == pre.released
    &&& post.switching == pre.switching
    &&& post.ran == pre.ran
    &&& post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at
    &&& post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.commit_decided == pre.commit_decided
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.pages == pre.pages
    &&& post.reqs == pre.reqs
    &&& post.route == pre.route
    &&& post.served_epoch == pre.served_epoch
    &&& post.role == pre.role
    &&& post.misread == pre.misread
    &&& post.late == pre.late
}

/// Frame predicate: revision + daemon + topology unchanged (used by environment steps).
pub open spec fn spec_daemon_and_revs_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.daemon == pre.daemon
    &&& post.revs == pre.revs
    &&& post.cur == pre.cur
    &&& post.serves == pre.serves
    &&& post.leader == pre.leader
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.commit_decided == pre.commit_decided
}

} // verus!
