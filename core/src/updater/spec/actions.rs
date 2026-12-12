//! The 1-to-1 actions of `Updater.tla` and `Revisions.tla`, and the environment and
//! data-plane steps of `Convergence.tla`.

// The specification's imports, state and predicates.
use super::*;

verus! {

// -----------------------------------------------------------------------------
// 1-to-1 TLA+ Action spec fns matching Updater.tla & Revisions.tla
// -----------------------------------------------------------------------------

/// 1. Start a generation update (`Updater.tla` `ApplyUpdate` / `Start` for `"generation"`).
pub open spec fn spec_start_generation(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_generation(pre.daemon, post.daemon, number)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2. Start an epoch update (`Updater.tla` `ApplyUpdate` / `PrepareEpoch` for `"epoch"`).
pub open spec fn spec_start_epoch(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64, target_epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_epoch(pre.daemon, post.daemon, number, target_epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2b. Start a recovery (`Updater.tla` `ApplyUpdate` for the `"recovery"` form).
pub open spec fn spec_start_recovery(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64, epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_recovery(pre.daemon, post.daemon, number, epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2c. A recovery's start or publication ends (`Updater.tla` `Done` while recovering).
pub open spec fn spec_recovery_step(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_recovering(pre.daemon)
    &&& spec_updater_recovery_done(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 3. Advance preparation acknowledgements / target spawning / claiming (`Updater.tla` `Preparing`).
pub open spec fn spec_prepare(pre: SpecState, post: SpecState) -> bool {
    &&& pre.daemon.active.is_some()
    &&& pre.daemon.active.unwrap().stage == Stage::Preparing
    &&& post.daemon.active.is_some()
    &&& post.daemon.active.unwrap().stage == Stage::Preparing
    &&& post.daemon.active.unwrap().number == pre.daemon.active.unwrap().number
    &&& post.daemon.active.unwrap().is_epoch == pre.daemon.active.unwrap().is_epoch
    &&& !post.daemon.active.unwrap().back
    &&& post.daemon.ended == pre.daemon.ended
    &&& spec_updater_inv(post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// Whether `d` currently shows a committed update (active in `Committed` or recorded in `ended`).
pub open spec fn spec_daemon_has_committed(d: SpecUpdater) -> bool {
    ||| (match d.active { Some(u) => u.stage == Stage::Committed, None => false })
    ||| (exists|k: int| 0 <= k < d.ended.len() && (#[trigger] d.ended[k]).1 == Stage::Committed)
}

/// 4. Switch from `Preparing` to `Switching(back=false)` or from `Switching(back=false)` to `Trial`
/// (`Updater.tla` `Switch` & `ProgressSwitch`).
pub open spec fn spec_switch(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_switch(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 4b. Adopt the epoch records and unavailable marks a deployment carries over (`Updater.tla`
/// `Adopt`).
pub open spec fn spec_adopt(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_adopt(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// 4c. Retire the epochs awaiting retirement on the serving layout while no update is in flight
/// (`Updater.tla` `RetireQueued`).
pub open spec fn spec_retire(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_retire(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// 5. Arm trial threshold observation (`Updater.tla` `begin_trial`).
pub open spec fn spec_begin_trial(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_begin_trial(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// 5b. Change the step options of the update in flight (`Updater.tla` `SteerUpdate`).
pub open spec fn spec_steer(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_steer(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 6. Commit an active update (`Updater.tla` `CommitUpdate` / `Committed` / `Settle`).
pub open spec fn spec_commit(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_commit(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 7. Roll back an active update (`Updater.tla` `RollbackUpdate` / `RollBack` / `ProgressRollback`).
pub open spec fn spec_rollback(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_rollback(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 8. Abandon an update before serving (`Updater.tla` `Abandon`).
pub open spec fn spec_abandon(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_abandon(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 9. Threshold crossed during trial (`Updater.tla` `threshold`).
pub open spec fn spec_threshold(pre: SpecState, post: SpecState) -> bool {
    exists|update: u64| {
        &&& spec_updater_threshold(pre.daemon, post.daemon, update)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
    }
}

/// 10. Engine event wake / relaunch (`Updater.tla` `AdvanceUpdater`, `Relaunched`).
pub open spec fn spec_engine_event(pre: SpecState, post: SpecState) -> bool {
    &&& (spec_updater_events(pre.daemon, post.daemon)
        || spec_updater_relaunched(pre.daemon, post.daemon))
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 11. Node synchronous RPC reply (`CopySource` / `Spawn` / `Claim` / `KeepWeights` continuation).
pub open spec fn spec_node_reply(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_effect_reply(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 12. Monotonic clock tick auto-committing an expired trial (`Updater::take(Input::Tick)`).
pub open spec fn spec_tick(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_tick(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 13. Write a new converging revision on disk (`Revisions.tla` `Begin`).
pub open spec fn spec_rev_begin(pre: SpecState, post: SpecState) -> bool {
    exists|next_rev: nat| {
        &&& pre.leader
        &&& next_rev > pre.cur
        &&& !pre.revs.contains_key(next_rev)
        &&& forall|m: nat| pre.revs.contains_key(m) ==> m < next_rev && pre.revs[m] != RevResult::Converging
        &&& post.revs == pre.revs.insert(next_rev, RevResult::Converging)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 14. Converge a revision (`Revisions.tla` `Converge`, `Updater.tla` `ConvergeAllowed` + `Prune`).
pub open spec fn spec_rev_converge(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat, pruned: Set<nat>| {
        &&& pre.leader
        &&& n != 0
        &&& pre.revs.contains_key(n)
        &&& pre.revs[n] == RevResult::Converging
        &&& !spec_in_flight(pre.daemon, n)
        &&& !spec_update_failed(pre.daemon, n)
        &&& !pruned.contains(n)
        &&& (forall|m: nat| pruned.contains(m) ==> pre.revs.contains_key(m) && pre.revs[m] != RevResult::Converging)
        &&& post.revs == pre.revs.insert(n, RevResult::Converged).remove_keys(pruned)
        &&& post.cur == n
        &&& post.serves == n
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 15. End a converging revision without promoting `current` (`Revisions.tla` `End`).
pub open spec fn spec_rev_end(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat, outcome: RevResult| {
        &&& pre.leader
        &&& (outcome == RevResult::RolledBack || outcome == RevResult::Abandoned)
        &&& pre.revs.contains_key(n)
        &&& pre.revs[n] == RevResult::Converging
        // A change waits while another committed update is in flight (`EndAllowed`).
        &&& match pre.daemon.active {
            Some(u) => !(u.number as nat != n && u.stage == Stage::Committed),
            None => true,
        }
        &&& post.revs == pre.revs.insert(n, outcome)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 16. Prune a stored revision that is neither `current` nor converging (`Revisions.tla` `Discard`).
pub open spec fn spec_rev_discard(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat| {
        &&& pre.revs.contains_key(n)
        &&& n != pre.cur
        &&& pre.revs[n] != RevResult::Converging
        &&& post.revs == pre.revs.remove(n)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 17. Leader crash or restart from stored `current` (`Revisions.tla` `Crash` / `Restart`).
pub open spec fn spec_rev_restart(pre: SpecState, post: SpecState) -> bool {
    ||| {
        // Crash: leader stops running.
        &&& pre.leader
        &&& !post.leader
        &&& post.revs == pre.revs
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& spec_convergence_unchanged(pre, post)
    }
    ||| {
        // Restart: abandon converging revisions and start from `current`.
        &&& !pre.leader
        &&& post.leader
        &&& post.revs == Map::new(
            pre.revs.dom(),
            |n: nat| if pre.revs[n] == RevResult::Converging { RevResult::Abandoned } else { pre.revs[n] },
        )
        &&& post.cur == pre.cur
        &&& post.serves == pre.cur
        &&& spec_convergence_unchanged(pre, post)
    }
}

// -----------------------------------------------------------------------------
// Convergence environment & data-plane steps (`Convergence.tla` for C2, C3, E1-E4)
// -----------------------------------------------------------------------------

/// A rank captures a bucket graph (`Convergence.tla` `Install`).
pub open spec fn spec_env_install(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, b: nat, g: nat| {
        &&& pre.launches.contains(r)
        &&& pre.buckets.contains(b)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.installed == pre.installed.insert(r, pre.installed[r].insert((b, g)))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World begins preparing or enters switching (`Convergence.tla` `Receive` Prepare/Switch).
pub open spec fn spec_env_world_gen_phase(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& {
            ||| {
                // Prepare the generation the daemon numbered: one past every generation the
                // world numbered, which the engine refuses otherwise.
                &&& pre.eng_gst[w] == GenState::Steady
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Prepared)
                &&& exists|g: nat| #![trigger pre.eng_numbered.insert(w, g)]
                        g > pre.eng_numbered[w]
                        && post.eng_next == pre.eng_next.insert(w, g)
                        && post.eng_numbered == pre.eng_numbered.insert(w, g)
                &&& post.switching == pre.switching
            }
            ||| {
                // Begin bucket-by-bucket switch.
                &&& pre.eng_gst[w] == GenState::Prepared
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Switching)
                &&& post.eng_next == pre.eng_next
                &&& post.eng_numbered == pre.eng_numbered
                &&& post.switching == pre.switching.insert(w, Set::empty())
            }
            ||| {
                // End switch once all buckets switched.
                &&& pre.eng_gst[w] == GenState::Switching
                &&& pre.switching[w] == pre.buckets
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Trial)
                &&& post.eng_next == pre.eng_next
                &&& post.eng_numbered == pre.eng_numbered
                &&& post.switching == pre.switching
            }
        }
        &&& post.eng_life == pre.eng_life && post.eng_gen == pre.eng_gen
        &&& post.stream == pre.stream && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World switches bucket `b` once every rank installed `(b, next)` (`Convergence.tla` `SwitchBucket`).
pub open spec fn spec_env_switch_bucket(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat, b: nat|
        #![trigger pre.worlds.contains(w), pre.buckets.contains(b)]
    {
        let g = pre.eng_next[w];
        &&& pre.worlds.contains(w) && pre.buckets.contains(b)
        &&& pre.eng_gst[w] == GenState::Switching
        &&& !pre.switching[w].contains(b)
        &&& forall|r: nat| pre.launches.contains(r) && pre.head_of[r] == w
            ==> pre.installed[r].contains((b, g))
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.switching == pre.switching.insert(w, pre.switching[w].insert(b))
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Bucket { bucket: b, generation: g }))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World commits after `CommitDecided` (`Convergence.tla` `Receive` Commit).
pub open spec fn spec_env_commit_world(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& pre.eng_gst[w] == GenState::Trial
        &&& spec_commit_decided(pre)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        &&& post.eng_gen == pre.eng_gen.insert(w, pre.eng_next[w])
        &&& post.eng_next == pre.eng_next.insert(w, 0)
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Release { generation: pre.eng_gen[w] }))
        &&& post.eng_life == pre.eng_life && post.eng_numbered == pre.eng_numbered
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World rolls back a generation (`Convergence.tla` `Receive` Rollback / `GoesBack`).
pub open spec fn spec_env_rollback_world(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& (pre.eng_gst[w] == GenState::Switching || pre.eng_gst[w] == GenState::Trial)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        &&& post.eng_next == pre.eng_next.insert(w, 0)
        &&& post.stream == pre.stream.insert(
            w,
            pre.stream[w].push(StreamJob::Rollback { generation: pre.eng_next[w], kept: pre.eng_gen[w] }),
        )
        &&& post.eng_life == pre.eng_life && post.eng_gen == pre.eng_gen
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Scheduler appends a batch to its world stream (`Convergence.tla` `Batch`).
pub open spec fn spec_env_batch(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat, b: nat| {
        &&& pre.worlds.contains(w) && pre.buckets.contains(b)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Batch { bucket: b }))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Rank `r` executes the next job/batch in its world's stream (`Convergence.tla` `Run`).
pub open spec fn spec_env_run_rank(pre: SpecState, post: SpecState, r: nat) -> bool {
    let w = pre.head_of[r];
    let i = pre.pos[r];
    let j = pre.stream[w][i as int];
    &&& pre.launches.contains(r)
    &&& i < pre.stream[w].len()
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.pos == pre.pos.insert(r, i + 1)
    &&& match j {
        StreamJob::Batch { bucket } => {
            let g = pre.graph[r][bucket];
            &&& post.ran == pre.ran.insert(BatchRun { world: w, index: i, rank: r, generation: g })
            &&& post.misrun == (pre.misrun || !pre.installed[r].contains((bucket, g)) || pre.released[r].contains(g))
            &&& post.graph == pre.graph
            &&& post.released == pre.released
        }
        StreamJob::Bucket { bucket, generation } => {
            &&& post.graph == pre.graph.insert(r, pre.graph[r].insert(bucket, generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun && post.released == pre.released
        }
        StreamJob::Rollback { generation, kept } => {
            &&& post.graph == pre.graph.insert(r, Map::new(pre.buckets, |_b: nat| kept))
            &&& post.released == pre.released.insert(r, pre.released[r].insert(generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun
        }
        StreamJob::Release { generation } => {
            &&& post.released == pre.released.insert(r, pre.released[r].insert(generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun && post.graph == pre.graph
        }
    }
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.installed == pre.installed && post.switching == pre.switching
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
    &&& post.reqs == pre.reqs && post.route == pre.route
    &&& post.served_epoch == pre.served_epoch && post.role == pre.role
    &&& post.misread == pre.misread && post.late == pre.late
}

/// Rank executes the next job/batch in its world's stream (`Convergence.tla` `Run`).
pub open spec fn spec_env_run(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat| #[trigger] pre.launches.contains(r) && spec_env_run_rank(pre, post, r)
}

pub open spec fn spec_env_arrive_with(
    pre: SpecState,
    post: SpecState,
    q: nat,
    r: nat,
    l: nat,
    k: nat,
    keep: bool,
) -> bool {
    let e = pre.route[r];
    let h = pre.host_of[l];
    let expected = if keep { PageContent::Mixed } else { PageContent::EpochContent { seed: pre.seed[e] } };
    &&& pre.requests.contains(q) && pre.replicas.contains(r) && pre.launches.contains(l)
    &&& (pre.reqs[q].st == ReqState::Idle || pre.reqs[q].st == ReqState::Migrating)
    &&& pre.replica_of[l] == r && pre.epoch_of[l] == e
    &&& pre.eng_life[l] == EngLife::Serving
    &&& pre.pages.contains_key((h, k))
    &&& pre.pages[(h, k)].owners.contains(e)
    &&& pre.pages[(h, k)].holder.is_none()
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.late == (pre.late || pre.rolled_targets.contains(l))
    &&& post.misread == pre.misread
    &&& post.pages == pre.pages.insert((h, k), SpecPage {
        owners: pre.pages[(h, k)].owners,
        holder: Some(q),
        content: expected,
        key: PageContent::None,
    })
    &&& post.reqs == pre.reqs.insert(q, SpecReq {
        st: ReqState::Running,
        replica: r,
        epoch: e,
        engine: l,
        host: h,
        page: k,
        keep,
    })
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.pos == pre.pos && post.graph == pre.graph
    &&& post.installed == pre.installed && post.released == pre.released
    &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
}

/// Request arrives on a serving engine of its replica's routed epoch (`Convergence.tla` `Arrive`).
pub open spec fn spec_env_arrive(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat, r: nat, l: nat, k: nat|
        #![trigger pre.requests.contains(q), pre.replicas.contains(r), pre.launches.contains(l), pre.pages.contains_key((pre.host_of[l], k))]
        spec_env_arrive_with(pre, post, q, r, l, k, true)
        || spec_env_arrive_with(pre, post, q, r, l, k, false)
}

/// Running request decodes, reading its held page (`Convergence.tla` `Decode`).
pub open spec fn spec_env_decode(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat|
        #![trigger pre.requests.contains(q)]
    {
        let x = pre.reqs[q];
        &&& pre.requests.contains(q)
        &&& x.st == ReqState::Running
        &&& (pre.eng_life[x.engine] == EngLife::Serving || pre.eng_life[x.engine] == EngLife::Draining)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.misread == (
            pre.misread
            || pre.pages[(x.host, x.page)].content != spec_expected_content(pre.seed, x)
            || pre.pages[(x.host, x.page)].holder != Some(q)
        )
        &&& post.late == (pre.late || pre.rolled_targets.contains(x.engine))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
    }
}

pub open spec fn spec_env_finish_or_migrate_with(
    pre: SpecState,
    post: SpecState,
    q: nat,
    next_st: ReqState,
) -> bool {
    let x = pre.reqs[q];
    let new_key = if x.keep { PageContent::None } else { PageContent::EpochContent { seed: pre.seed[x.epoch] } };
    &&& pre.requests.contains(q)
    &&& x.st == ReqState::Running
    &&& (next_st == ReqState::Done || next_st == ReqState::Migrating)
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.reqs == pre.reqs.insert(q, SpecReq { st: next_st, ..x })
    &&& post.pages == pre.pages.insert((x.host, x.page), SpecPage {
        holder: None,
        key: new_key,
        ..pre.pages[(x.host, x.page)]
    })
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.pos == pre.pos && post.graph == pre.graph
    &&& post.installed == pre.installed && post.released == pre.released
    &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
    &&& post.misread == pre.misread && post.late == pre.late
}

/// Running request finishes or migrates (`Convergence.tla` `Finish` / `Migrate`).
pub open spec fn spec_env_finish_or_migrate(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat|
        #![trigger pre.requests.contains(q)]
        spec_env_finish_or_migrate_with(pre, post, q, ReqState::Done)
        || spec_env_finish_or_migrate_with(pre, post, q, ReqState::Migrating)
}

/// Draining engine gives back an unheld page (`Convergence.tla` `GiveBack`).
pub open spec fn spec_env_give_back(pre: SpecState, post: SpecState) -> bool {
    exists|l: nat, k: nat|
        #![trigger pre.launches.contains(l), pre.pages.contains_key((pre.host_of[l], k))]
    {
        let h = pre.host_of[l];
        let e = pre.epoch_of[l];
        let pg = pre.pages[(h, k)];
        let new_owners = pg.owners.remove(e);
        let new_pg = if new_owners.is_empty() {
            SpecPage { owners: Set::empty(), holder: None, content: pg.content, key: PageContent::None }
        } else {
            SpecPage { owners: new_owners, ..pg }
        };
        &&& pre.launches.contains(l) && pre.eng_life[l] == EngLife::Draining
        &&& pre.pages.contains_key((h, k))
        &&& pg.owners.contains(e) && pg.holder.is_none()
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.pages == pre.pages.insert((h, k), new_pg)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// One replica follows the served epoch (`Convergence.tla` `Follow`; establishes E2, E3, E4).
pub open spec fn spec_env_follow(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, e: nat| {
        &&& pre.replicas.contains(r)
        &&& pre.seed.contains_key(e)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.route == pre.route.insert(r, e)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// One replica switches its role (`Convergence.tla` `RoleSwitch`; establishes E1).
pub open spec fn spec_env_role_switch(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, new_role: nat| {
        &&& pre.replicas.contains(r)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.role == pre.role.insert(r, new_role)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.route == pre.route && post.served_epoch == pre.served_epoch
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Disjunction of all convergence environment steps.
pub open spec fn spec_env_step(pre: SpecState, post: SpecState) -> bool {
    ||| spec_env_install(pre, post)
    ||| spec_env_world_gen_phase(pre, post)
    ||| spec_env_switch_bucket(pre, post)
    ||| spec_env_commit_world(pre, post)
    ||| spec_env_rollback_world(pre, post)
    ||| spec_env_batch(pre, post)
    ||| spec_env_run(pre, post)
    ||| spec_env_arrive(pre, post)
    ||| spec_env_decode(pre, post)
    ||| spec_env_finish_or_migrate(pre, post)
    ||| spec_env_give_back(pre, post)
    ||| spec_env_follow(pre, post)
    ||| spec_env_role_switch(pre, post)
}

/// 18. Full next-state relation (`Updater.tla` + `Revisions.tla` + `Convergence.tla` `Next` + stutter).
pub open spec fn spec_next(pre: SpecState, post: SpecState) -> bool {
    ||| post == pre
    ||| spec_start_generation(pre, post)
    ||| spec_start_epoch(pre, post)
    ||| spec_start_recovery(pre, post)
    ||| spec_recovery_step(pre, post)
    ||| spec_adopt(pre, post)
    ||| spec_retire(pre, post)
    ||| spec_prepare(pre, post)
    ||| spec_switch(pre, post)
    ||| spec_begin_trial(pre, post)
    ||| spec_steer(pre, post)
    ||| spec_commit(pre, post)
    ||| spec_rollback(pre, post)
    ||| spec_abandon(pre, post)
    ||| spec_threshold(pre, post)
    ||| spec_engine_event(pre, post)
    ||| spec_node_reply(pre, post)
    ||| spec_tick(pre, post)
    ||| spec_rev_begin(pre, post)
    ||| spec_rev_converge(pre, post)
    ||| spec_rev_end(pre, post)
    ||| spec_rev_discard(pre, post)
    ||| spec_rev_restart(pre, post)
    ||| spec_env_step(pre, post)
}

} // verus!
