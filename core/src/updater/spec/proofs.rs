//! The inductive and safety proofs: every step keeps the invariant, which implies C1 to C3
//! and E1 to E4.

// The specification's imports, state and predicates.
use super::*;

verus! {

// =============================================================================
// Inductive & Safety Proof Lemmas (small modular proofs for fast Z3)
// =============================================================================

pub(super) proof fn lemma_graph_at_prefix(s: Seq<StreamJob>, j: StreamJob, k: nat, buckets: Set<nat>)
    requires
        k <= s.len(),
    ensures
        spec_graph_at(s.push(j), k, buckets) =~= spec_graph_at(s, k, buckets),
    decreases k,
{
    if k > 0 {
        lemma_graph_at_prefix(s, j, (k - 1) as nat, buckets);
        assert(s.push(j)[k - 1] == s[k - 1]);
    }
}

pub(super) proof fn lemma_released_at_prefix(s: Seq<StreamJob>, j: StreamJob, k: nat)
    requires
        k <= s.len(),
    ensures
        spec_released_at(s.push(j), k) =~= spec_released_at(s, k),
    decreases k,
{
    if k > 0 {
        lemma_released_at_prefix(s, j, (k - 1) as nat);
        assert(s.push(j)[k - 1] == s[k - 1]);
    }
}

pub(super) proof fn lemma_released_at_step(s: Seq<StreamJob>, k: nat)
    requires
        k < s.len(),
    ensures
        match s[k as int] {
            StreamJob::Rollback { generation, .. } => spec_released_at(s, k + 1) =~= spec_released_at(s, k).insert(generation),
            StreamJob::Release { generation } => spec_released_at(s, k + 1) =~= spec_released_at(s, k).insert(generation),
            _ => spec_released_at(s, k + 1) =~= spec_released_at(s, k),
        },
{
}

pub(super) proof fn lemma_released_at_contains_iff(s: Seq<StreamJob>, k: nat, g: nat)
    requires
        k <= s.len(),
    ensures
        spec_released_at(s, k).contains(g) <==> exists|idx: int|
            0 <= idx < k && match #[trigger] s[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            },
    decreases k,
{
    if k > 0 {
        lemma_released_at_contains_iff(s, (k - 1) as nat, g);
        if spec_released_at(s, k).contains(g) {
            if !spec_released_at(s, (k - 1) as nat).contains(g) {
                assert(0 <= (k - 1) < k);
            } else {
                let idx = choose|idx: int| 0 <= idx < (k - 1) && match #[trigger] s[idx] {
                    StreamJob::Rollback { generation, .. } => generation == g,
                    StreamJob::Release { generation } => generation == g,
                    _ => false,
                };
                assert(0 <= idx < k);
            }
        }
        if exists|idx: int| 0 <= idx < k && match #[trigger] s[idx] {
            StreamJob::Rollback { generation, .. } => generation == g,
            StreamJob::Release { generation } => generation == g,
            _ => false,
        } {
            let idx = choose|idx: int| 0 <= idx < k && match #[trigger] s[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            };
            if idx < k - 1 {
                assert(spec_released_at(s, (k - 1) as nat).contains(g));
            } else {
                assert(idx == k - 1);
            }
        }
    }
}

pub(super) proof fn lemma_ended_append_preserves_not_failed(
    ended: Seq<(u64, Stage)>,
    n: u64,
    st: Stage,
    cur: nat,
)
    requires
        n as nat != cur,
        !exists|k: int| 0 <= k < ended.len() && (#[trigger] ended[k]).0 as nat == cur
            && (ended[k].1 == Stage::RolledBack || ended[k].1 == Stage::Abandoned),
    ensures
        !exists|k: int| 0 <= k < spec_ended_append(ended, (n, st)).len()
            && (#[trigger] spec_ended_append(ended, (n, st))[k]).0 as nat == cur
            && (spec_ended_append(ended, (n, st))[k].1 == Stage::RolledBack
                || spec_ended_append(ended, (n, st))[k].1 == Stage::Abandoned),
{
    let app = spec_ended_append(ended, (n, st));
    if exists|k: int| 0 <= k < app.len() && (#[trigger] app[k]).0 as nat == cur
        && (app[k].1 == Stage::RolledBack || app[k].1 == Stage::Abandoned)
    {
        let k = choose|k: int| 0 <= k < app.len() && (#[trigger] app[k]).0 as nat == cur
            && (app[k].1 == Stage::RolledBack || app[k].1 == Stage::Abandoned);
        if k == ended.len() {
            assert(app[k] == (n, st));
            assert(false);
        } else {
            assert(app[k] == ended[k]);
            assert(false);
        }
    }
}

/// Proof that `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: SpecState)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
{
    assert(spec_updater_inv(s.daemon));
    assert forall|w: nat| #[trigger] s.worlds.contains(w) implies spec_world_stream_inv(s, w) by {
        assert(s.launches.contains(w));
        let st = s.stream[w];
        assert(st.len() == 0);
        assert(spec_released_at(st, 0) == Set::<nat>::empty());
        assert forall|b: nat| #[trigger] s.buckets.contains(b) implies spec_graph_at(st, 0, s.buckets)[b] == s.eng_gen[w] by {
            assert(spec_graph_at(st, 0, s.buckets) == Map::new(s.buckets, |_b: nat| 1nat));
        };
        assert forall|k: nat, b: nat|
            #![trigger spec_graph_at(st, k, s.buckets)[b]]
            k <= 0 && s.buckets.contains(b) implies {
                let g = spec_graph_at(st, k, s.buckets)[b];
                !spec_released_at(st, k).contains(g)
                && forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                    ==> s.installed[r].contains((b, g))
            } by {
            assert(k == 0);
            assert(spec_graph_at(st, 0, s.buckets)[b] == 1nat);
        };
    };
    assert forall|l: nat| #[trigger] s.launches.contains(l) implies {
        s.graph[l] == spec_graph_at(s.stream[s.head_of[l]], s.pos[l], s.buckets)
        && s.released[l] == spec_released_at(s.stream[s.head_of[l]], s.pos[l])
    } by {
        let w = s.head_of[l];
        assert(s.pos[l] == 0);
        assert(s.graph[l] =~= spec_graph_at(s.stream[w], 0, s.buckets));
        assert(s.released[l] =~= spec_released_at(s.stream[w], 0));
    };
}

/// Helper lemma: any daemon-only step preserving `spec_updater_inv`, `active.number != cur`,
/// `CurrentCommitted`, and `commit_decided` latch preserves `spec_inv`.
pub(super) proof fn lemma_daemon_only_preserves_inv(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_unchanged(pre, post),
        spec_updater_inv(post.daemon),
        pre.cur != 0 ==> match post.daemon.active {
            Some(u) => u.number as nat != pre.cur,
            None => true,
        },
        spec_current_committed(post),
        pre.commit_decided ==> post.commit_decided,
        spec_commit_decided(post) ==> post.commit_decided,
    ensures
        spec_inv(post),
{
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        let st = post.stream[w];
        assert(st == pre.stream[w]);
        assert forall|i: int| 0 <= i < st.len() implies match #[trigger] st[i] {
            StreamJob::Bucket { bucket, generation } =>
                post.buckets.contains(bucket)
                && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w
                    ==> post.installed[r].contains((bucket, generation)),
            StreamJob::Rollback { kept, .. } =>
                forall|r: nat, b: nat| post.launches.contains(r) && post.head_of[r] == w && post.buckets.contains(b)
                    ==> post.installed[r].contains((b, kept)),
            StreamJob::Batch { bucket } => post.buckets.contains(bucket),
            StreamJob::Release { .. } => spec_commit_decided(post),
            _ => true,
        } by {
            match st[i] {
                StreamJob::Release { .. } => {
                    assert(spec_commit_decided(pre));
                    assert(pre.commit_decided);
                    assert(post.commit_decided);
                }
                _ => {}
            }
        };
    };
}

pub(super) proof fn lemma_step_daemon_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_generation(pre, post)
            || spec_adopt(pre, post)
            || spec_prepare(pre, post)
            || spec_switch(pre, post)
            || spec_begin_trial(pre, post)
            || spec_steer(pre, post)
            || spec_commit(pre, post)
            || spec_rollback(pre, post)
            || spec_abandon(pre, post)
            || spec_threshold(pre, post)
            || spec_engine_event(pre, post)
            || spec_node_reply(pre, post)
            || spec_tick(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    assert(pre.cur != 0 ==> match post.daemon.active {
        Some(u) => u.number as nat != pre.cur,
        None => true,
    });
    assert(spec_current_committed(post)) by {
        if post.cur != 0 {
            if post.daemon.ended != pre.daemon.ended {
                let u = pre.daemon.active.unwrap();
                assert(u.number as nat != pre.cur);
                if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Committed)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Committed, pre.cur);
                } else if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::RolledBack)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::RolledBack, pre.cur);
                } else {
                    assert(post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Abandoned)));
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Abandoned, pre.cur);
                }
            }
        }
    };
    assert(pre.commit_decided ==> post.commit_decided);
    assert(spec_commit_decided(post) ==> post.commit_decided) by {
        if spec_commit_decided(post) && !post.commit_decided {
            if spec_start_generation(pre, post)
                || spec_adopt(pre, post)
                || spec_prepare(pre, post)
                || spec_begin_trial(pre, post)
            {
                assert(post.daemon.ended == pre.daemon.ended);
                assert(spec_commit_decided(pre));
                assert(pre.commit_decided);
            }
        }
    };
    lemma_daemon_only_preserves_inv(pre, post);
}

/// An epoch update's start changes the daemon alone: it preserves `spec_inv`, whether the update
/// prepares or, with no target launch, is abandoned at once.
pub(super) proof fn lemma_step_start_epoch(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_epoch(pre, post),
    ensures
        spec_inv(post),
{
    let (number, target_epoch) = choose|number: u64, target_epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_epoch(pre.daemon, post.daemon, number, target_epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    };
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    assert(spec_current_committed(post)) by {
        if post.cur != 0 && post.daemon.ended != pre.daemon.ended {
            lemma_ended_append_preserves_not_failed(pre.daemon.ended, number, Stage::Abandoned, pre.cur);
        }
    };
    assert(spec_commit_decided(post) ==> post.commit_decided) by {
        if spec_commit_decided(post) {
            if post.daemon.ended == pre.daemon.ended {
                assert(spec_commit_decided(pre));
            } else if exists|k: int| 0 <= k < post.daemon.ended.len()
                && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed
            {
                let k = choose|k: int| 0 <= k < post.daemon.ended.len()
                    && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed;
                lemma_ended_append_committed(pre.daemon.ended, (number, Stage::Abandoned), k);
                assert(spec_commit_decided(pre));
            }
        }
    };
    lemma_daemon_only_preserves_inv(pre, post);
}

/// A recovery's steps change the daemon alone: they preserve `spec_inv`.
pub(super) proof fn lemma_step_recovery_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_recovery(pre, post) || spec_recovery_step(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    if spec_start_recovery(pre, post) {
        let (number, epoch) = choose|number: u64, epoch: u64| {
            &&& (pre.cur != 0 ==> number as nat != pre.cur)
            &&& spec_updater_start_recovery(pre.daemon, post.daemon, number, epoch)
            &&& spec_env_unchanged(pre, post)
            &&& post.commit_decided == pre.commit_decided
        };
        assert(spec_current_committed(post)) by {
            if post.cur != 0 && post.daemon.ended != pre.daemon.ended {
                lemma_ended_append_preserves_not_failed(pre.daemon.ended, number, Stage::Abandoned, pre.cur);
            }
        };
        assert(spec_commit_decided(post) ==> post.commit_decided) by {
            if spec_commit_decided(post) && post.daemon.ended != pre.daemon.ended {
                if exists|k: int| 0 <= k < post.daemon.ended.len()
                    && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed
                {
                    let k = choose|k: int| 0 <= k < post.daemon.ended.len()
                        && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed;
                    lemma_ended_append_committed(pre.daemon.ended, (number, Stage::Abandoned), k);
                }
            }
        };
    } else {
        let u = pre.daemon.active.unwrap();
        assert(spec_current_committed(post)) by {
            if post.cur != 0 && post.daemon.ended != pre.daemon.ended {
                if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Committed)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Committed, pre.cur);
                } else {
                    assert(post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Abandoned)));
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Abandoned, pre.cur);
                }
            }
        };
    }
    lemma_daemon_only_preserves_inv(pre, post);
}

/// An entry that `ended` holds after appending `entry`, other than `entry`, was there before.
pub(super) proof fn lemma_ended_append_committed(ended: Seq<(u64, Stage)>, entry: (u64, Stage), k: int)
    requires
        0 <= k < spec_ended_append(ended, entry).len(),
        entry.1 != Stage::Committed,
        spec_ended_append(ended, entry)[k].1 == Stage::Committed,
    ensures
        exists|j: int| 0 <= j < ended.len() && (#[trigger] ended[j]).1 == Stage::Committed,
{
    let appended = spec_ended_append(ended, entry);
    assert(appended == ended.push(entry));
    assert(k < ended.len());
    assert(appended[k] == ended[k]);
}

pub(super) proof fn lemma_step_rev_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_rev_begin(pre, post)
            || spec_rev_converge(pre, post)
            || spec_rev_end(pre, post)
            || spec_rev_discard(pre, post)
            || spec_rev_restart(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_convergence_unchanged(pre, post));
    assert(spec_current_converged(post));
    assert(spec_current_committed(post));
    assert(spec_serves_current(post));
    assert(post.cur != 0 ==> match post.daemon.active {
        Some(u) => u.number as nat != post.cur,
        None => true,
    }) by {
        if spec_rev_converge(pre, post) {
            assert(!spec_in_flight(pre.daemon, post.cur));
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
    };
}

/// A world switching a bucket once every rank installed its next generation keeps the invariant
/// (`Convergence.tla` `SwitchBucket`).
pub(super) proof fn lemma_step_env_switch_bucket(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_switch_bucket(pre, post),
    ensures
        spec_inv(post),
{
    let (w0, b0) = choose|w: nat, b: nat|
        pre.worlds.contains(w) && pre.buckets.contains(b)
        && pre.eng_gst[w] == GenState::Switching
        && !pre.switching[w].contains(b)
        && (forall|r: nat| pre.launches.contains(r) && pre.head_of[r] == w
            ==> pre.installed[r].contains((b, pre.eng_next[w])))
        && post.switching == pre.switching.insert(w, pre.switching[w].insert(b))
        && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Bucket { bucket: b, generation: pre.eng_next[w] }));
    let old_st = pre.stream[w0];
    let job = StreamJob::Bucket { bucket: b0, generation: pre.eng_next[w0] };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(k == old_st.len() + 1);
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()));
                    if b == b0 {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == spec_graph_at(old_st, old_st.len(), pre.buckets)[b]);
                    }
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(k == old_st.len() + 1);
                        if b == b0 {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                        } else {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == spec_graph_at(old_st, old_st.len(), pre.buckets)[b]);
                        }
                    }
                };
            }
        }
    };
}

/// A world committing after `CommitDecided` keeps the invariant (`Convergence.tla` `Receive`
/// Commit).
pub(super) proof fn lemma_step_env_commit_world(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_commit_world(pre, post),
    ensures
        spec_inv(post),
{
    let w0 = choose|w: nat| {
        pre.worlds.contains(w) && pre.eng_gst[w] == GenState::Trial && spec_commit_decided(pre)
        && post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        && post.eng_gen == pre.eng_gen.insert(w, pre.eng_next[w])
        && post.eng_next == pre.eng_next.insert(w, 0)
        && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Release { generation: pre.eng_gen[w] }))
    };
    let old_st = pre.stream[w0];
    let job = StreamJob::Release { generation: pre.eng_gen[w0] };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(k == old_st.len() + 1);
                    assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                    assert(pre.eng_gen[w0] < pre.eng_next[w0]);
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()).insert(pre.eng_gen[w0]));
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                    }
                };
            }
        }
    };
}

/// A world rolling back a generation keeps the invariant (`Convergence.tla` `Receive` Rollback).
pub(super) proof fn lemma_step_env_rollback_world(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_rollback_world(pre, post),
    ensures
        spec_inv(post),
{
    let w0 = choose|w: nat| {
        pre.worlds.contains(w)
        && (pre.eng_gst[w] == GenState::Switching || pre.eng_gst[w] == GenState::Trial)
        && post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        && post.eng_next == pre.eng_next.insert(w, 0)
        && post.stream == pre.stream.insert(
            w,
            pre.stream[w].push(StreamJob::Rollback { generation: pre.eng_next[w], kept: pre.eng_gen[w] }),
        )
    };
    let old_st = pre.stream[w0];
    let job = StreamJob::Rollback { generation: pre.eng_next[w0], kept: pre.eng_gen[w0] };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(k == old_st.len() + 1);
                    assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_gen[w0]);
                    assert(pre.eng_gen[w0] < pre.eng_next[w0]);
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()).insert(pre.eng_next[w0]));
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_gen[w0]);
                    }
                };
            }
        }
    };
}

/// The scheduler appending a batch to a world stream keeps the invariant (`Convergence.tla`
/// `Batch`).
pub(super) proof fn lemma_step_env_batch(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_batch(pre, post),
    ensures
        spec_inv(post),
{
    let (w0, b0) = choose|w: nat, b: nat| {
        pre.worlds.contains(w) && pre.buckets.contains(b)
        && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Batch { bucket: b }))
    };
    let old_st = pre.stream[w0];
    let job = StreamJob::Batch { bucket: b0 };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(spec_graph_at(new_st, k, post.buckets) =~= spec_graph_at(old_st, old_st.len(), pre.buckets));
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()));
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets) =~= spec_graph_at(old_st, old_st.len(), pre.buckets));
                    }
                };
            }
        }
    };
}

/// A rank executing the next job of its world's stream keeps the invariant (`Convergence.tla`
/// `Run`).
pub(super) proof fn lemma_step_env_run(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_run(pre, post),
    ensures
        spec_inv(post),
{
    // spec_env_run
    let r0 = choose|r: nat| pre.launches.contains(r) && spec_env_run_rank(pre, post, r);
    let w = pre.head_of[r0];
    let i = pre.pos[r0];
    let st = pre.stream[w];
    assert(spec_world_stream_inv(pre, w));
    lemma_released_at_step(st, i);
    assert(post.graph[r0] =~= spec_graph_at(st, i + 1, pre.buckets));
    assert(post.released[r0] =~= spec_released_at(st, i + 1));
    match st[i as int] {
        StreamJob::Batch { bucket } => {
            assert(pre.buckets.contains(bucket));
            let g = pre.graph[r0][bucket];
            assert(g == spec_graph_at(st, i, pre.buckets)[bucket]);
            assert(pre.installed[r0].contains((bucket, g)));
            assert(!spec_released_at(st, i).contains(g));
            assert(!pre.released[r0].contains(g));
            assert(!post.misrun);
        }
        _ => {}
    }
    assert forall|w1: nat| post.worlds.contains(w1) implies spec_world_stream_inv(post, w1) by {
        assert(spec_world_stream_inv(pre, w1));
    };
}

/// Every environment action on the generation streams keeps the invariant.
///
/// Each action that edits a world's stream is proved by its own lemma in its own query: proved
/// together, the stream, graph and released-set reasoning of all of them shares one search whose
/// cost depends on the queries the solver ran before it.
pub(super) proof fn lemma_step_env_stream_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_install(pre, post)
            || spec_env_world_gen_phase(pre, post)
            || spec_env_switch_bucket(pre, post)
            || spec_env_commit_world(pre, post)
            || spec_env_rollback_world(pre, post)
            || spec_env_batch(pre, post)
            || spec_env_run(pre, post),
    ensures
        spec_inv(post),
{
    if spec_env_install(pre, post) {
        let (r0, b0, g0) = choose|r: nat, b: nat, g: nat| {
            pre.launches.contains(r) && pre.buckets.contains(b)
            && post.installed == pre.installed.insert(r, pre.installed[r].insert((b, g)))
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
        };
    } else if spec_env_world_gen_phase(pre, post) {
        let w0 = choose|w: nat| pre.worlds.contains(w) && (
            (pre.eng_gst[w] == GenState::Steady
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Prepared)
                && (exists|g: nat| #![trigger pre.eng_numbered.insert(w, g)]
                        g > pre.eng_numbered[w]
                        && post.eng_next == pre.eng_next.insert(w, g)
                        && post.eng_numbered == pre.eng_numbered.insert(w, g))
                && post.switching == pre.switching)
            || (pre.eng_gst[w] == GenState::Prepared
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Switching)
                && post.eng_next == pre.eng_next
                && post.eng_numbered == pre.eng_numbered
                && post.switching == pre.switching.insert(w, Set::empty()))
            || (pre.eng_gst[w] == GenState::Switching
                && pre.switching[w] == pre.buckets
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Trial)
                && post.eng_next == pre.eng_next
                && post.eng_numbered == pre.eng_numbered
                && post.switching == pre.switching)
        );
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
        };
    } else if spec_env_switch_bucket(pre, post) {
        lemma_step_env_switch_bucket(pre, post);
    } else if spec_env_commit_world(pre, post) {
        lemma_step_env_commit_world(pre, post);
    } else if spec_env_rollback_world(pre, post) {
        lemma_step_env_rollback_world(pre, post);
    } else if spec_env_batch(pre, post) {
        lemma_step_env_batch(pre, post);
    } else if spec_env_run(pre, post) {
        lemma_step_env_run(pre, post);
    }
}

pub(super) proof fn lemma_step_env_block_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_arrive(pre, post)
            || spec_env_decode(pre, post)
            || spec_env_finish_or_migrate(pre, post)
            || spec_env_give_back(pre, post)
            || spec_env_follow(pre, post)
            || spec_env_role_switch(pre, post),
    ensures
        spec_inv(post),
{
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
    };
    if spec_env_arrive(pre, post) {
        let (q0, r0, l0, k0) = choose|q: nat, r: nat, l: nat, k: nat|
            spec_env_arrive_with(pre, post, q, r, l, k, true)
            || spec_env_arrive_with(pre, post, q, r, l, k, false);
        assert(!pre.rolled_targets.contains(l0));
        assert(!post.late);
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.launches.contains(r.engine)
            && r.host == post.host_of[r.engine]
            && r.epoch == post.epoch_of[r.engine]
            && post.seed.contains_key(r.epoch)
            && (post.eng_life[r.engine] == EngLife::Serving || post.eng_life[r.engine] == EngLife::Draining)
            && post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            if q != q0 {
                let r = pre.reqs[q];
                assert(pre.pages[(r.host, r.page)].holder == Some(q));
                assert((r.host, r.page) != (pre.host_of[l0], k0));
            }
        };
    } else if spec_env_finish_or_migrate(pre, post) {
        let q0 = choose|q: nat|
            spec_env_finish_or_migrate_with(pre, post, q, ReqState::Done)
            || spec_env_finish_or_migrate_with(pre, post, q, ReqState::Migrating);
        let x0 = pre.reqs[q0];
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            assert(q != q0);
            let r = pre.reqs[q];
            assert(pre.pages[(r.host, r.page)].holder == Some(q));
            assert(pre.pages[(x0.host, x0.page)].holder == Some(q0));
            assert((r.host, r.page) != (x0.host, x0.page));
        };
    } else if spec_env_give_back(pre, post) {
        let (l0, k0) = choose|l: nat, k: nat|
            pre.launches.contains(l) && pre.eng_life[l] == EngLife::Draining
            && pre.pages.contains_key((pre.host_of[l], k))
            && pre.pages[(pre.host_of[l], k)].owners.contains(pre.epoch_of[l])
            && pre.pages[(pre.host_of[l], k)].holder.is_none()
            && post.pages == pre.pages.insert(
                (pre.host_of[l], k),
                if pre.pages[(pre.host_of[l], k)].owners.remove(pre.epoch_of[l]).is_empty() {
                    SpecPage {
                        owners: Set::empty(),
                        holder: None,
                        content: pre.pages[(pre.host_of[l], k)].content,
                        key: PageContent::None,
                    }
                } else {
                    SpecPage {
                        owners: pre.pages[(pre.host_of[l], k)].owners.remove(pre.epoch_of[l]),
                        ..pre.pages[(pre.host_of[l], k)]
                    }
                },
            );
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            let r = pre.reqs[q];
            assert(pre.pages[(r.host, r.page)].holder == Some(q));
            assert((r.host, r.page) != (pre.host_of[l0], k0));
        };
    }
}

/// Proof that `spec_inv(pre) && spec_next(pre, post) ==> spec_inv(post)`.
pub proof fn lemma_spec_next_preserves_inv(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
{
    if post == pre {
    } else if spec_start_recovery(pre, post) || spec_recovery_step(pre, post) {
        lemma_step_recovery_actions(pre, post);
    } else if spec_start_epoch(pre, post) {
        lemma_step_start_epoch(pre, post);
    } else if spec_start_generation(pre, post)
        || spec_adopt(pre, post)
        || spec_prepare(pre, post)
        || spec_switch(pre, post)
        || spec_begin_trial(pre, post)
        || spec_steer(pre, post)
        || spec_commit(pre, post)
        || spec_rollback(pre, post)
        || spec_abandon(pre, post)
        || spec_threshold(pre, post)
        || spec_engine_event(pre, post)
        || spec_node_reply(pre, post)
        || spec_tick(pre, post)
    {
        lemma_step_daemon_actions(pre, post);
    } else if spec_rev_begin(pre, post)
        || spec_rev_converge(pre, post)
        || spec_rev_end(pre, post)
        || spec_rev_discard(pre, post)
        || spec_rev_restart(pre, post)
    {
        lemma_step_rev_actions(pre, post);
    } else if spec_env_install(pre, post)
        || spec_env_world_gen_phase(pre, post)
        || spec_env_switch_bucket(pre, post)
        || spec_env_commit_world(pre, post)
        || spec_env_rollback_world(pre, post)
        || spec_env_batch(pre, post)
        || spec_env_run(pre, post)
    {
        lemma_step_env_stream_actions(pre, post);
    } else {
        lemma_step_env_block_actions(pre, post);
    }
}

/// Proof that `spec_inv` implies C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`).
pub proof fn lemma_spec_inv_implies_c1(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_current_converged(s),
        spec_current_committed(s),
        spec_serves_current(s),
{
}

/// Proof that `spec_inv` implies C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`).
pub proof fn lemma_spec_inv_implies_c2(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_one_generation(s),
        spec_held_graphs(s),
        spec_no_new_after_rollback(s),
        spec_released_after_commit(s),
{
    assert(spec_one_generation(s)) by {
        assert forall|x: BatchRun, y: BatchRun|
            #[trigger] s.ran.contains(x) && #[trigger] s.ran.contains(y)
                && x.world == y.world && x.index == y.index
            implies x.generation == y.generation
        by {
            match s.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } => {
                    assert(x.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]);
                    assert(y.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]);
                }
                _ => { assert(false); }
            }
        };
    };
    assert(spec_no_new_after_rollback(s)) by {
        assert forall|x: BatchRun| #[trigger] s.ran.contains(x) implies {
            s.stream.contains_key(x.world)
            && (forall|j: int| 0 <= j < x.index && j < s.stream[x.world].len() ==> match #[trigger] s.stream[x.world][j] {
                StreamJob::Rollback { generation, .. } => generation != x.generation,
                _ => true,
            })
            && (s.rolled_at.contains_key(x.world) && s.rolled_at[x.world] != 0 && x.index >= s.rolled_at[x.world]
                ==> !s.rolled_gens.contains(x.generation))
        } by {
            assert(spec_world_stream_inv(s, x.world));
            let st = s.stream[x.world];
            match st[x.index as int] {
                StreamJob::Batch { bucket } => {
                    assert(s.buckets.contains(bucket));
                    assert(x.generation == spec_graph_at(st, x.index, s.buckets)[bucket]);
                    assert(!spec_released_at(st, x.index).contains(x.generation));
                    lemma_released_at_contains_iff(st, x.index, x.generation);
                    assert forall|j: int| 0 <= j < x.index && j < st.len() implies match #[trigger] st[j] {
                        StreamJob::Rollback { generation, .. } => generation != x.generation,
                        _ => true,
                    } by {
                        match st[j] {
                            StreamJob::Rollback { generation, .. } => {
                                if generation == x.generation {
                                    assert(0 <= j < x.index);
                                    assert(spec_released_at(st, x.index).contains(x.generation));
                                }
                            }
                            _ => {}
                        }
                    };
                }
                _ => { assert(false); }
            }
        };
    };
    assert(spec_released_after_commit(s)) by {
        assert forall|r: nat, g: nat|
            s.launches.contains(r) && s.released.contains_key(r) && #[trigger] s.released[r].contains(g)
        implies {
            let w = s.head_of[r];
            (s.stream.contains_key(w) && exists|j: int|
                0 <= j < s.stream[w].len() && match #[trigger] s.stream[w][j] {
                    StreamJob::Rollback { generation, .. } => generation == g,
                    _ => false,
                })
            || spec_commit_decided(s)
        } by {
            let w = s.head_of[r];
            assert(spec_world_stream_inv(s, w));
            let st = s.stream[w];
            assert(spec_released_at(st, s.pos[r]).contains(g));
            lemma_released_at_contains_iff(st, s.pos[r], g);
            let idx = choose|idx: int| 0 <= idx < s.pos[r] && match #[trigger] st[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            };
            match st[idx] {
                StreamJob::Rollback { generation, .. } => {
                    assert(generation == g);
                }
                StreamJob::Release { .. } => {
                    assert(spec_commit_decided(s));
                }
                _ => { assert(false); }
            }
        };
    };
}

/// Proof that `spec_inv` implies C3 (`Faithful`, `Holding`).
pub proof fn lemma_spec_inv_implies_c3(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_faithful(s),
        spec_holding(s),
{
}

/// Proof that every step of `spec_next` satisfies E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`,
/// `KeptEpoch`, `OneAtATime`).
pub proof fn lemma_spec_next_implies_e1_to_e4(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_role_only(pre, post),
        spec_switch_moves_no_block(pre, post),
        spec_kept_epoch(pre, post),
        spec_one_at_a_time(pre, post),
{
    if spec_env_follow(pre, post) {
        let (r0, e0) = choose|r: nat, e: nat|
            pre.replicas.contains(r) && pre.seed.contains_key(e) && post.route == pre.route.insert(r, e);
        assert forall|r1: nat, r2: nat|
            pre.replicas.contains(r1) && pre.replicas.contains(r2)
                && pre.route.contains_key(r1) && post.route.contains_key(r1)
                && pre.route.contains_key(r2) && post.route.contains_key(r2)
                && #[trigger] post.route[r1] != pre.route[r1]
                && #[trigger] post.route[r2] != pre.route[r2]
            implies r1 == r2
        by {
            assert(r1 == r0 && r2 == r0);
        };
    }
}

} // verus!
