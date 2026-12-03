//! The scheduler's safety theorems (C1 to C3, S2 and the response rules R1, R2 of
//! `properties/SchedulerCore.tla`) and the `KvScheduler.tla` buffer-pool and host-tier
//! laws (S3, S4, S5).

// The scheduler's imports, types and specification.
use super::*;

verus! {

/// C1 to C3 (depth, window and isolation): every group runs at most `queue_depth`
/// batches, every request has at most `call_window` steps in flight, all on one group whose count
/// of batches covers them, and none without a group.
pub open spec fn spec_sched_s1_safety(s: Scheduler) -> bool {
    &&& forall|g: int| 0 <= g < s.spec_running().len() ==>
        s.spec_running()[g] <= s.spec_budget().queue_depth
    &&& forall|r: RequestId| s.spec_requests_map().dom().contains(r) ==> {
        let entry = s.spec_requests_map()[r];
        &&& entry.2 <= s.spec_budget().call_window
        &&& match entry.1 {
            Some(g) => (g as int) < s.spec_running().len()
                && entry.2 >= 1
                && entry.2 <= s.spec_running()[g as int],
            None => entry.2 == 0,
        }
    }
}

/// C1 to C3 hold in every state the invariant holds in, the initial one among them.
pub proof fn lemma_sched_inv_safety(s: Scheduler)
    requires
        s.inv(),
    ensures
        spec_sched_s1_safety(s),
{
    assert forall|r: RequestId| s.spec_requests_map().dom().contains(r) implies {
        let entry = s.spec_requests_map()[r];
        &&& entry.2 <= s.spec_budget().call_window
        &&& match entry.1 {
            Some(g) => (g as int) < s.spec_running().len()
                && entry.2 >= 1
                && entry.2 <= s.spec_running()[g as int],
            None => entry.2 == 0,
        }
    } by {
        lemma_reqs_dom_index(s.requests@, r);
        let i = choose|i: int| 0 <= i < s.requests@.len() && s.requests@[i].0 == r;
        lemma_reqs_map_at(s.requests@, i);
    };
}

/// Initiation: `Scheduler::new` satisfies C1 to C3.
pub proof fn lemma_sched_init_inv(s: Scheduler, groups: u32, budget: Budget, stall: u32)
    requires
        s.inv(),
        Scheduler::spec_init(s, groups, budget, stall),
    ensures
        spec_sched_s1_safety(s),
{
    lemma_sched_inv_safety(s);
}

/// S2 (the watchdog): an accepted answer resets the count of every ready request it gives a step
/// to, consuming the step the model stated, and moves every ready request it passes over one step
/// closer to `stall`, faulting the schedule once one exceeds it.
pub(crate) proof fn lemma_sched_watchdog(pre: Scheduler, post: Scheduler, step: u64, batches: Seq<Batch>)
    requires
        pre.inv(),
        post.inv(),
        Scheduler::spec_picked_accepted(pre, post, step, batches),
    ensures
        forall|r: RequestId| pre.spec_ready(r) ==> (
            if spec_batches_mention(batches, r) {
                post.spec_requests_map()[r].3 == 0
                && post.spec_requests_map()[r].0 == 0
                && post.spec_requests_map()[r].1.is_some()
                && post.spec_requests_map()[r].2 == pre.spec_requests_map()[r].2 + 1
            } else {
                post.spec_requests_map()[r].3 == spec_sat_inc_u32(pre.spec_requests_map()[r].3)
                && (post.spec_requests_map()[r].3 > pre.spec_stall()
                    ==> Scheduler::spec_step_stalled(pre, batches))
            }
        ),
{
}

/// R2 (a batch ends once): once the end of a group's oldest batch is accepted, the next oldest
/// batch of the group (if any) was launched under a later step, so the same end reported again is
/// refused.
pub(crate) proof fn lemma_sched_finish_once(pre: Scheduler, post: Scheduler, step: u64, group: GroupId)
    requires
        pre.inv(),
        post.inv(),
        pre.spec_finishes_oldest(step, group),
        Scheduler::spec_finished(pre, post, step, group),
    ensures
        !post.spec_finishes_oldest(step, group),
{
    let g = group as int;
    if post.spec_group_steps()[g]@.len() > 0 {
        assert(post.spec_group_steps()[g]@[0] == pre.spec_group_steps()[g]@[1]);
        assert(pre.group_steps@[g]@[0] < pre.group_steps@[g]@[1]);
    }
}

/// R1 (a decision launches once, under its own step): an accepted decision launches under the
/// step it was numbered and numbers every later decision above it, so no two decisions launch
/// under one step; a refused one launches nothing and spends no step. That an answer is of the
/// decision it answers is its picks' brand's (`crate::decision`), so it is not a case here.
pub(crate) proof fn lemma_sched_decision_once(pre: Scheduler, post: Scheduler, batches: Seq<Batch>)
    requires
        pre.inv(),
        Scheduler::spec_decided(pre, post, batches),
    ensures
        post.spec_question() >= pre.spec_question(),
        pre.spec_question() < u64::MAX && pre.spec_batches_valid(batches) ==>
            post.spec_question() == pre.spec_question() + 1,
        !(pre.spec_question() < u64::MAX && pre.spec_batches_valid(batches)) ==>
            post.spec_question() == pre.spec_question(),
{
}

// ---------------------------------------------------------------------------
// Ghost KvScheduler.tla buffer-pool / host-tier laws (S3, S4, S5)
// ---------------------------------------------------------------------------

/// Abstract `KvScheduler.tla` region capacity view & host-tier state proving S3 (stale view
/// agreement & no `Full` loop), S4 (A2 stamp bound), and S5 (host re-offer monotonicity).
pub ghost struct KvViewModel {
    /// Pool's `available` word (`wA`) and host free units (`wH`).
    pub word_avail: nat,
    pub word_host_free: nat,
    /// Scheduler's computed `available` (`avail`), `stale` flag, and installed head / order.
    pub avail: nat,
    pub stale: bool,
    pub beyond_head: nat,
    pub fulls_this_step: nat,
    /// Stamped requests `(stamp, min_launched)` in flight (`StampedReqs`).
    pub stamped: Set<(nat, nat)>,
    /// Host store counter (`stores`) and refused host offers `key -> (refused_stores, refused_wH)`.
    pub host_stores: nat,
    pub refused: Map<nat, (nat, nat)>,
}

/// S3 (`ObsFullStale` & `ObsAgrees`): a `Full` leaves `stale == true`, and a stale view never
/// counts units beyond the buffer pool's `available` word (`avail <= word_avail`).
pub open spec fn spec_s3_view_agrees(v: KvViewModel) -> bool {
    &&& (v.fulls_this_step > 0 ==> v.stale)
    &&& (v.stale ==> v.avail <= v.word_avail)
}

/// S4 (`Stamps`, A2): every stamped request carries `stamp >= min_launched`.
pub open spec fn spec_s4_stamps(v: KvViewModel) -> bool {
    forall|q: (nat, nat)| v.stamped.contains(q) ==> q.0 >= q.1
}

/// S5 (`NoStoreLoop` guard): a refused key is re-offered to the host tier only after a host
/// store succeeded (`host_stores > refused_stores`) or host free units rose (`word_host_free > refused_wH`).
pub open spec fn spec_s5_can_reoffer(v: KvViewModel, key: nat) -> bool {
    v.refused.dom().contains(key)
    && (v.host_stores > v.refused[key].0 || v.word_host_free > v.refused[key].1)
}

/// `ReadCap` + `ApplyFull` transition of `KvScheduler.tla` (`Kv::read_capacity` / `Kv::judge_view`).
pub open spec fn spec_kv_read_cap_step(
    pre: KvViewModel,
    post: KvViewModel,
    got_full: bool,
    new_w_a: nat,
    new_beyond: nat,
    left_head: nat,
    taking: nat,
) -> bool {
    let stale1 = pre.stale || got_full;
    let raw: int = new_w_a as int
        + (if stale1 { 0int } else { new_beyond as int })
        - left_head as int
        - taking as int;
    let avail1: nat = if raw > 0 { raw as nat } else { 0nat };
    &&& post.stale == stale1
    &&& post.word_avail == new_w_a
    &&& post.avail == avail1
    &&& post.fulls_this_step == if got_full { pre.fulls_this_step + 1 } else { 0nat }
    &&& post.stamped == pre.stamped
    &&& post.host_stores == pre.host_stores
    &&& post.word_host_free == pre.word_host_free
    &&& post.refused == pre.refused
}

/// Proves S3 (`FullStale` & `ObsAgrees`) is preserved across `ReadCap` / `ApplyFull`.
pub proof fn lemma_kv_s3_preserved(
    pre: KvViewModel,
    post: KvViewModel,
    got_full: bool,
    new_w_a: nat,
    new_beyond: nat,
    left_head: nat,
    taking: nat,
)
    requires
        spec_s3_view_agrees(pre),
        spec_kv_read_cap_step(pre, post, got_full, new_w_a, new_beyond, left_head, taking),
    ensures
        spec_s3_view_agrees(post),
{
}

/// Proves S4 (`Stamps`) is preserved when submitting a request stamped with `stamp >= min_launched`.
pub proof fn lemma_kv_s4_preserved(pre: KvViewModel, post: KvViewModel, stamp: nat, min_launched: nat)
    requires
        spec_s4_stamps(pre),
        stamp >= min_launched,
        post.stamped =~= pre.stamped.insert((stamp, min_launched)),
    ensures
        spec_s4_stamps(post),
{
}

/// Proves S5 (`NoStoreLoop`): immediately after a store refusal at `(host_stores, word_host_free)`,
/// re-offering that key is forbidden until either `host_stores` or `word_host_free` strictly rises.
pub proof fn lemma_kv_s5_no_immediate_reoffer(pre: KvViewModel, post: KvViewModel, key: nat)
    requires
        post.host_stores == pre.host_stores,
        post.word_host_free == pre.word_host_free,
        post.refused =~= pre.refused.insert(key, (pre.host_stores, pre.word_host_free)),
    ensures
        !spec_s5_can_reoffer(post, key),
{
}

} // verus!
