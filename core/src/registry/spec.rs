//! The 1-to-1 `Registry.tla` specification, the proofs of R3, R4 and R5, and the refinement
//! of the concrete [`Registry`] and [`Binding`] to it.

// The registry's imports, types and specification views.
use super::*;

verus! {

/// Update lifecycle phase (`Registry.tla` `UpdatePhases`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdatePhase {
    Idle,
    Preparing,
    Trial,
}

/// Unique registration entry `(regId, path, stackIdx)` (`Registry.tla` `RegEntry`).
pub ghost struct SpecRegEntry {
    pub reg: SpecRegId,
    pub path: SpecPath,
    pub idx: nat,
}

/// Complete registry and step-boundary state matching `Registry.tla` (`regVars` + `stepVars`).
pub ghost struct SpecRegistryState<Inst, I> {
    pub reg_table: Map<SpecRegId, SpecPathTable<I>>,
    pub used_regs: Set<SpecRegId>,
    pub retired_regs: Set<SpecRegId>,
    pub removed_entries: Set<SpecRegEntry>,
    pub serving_reg: SpecRegId,
    pub prev_reg: Option<SpecRegId>,
    pub trial_reg: Option<SpecRegId>,
    pub update_phase: UpdatePhase,
    pub step_active: bool,
    pub step_reg: Option<SpecRegId>,
    pub step_call_regs: Set<SpecRegId>,
    pub step_dispatches: Set<SpecRegEntry>,
    pub in_call: Map<Inst, bool>,
    pub call_target: Map<Inst, Option<SpecRegEntry>>,
    pub base_table: SpecPathTable<I>,
}

/// `Registry.tla` `IsRemoved(c)`.
pub open spec fn spec_is_removed<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    c: SpecRegEntry,
) -> bool {
    s.retired_regs.contains(c.reg) || s.removed_entries.contains(c)
}

/// Helper: whether `i` is in an active call (`inCall[i]`).
pub open spec fn spec_reg_in_call<Inst, I>(s: SpecRegistryState<Inst, I>, i: Inst) -> bool {
    s.in_call.dom().contains(i) && s.in_call[i]
}

/// Helper: stack length at `(reg, path)` in `reg_table` (0 if absent).
pub open spec fn spec_stack_len<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    r: SpecRegId,
    p: SpecPath,
) -> nat {
    if s.reg_table.dom().contains(r) && s.reg_table[r].dom().contains(p) {
        s.reg_table[r][p].len()
    } else {
        0
    }
}

/// `Registry.tla` `Init` restricted to registry and step variables.
pub open spec fn spec_registry_init<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    init_reg: SpecRegId,
    init_table: SpecPathTable<I>,
) -> bool {
    &&& s.reg_table =~= Map::empty().insert(init_reg, init_table)
    &&& s.used_regs =~= Set::empty().insert(init_reg)
    &&& s.retired_regs =~= Set::empty()
    &&& s.removed_entries =~= Set::empty()
    &&& s.serving_reg == init_reg
    &&& s.prev_reg.is_none()
    &&& s.trial_reg.is_none()
    &&& s.update_phase == UpdatePhase::Idle
    &&& !s.step_active
    &&& s.step_reg.is_none()
    &&& s.step_call_regs =~= Set::empty()
    &&& s.step_dispatches =~= Set::empty()
    &&& forall|i: Inst| !spec_reg_in_call(s, i)
}

/// `Registry.tla` `Prepare(r)`.
pub open spec fn spec_prepare<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    r: SpecRegId,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Idle
    &&& !pre.used_regs.contains(r)
    &&& post.reg_table == pre.reg_table.insert(r, pre.base_table)
    &&& post.used_regs == pre.used_regs.insert(r)
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == Some(r)
    &&& post.update_phase == UpdatePhase::Preparing
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Register(p, m)`.
pub open spec fn spec_register<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    p: SpecPath,
    m: I,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Preparing
    &&& pre.trial_reg.is_some()
    &&& {
        let tr = pre.trial_reg.unwrap();
        let old_t = if pre.reg_table.dom().contains(tr) { pre.reg_table[tr] } else { Map::empty() };
        let old_stack = if old_t.dom().contains(p) { old_t[p] } else { Seq::empty() };
        post.reg_table == pre.reg_table.insert(tr, old_t.insert(p, old_stack.push(m)))
    }
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `AbortPrepare`.
pub open spec fn spec_abort_prepare<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Preparing
    &&& pre.trial_reg.is_some()
    &&& {
        let tr = pre.trial_reg.unwrap();
        &&& post.reg_table == pre.reg_table.insert(tr, Map::empty())
        &&& post.retired_regs == pre.retired_regs.insert(tr)
    }
    &&& post.used_regs == pre.used_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg.is_none()
    &&& post.update_phase == UpdatePhase::Idle
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Switch` (step boundary, `Hazards = {}`).
pub open spec fn spec_switch<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Preparing
    &&& pre.trial_reg.is_some()
    &&& !pre.step_active
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.prev_reg == Some(pre.serving_reg)
    &&& post.serving_reg == pre.trial_reg.unwrap()
    &&& post.trial_reg.is_none()
    &&& post.update_phase == UpdatePhase::Trial
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Commit`.
pub open spec fn spec_commit<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Trial
    &&& pre.prev_reg.is_some()
    &&& !pre.step_active
    &&& {
        let pr = pre.prev_reg.unwrap();
        &&& post.reg_table == pre.reg_table.insert(pr, Map::empty())
        &&& post.retired_regs == pre.retired_regs.insert(pr)
    }
    &&& post.used_regs == pre.used_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg.is_none()
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == UpdatePhase::Idle
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Rollback` (step boundary, `Hazards = {}`).
pub open spec fn spec_rollback<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Trial
    &&& pre.prev_reg.is_some()
    &&& !pre.step_active
    &&& post.reg_table == pre.reg_table.insert(pre.serving_reg, Map::empty())
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs.insert(pre.serving_reg)
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.prev_reg.unwrap()
    &&& post.prev_reg.is_none()
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == UpdatePhase::Idle
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Unregister(k)` (`Hazards = {}`).
pub open spec fn spec_unregister<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    k: SpecPath,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Idle
    &&& !pre.step_active
    &&& pre.reg_table.dom().contains(pre.serving_reg)
    &&& {
        let t = pre.reg_table[pre.serving_reg];
        let p = spec_best_path(t, k);
        let idx = t[p].len();
        let new_t = if idx > 1 {
            t.insert(p, spec_pop_top(t[p]))
        } else {
            t.remove(p)
        };
        &&& spec_resolves(t, k)
        &&& post.reg_table == pre.reg_table.insert(pre.serving_reg, new_t)
        &&& post.removed_entries == pre.removed_entries.insert(
            SpecRegEntry { reg: pre.serving_reg, path: p, idx }
        )
    }
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `BeginStep`.
pub open spec fn spec_begin_step<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& !pre.step_active
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active
    &&& post.step_reg == Some(pre.serving_reg)
    &&& post.step_call_regs =~= Set::empty()
    &&& post.step_dispatches =~= Set::empty()
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `EndStep`.
pub open spec fn spec_end_step<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.step_active
    &&& forall|i: Inst| !spec_reg_in_call(pre, i)
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& !post.step_active
    &&& post.step_reg.is_none()
    &&& post.step_call_regs =~= Set::empty()
    &&& post.step_dispatches =~= Set::empty()
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Invoke(i, k)`.
pub open spec fn spec_invoke<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    i: Inst,
    k: SpecPath,
) -> bool {
    &&& pre.step_active
    &&& !spec_reg_in_call(pre, i)
    &&& pre.reg_table.dom().contains(pre.serving_reg)
    &&& {
        let t = pre.reg_table[pre.serving_reg];
        let p = spec_best_path(t, k);
        let idx = t[p].len();
        let target = SpecRegEntry { reg: pre.serving_reg, path: p, idx };
        &&& spec_resolves(t, k)
        &&& post.in_call == pre.in_call.insert(i, true)
        &&& post.call_target == pre.call_target.insert(i, Some(target))
        &&& post.step_call_regs == pre.step_call_regs.insert(pre.serving_reg)
        &&& post.step_dispatches == pre.step_dispatches.insert(target)
    }
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `EndCall(i)` effect on step/call tracking variables.
pub open spec fn spec_reg_end_call<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    i: Inst,
) -> bool {
    &&& spec_reg_in_call(pre, i)
    &&& post.in_call == pre.in_call.insert(i, false)
    &&& post.call_target == pre.call_target.insert(i, None)
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.base_table == pre.base_table
}

/// Disjunction of all `Registry.tla` registry and step-boundary actions (plus stuttering).
pub open spec fn spec_registry_next<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    ||| post == pre
    ||| (exists|r: SpecRegId| spec_prepare(pre, post, r))
    ||| (exists|p: SpecPath, m: I| spec_register(pre, post, p, m))
    ||| spec_abort_prepare(pre, post)
    ||| spec_switch(pre, post)
    ||| spec_commit(pre, post)
    ||| spec_rollback(pre, post)
    ||| (exists|k: SpecPath| spec_unregister(pre, post, k))
    ||| spec_begin_step(pre, post)
    ||| spec_end_step(pre, post)
    ||| (exists|i: Inst, k: SpecPath| spec_invoke(pre, post, i, k))
    ||| (exists|i: Inst| spec_reg_end_call(pre, post, i))
}

/// R3 (`RegistrySafety.tla` `R3_StepSingleRegistry`): every call in a step resolves in `step_reg`.
pub open spec fn r3_step_single_registry<Inst, I>(s: SpecRegistryState<Inst, I>) -> bool {
    s.step_active ==> (
        s.step_reg == Some(s.serving_reg)
        && forall|r: SpecRegId| s.step_call_regs.contains(r) ==> Some(r) == s.step_reg
    )
}

/// R4 (`RegistrySafety.tla` `R4_NoRemovedCall`): no active call or step dispatch reaches a
/// retired registry or unregistered entry.
pub open spec fn r4_no_removed_call<Inst, I>(s: SpecRegistryState<Inst, I>) -> bool {
    &&& forall|i: Inst| spec_reg_in_call(s, i) ==>
        s.call_target.dom().contains(i)
        && s.call_target[i].is_some()
        && !spec_is_removed(s, s.call_target[i].unwrap())
    &&& forall|c: SpecRegEntry| s.step_dispatches.contains(c) ==> !spec_is_removed(s, c)
}

/// Witness predicate for R5: removing the top entry at `p` leaves every previously resolving
/// key resolving unless `p` was its most specific match and covered nothing beneath it.
pub open spec fn spec_r5_witness<I>(
    old_t: SpecPathTable<I>,
    new_t: SpecPathTable<I>,
    p: SpecPath,
) -> bool {
    forall|x: SpecPath| spec_resolves(old_t, x) ==> (
        spec_resolves(new_t, x)
        || (spec_best_path(old_t, x) =~= p && !spec_has_covered(old_t, p))
    )
}

/// R5 (`RegistrySafety.tla` `UnregisterAction` / `R5_UnregisterFallback`): whenever `unregister`
/// removes an entry, every key that resolved before still resolves afterward unless the removed
/// entry was its most specific match and covered nothing beneath it.
pub open spec fn r5_unregister_fallback<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    !(post.removed_entries =~= pre.removed_entries) ==> {
        &&& pre.reg_table.dom().contains(pre.serving_reg)
        &&& post.reg_table.dom().contains(post.serving_reg)
        &&& exists|p: SpecPath|
            #[trigger] spec_r5_witness(
                pre.reg_table[pre.serving_reg],
                post.reg_table[post.serving_reg],
                p,
            )
    }
}

/// Inductive invariant matching `RegistryInductive.tla` (`RegInv /\ StepInv`).
pub open spec fn spec_registry_inv<Inst, I>(s: SpecRegistryState<Inst, I>) -> bool {
    // RegInv
    &&& s.used_regs.contains(s.serving_reg)
    &&& !s.retired_regs.contains(s.serving_reg)
    &&& s.reg_table.dom().contains(s.serving_reg)
    &&& s.retired_regs.subset_of(s.used_regs)
    &&& (s.update_phase == UpdatePhase::Idle ==> s.prev_reg.is_none() && s.trial_reg.is_none())
    &&& (s.update_phase == UpdatePhase::Preparing ==> {
        &&& s.prev_reg.is_none()
        &&& s.trial_reg.is_some()
        &&& s.used_regs.contains(s.trial_reg.unwrap())
        &&& s.trial_reg.unwrap() != s.serving_reg
        &&& !s.retired_regs.contains(s.trial_reg.unwrap())
        &&& s.reg_table.dom().contains(s.trial_reg.unwrap())
    })
    &&& (s.update_phase == UpdatePhase::Trial ==> {
        &&& s.trial_reg.is_none()
        &&& s.prev_reg.is_some()
        &&& s.used_regs.contains(s.prev_reg.unwrap())
        &&& s.prev_reg.unwrap() != s.serving_reg
        &&& !s.retired_regs.contains(s.prev_reg.unwrap())
        &&& s.reg_table.dom().contains(s.prev_reg.unwrap())
    })
    &&& forall|c: SpecRegEntry| s.removed_entries.contains(c) ==> {
        &&& s.used_regs.contains(c.reg)
        &&& ((c.reg == s.serving_reg || Some(c.reg) == s.prev_reg) ==>
                c.idx > spec_stack_len(s, c.reg, c.path))
        &&& (s.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != s.trial_reg)
    }
    // StepInv
    &&& (s.step_active ==> (
        s.step_reg == Some(s.serving_reg)
        && forall|r: SpecRegId| s.step_call_regs.contains(r) ==> Some(r) == s.step_reg
    ))
    &&& (!s.step_active ==> (
        s.step_reg.is_none()
        && s.step_call_regs =~= Set::empty()
        && s.step_dispatches =~= Set::empty()
        && forall|i: Inst| !spec_reg_in_call(s, i)
    ))
    &&& forall|i: Inst| spec_reg_in_call(s, i) ==> (
        s.step_active
        && s.call_target.dom().contains(i)
        && s.call_target[i].is_some()
        && s.step_dispatches.contains(s.call_target[i].unwrap())
    )
    &&& forall|c: SpecRegEntry| s.step_dispatches.contains(c) ==> (
        Some(c.reg) == s.step_reg
        && !spec_is_removed(s, c)
    )
}

/// Initiation: `spec_registry_init ==> spec_registry_inv`.
pub proof fn lemma_registry_init_inv<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    init_reg: SpecRegId,
    init_table: SpecPathTable<I>,
)
    requires
        spec_registry_init(s, init_reg, init_table),
    ensures
        spec_registry_inv(s),
{
}

/// Safety implication: `spec_registry_inv ==> R3_StepSingleRegistry && R4_NoRemovedCall`.
pub proof fn lemma_registry_inv_implies_r3_r4<Inst, I>(s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(s),
    ensures
        r3_step_single_registry(s),
        r4_no_removed_call(s),
{
}

/// Action property R5 for `spec_unregister`.
pub proof fn lemma_unregister_implies_r5<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    k: SpecPath,
)
    requires
        spec_registry_inv(pre),
        spec_unregister(pre, post, k),
    ensures
        r5_unregister_fallback(pre, post),
{
    let t = pre.reg_table[pre.serving_reg];
    lemma_best_path_prop_unique(t, k, spec_best_path(t, k));
    let best = spec_best_path(t, k);
    let new_t = post.reg_table[post.serving_reg];
    lemma_pop_table_r5(t, new_t, best);
    assert(spec_r5_witness(t, new_t, best));
}

/// Inductive step: every action in `spec_registry_next` preserves `spec_registry_inv` and R5.
pub proof fn lemma_registry_next_preserves_inv<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
)
    requires
        spec_registry_inv(pre),
        spec_registry_next(pre, post),
    ensures
        spec_registry_inv(post),
        r5_unregister_fallback(pre, post),
{
    if post == pre {
        return;
    }
    if exists|r: SpecRegId| spec_prepare(pre, post, r) {
        let r = choose|r: SpecRegId| spec_prepare(pre, post, r);
        assert forall|i: Inst| spec_reg_in_call(post, i) <==> spec_reg_in_call(pre, i) by {};
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(pre.used_regs.contains(c.reg));
            assert(c.reg != r);
            if c.reg == post.serving_reg || Some(c.reg) == post.prev_reg {
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if exists|p: SpecPath, m: I| spec_register(pre, post, p, m) {
        let (p, m) = choose|p: SpecPath, m: I| spec_register(pre, post, p, m);
        let tr = pre.trial_reg.unwrap();
        assert(tr != pre.serving_reg);
        assert forall|i: Inst| spec_reg_in_call(post, i) <==> spec_reg_in_call(pre, i) by {};
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(c.reg != tr);
            if c.reg == post.serving_reg || Some(c.reg) == post.prev_reg {
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_abort_prepare(pre, post) {
        let tr = pre.trial_reg.unwrap();
        assert(tr != pre.serving_reg);
        assert forall|i: Inst| spec_reg_in_call(post, i) <==> spec_reg_in_call(pre, i) by {};
        assert forall|c: SpecRegEntry| post.step_dispatches.contains(c) implies !spec_is_removed(post, c) by {
            assert(Some(c.reg) == pre.step_reg);
            assert(c.reg == pre.serving_reg);
            assert(c.reg != tr);
            assert(!spec_is_removed(pre, c));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(c.reg != tr);
            if c.reg == post.serving_reg {
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_switch(pre, post) {
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(Some(c.reg) != pre.trial_reg);
            assert(c.reg != post.serving_reg);
            if Some(c.reg) == post.prev_reg {
                assert(c.reg == pre.serving_reg);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_commit(pre, post) {
        let pr = pre.prev_reg.unwrap();
        assert(pr != pre.serving_reg);
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            if c.reg == post.serving_reg {
                assert(c.reg != pr);
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_rollback(pre, post) {
        let pr = pre.prev_reg.unwrap();
        assert(pr != pre.serving_reg);
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            if c.reg == post.serving_reg {
                assert(Some(c.reg) == pre.prev_reg);
                assert(c.reg != pre.serving_reg);
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if exists|k: SpecPath| spec_unregister(pre, post, k) {
        let k = choose|k: SpecPath| spec_unregister(pre, post, k);
        let t = pre.reg_table[pre.serving_reg];
        lemma_best_path_prop_unique(t, k, spec_best_path(t, k));
        let best = spec_best_path(t, k);
        let idx = t[best].len();
        lemma_unregister_implies_r5(pre, post, k);
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            if c == (SpecRegEntry { reg: pre.serving_reg, path: best, idx }) {
                assert(spec_stack_len(post, pre.serving_reg, best) == idx - 1);
                assert(c.idx > spec_stack_len(post, c.reg, c.path));
            } else {
                assert(pre.removed_entries.contains(c));
                if c.reg == post.serving_reg {
                    assert(spec_stack_len(post, c.reg, c.path) <= spec_stack_len(pre, c.reg, c.path));
                }
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_begin_step(pre, post) {
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert(spec_registry_inv(post));
    } else if spec_end_step(pre, post) {
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert(spec_registry_inv(post));
    } else if exists|i: Inst, k: SpecPath| spec_invoke(pre, post, i, k) {
        let (i, k) = choose|i: Inst, k: SpecPath| spec_invoke(pre, post, i, k);
        let t = pre.reg_table[pre.serving_reg];
        lemma_best_path_prop_unique(t, k, spec_best_path(t, k));
        let p = spec_best_path(t, k);
        let idx = t[p].len();
        let target = SpecRegEntry { reg: pre.serving_reg, path: p, idx };
        assert(!spec_is_removed(pre, target)) by {
            assert(!pre.retired_regs.contains(pre.serving_reg));
            if pre.removed_entries.contains(target) {
                assert(target.idx > spec_stack_len(pre, pre.serving_reg, p));
                assert(spec_stack_len(pre, pre.serving_reg, p) == idx);
                assert(false);
            }
        };
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert forall|j: Inst| spec_reg_in_call(post, j) implies (
            post.step_active
            && post.call_target.dom().contains(j)
            && post.call_target[j].is_some()
            && post.step_dispatches.contains(post.call_target[j].unwrap())
        ) by {
            if j == i {
                assert(post.call_target[i] == Some(target));
            } else {
                assert(spec_reg_in_call(pre, j));
                assert(post.call_target[j] == pre.call_target[j]);
            }
        };
        assert(spec_registry_inv(post));
    } else {
        assert(exists|i: Inst| spec_reg_end_call(pre, post, i));
        let i = choose|i: Inst| spec_reg_end_call(pre, post, i);
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert forall|j: Inst| spec_reg_in_call(post, j) implies (
            post.step_active
            && post.call_target.dom().contains(j)
            && post.call_target[j].is_some()
            && post.step_dispatches.contains(post.call_target[j].unwrap())
        ) by {
            assert(j != i);
            assert(spec_reg_in_call(pre, j));
            assert(post.call_target[j] == pre.call_target[j]);
        };
        assert(spec_registry_inv(post));
    }
}

// ===========================================================================
// Refinement lemmas: concrete `Registry<I>` & `Binding<Registry<I>>` -> TLA+
// ===========================================================================

/// Abstraction predicate tying a `Binding<Registry<I>>` to a `SpecRegistryState<Inst, I>`
/// for a fixed interface `iface`.
pub open spec fn binding_refines_spec<Inst, I>(
    binding: &Binding<Registry<I>>,
    s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> bool {
    &&& s.reg_table.dom().contains(s.serving_reg)
    &&& binding.serving_spec().view_interface(iface) =~= s.reg_table[s.serving_reg]
    &&& match binding.kept_spec() {
        Some(kept) => s.update_phase == UpdatePhase::Trial
            && s.prev_reg.is_some()
            && s.reg_table.dom().contains(s.prev_reg.unwrap())
            && kept.view_interface(iface) =~= s.reg_table[s.prev_reg.unwrap()],
        None => s.prev_reg.is_none(),
    }
    &&& match binding.prepared_spec() {
        Some(prep) => s.update_phase == UpdatePhase::Preparing
            && s.trial_reg.is_some()
            && s.reg_table.dom().contains(s.trial_reg.unwrap())
            && prep.view_interface(iface) =~= s.reg_table[s.trial_reg.unwrap()],
        None => s.trial_reg.is_none(),
    }
}

/// Refinement: `Binding::prepare` on an idle binding performs `spec_prepare`.
pub proof fn lemma_binding_refines_prepare<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    new_reg_id: SpecRegId,
    candidate: Registry<I>,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Idle,
        !pre_s.used_regs.contains(new_reg_id),
        candidate.view_interface(iface) =~= pre_s.base_table,
        post_b.serving_spec() == pre_b.serving_spec(),
        post_b.kept_spec() == pre_b.kept_spec(),
        post_b.prepared_spec() == Some(candidate),
    ensures
        spec_prepare(pre_s, post_s, new_reg_id),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(new_reg_id, pre_s.base_table),
        used_regs: pre_s.used_regs.insert(new_reg_id),
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: Some(new_reg_id),
        update_phase: UpdatePhase::Preparing,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(new_reg_id != pre_s.serving_reg);
    assert(spec_prepare(pre_s, post_s, new_reg_id));
    post_s
}

/// Refinement: `Registry::register` on the prepared side performs `spec_register`.
pub proof fn lemma_registry_refines_register<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    key: SpecPath,
    imp: I,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Preparing,
        pre_b.prepared_spec().is_some(),
        post_b.serving_spec() == pre_b.serving_spec(),
        post_b.kept_spec() == pre_b.kept_spec(),
        post_b.prepared_spec().is_some(),
        ({
            let old_t = pre_b.prepared_spec().unwrap().view_interface(iface);
            let old_stack = if old_t.dom().contains(key) { old_t[key] } else { Seq::empty() };
            post_b.prepared_spec().unwrap().view_interface(iface) =~=
                old_t.insert(key, old_stack.push(imp))
        }),
    ensures
        spec_register(pre_s, post_s, key, imp),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let tr = pre_s.trial_reg.unwrap();
    let old_t = pre_s.reg_table[tr];
    let old_stack = if old_t.dom().contains(key) { old_t[key] } else { Seq::empty() };
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(tr, old_t.insert(key, old_stack.push(imp))),
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: pre_s.trial_reg,
        update_phase: pre_s.update_phase,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_register(pre_s, post_s, key, imp));
    post_s
}

/// Refinement: `Binding::switch` at a step boundary performs `spec_switch`.
pub proof fn lemma_binding_refines_switch<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Preparing,
        !pre_s.step_active,
        pre_b.kept_spec().is_none(),
        pre_b.prepared_spec().is_some(),
        post_b.serving_spec() == pre_b.prepared_spec().unwrap(),
        post_b.kept_spec() == Some(pre_b.serving_spec()),
        post_b.prepared_spec().is_none(),
    ensures
        spec_switch(pre_s, post_s),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table,
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.trial_reg.unwrap(),
        prev_reg: Some(pre_s.serving_reg),
        trial_reg: None,
        update_phase: UpdatePhase::Trial,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_switch(pre_s, post_s));
    post_s
}

/// Refinement: `Binding::commit` at a step boundary performs `spec_commit`.
pub proof fn lemma_binding_refines_commit<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Trial,
        !pre_s.step_active,
        pre_b.kept_spec().is_some(),
        post_b.serving_spec() == pre_b.serving_spec(),
        post_b.prepared_spec() == pre_b.prepared_spec(),
        post_b.kept_spec().is_none(),
    ensures
        spec_commit(pre_s, post_s),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let pr = pre_s.prev_reg.unwrap();
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(pr, Map::empty()),
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs.insert(pr),
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: None,
        trial_reg: pre_s.trial_reg,
        update_phase: UpdatePhase::Idle,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_commit(pre_s, post_s));
    post_s
}

/// Refinement: `Binding::rollback` during a trial performs `spec_rollback`;
/// during preparation performs `spec_abort_prepare`.
pub proof fn lemma_binding_refines_rollback<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Trial || pre_s.update_phase == UpdatePhase::Preparing,
        pre_s.update_phase == UpdatePhase::Trial ==> (
            !pre_s.step_active
            && pre_b.kept_spec().is_some()
            && post_b.serving_spec() == pre_b.kept_spec().unwrap()
            && post_b.kept_spec().is_none()
            && post_b.prepared_spec() == pre_b.prepared_spec()
        ),
        pre_s.update_phase == UpdatePhase::Preparing ==> (
            pre_b.kept_spec().is_none()
            && pre_b.prepared_spec().is_some()
            && post_b.serving_spec() == pre_b.serving_spec()
            && post_b.kept_spec().is_none()
            && post_b.prepared_spec().is_none()
        ),
    ensures
        pre_s.update_phase == UpdatePhase::Trial ==> spec_rollback(pre_s, post_s),
        pre_s.update_phase == UpdatePhase::Preparing ==> spec_abort_prepare(pre_s, post_s),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    if pre_s.update_phase == UpdatePhase::Trial {
        let post_s = SpecRegistryState {
            reg_table: pre_s.reg_table.insert(pre_s.serving_reg, Map::empty()),
            used_regs: pre_s.used_regs,
            retired_regs: pre_s.retired_regs.insert(pre_s.serving_reg),
            removed_entries: pre_s.removed_entries,
            serving_reg: pre_s.prev_reg.unwrap(),
            prev_reg: None,
            trial_reg: pre_s.trial_reg,
            update_phase: UpdatePhase::Idle,
            step_active: pre_s.step_active,
            step_reg: pre_s.step_reg,
            step_call_regs: pre_s.step_call_regs,
            step_dispatches: pre_s.step_dispatches,
            in_call: pre_s.in_call,
            call_target: pre_s.call_target,
            base_table: pre_s.base_table,
        };
        assert(spec_rollback(pre_s, post_s));
        post_s
    } else {
        let tr = pre_s.trial_reg.unwrap();
        let post_s = SpecRegistryState {
            reg_table: pre_s.reg_table.insert(tr, Map::empty()),
            used_regs: pre_s.used_regs,
            retired_regs: pre_s.retired_regs.insert(tr),
            removed_entries: pre_s.removed_entries,
            serving_reg: pre_s.serving_reg,
            prev_reg: pre_s.prev_reg,
            trial_reg: None,
            update_phase: UpdatePhase::Idle,
            step_active: pre_s.step_active,
            step_reg: pre_s.step_reg,
            step_call_regs: pre_s.step_call_regs,
            step_dispatches: pre_s.step_dispatches,
            in_call: pre_s.in_call,
            call_target: pre_s.call_target,
            base_table: pre_s.base_table,
        };
        assert(spec_abort_prepare(pre_s, post_s));
        post_s
    }
}

/// Refinement: `Registry::unregister` on the serving table performs `spec_unregister`.
pub proof fn lemma_registry_refines_unregister<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    key: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Idle,
        !pre_s.step_active,
        post_b.prepared_spec() == pre_b.prepared_spec(),
        post_b.kept_spec() == pre_b.kept_spec(),
        ({
            let old_t = pre_b.serving_spec().view_interface(iface);
            let new_t = post_b.serving_spec().view_interface(iface);
            let best = spec_best_path(old_t, key);
            &&& spec_resolves(old_t, key)
            &&& if old_t[best].len() > 1 {
                new_t =~= old_t.insert(best, spec_pop_top(old_t[best]))
            } else {
                new_t =~= old_t.remove(best)
            }
        }),
    ensures
        spec_unregister(pre_s, post_s, key),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let t = pre_s.reg_table[pre_s.serving_reg];
    lemma_best_path_prop_unique(t, key, spec_best_path(t, key));
    let best = spec_best_path(t, key);
    let idx = t[best].len();
    let new_t = if idx > 1 {
        t.insert(best, spec_pop_top(t[best]))
    } else {
        t.remove(best)
    };
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(pre_s.serving_reg, new_t),
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries.insert(
            SpecRegEntry { reg: pre_s.serving_reg, path: best, idx }
        ),
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: pre_s.trial_reg,
        update_phase: pre_s.update_phase,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_unregister(pre_s, post_s, key));
    post_s
}

/// Refinement: resolving on the serving registry during an active step performs `spec_invoke`.
pub proof fn lemma_registry_refines_invoke<Inst, I>(
    binding: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    inst: Inst,
    key: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(binding, pre_s, iface),
        pre_s.step_active,
        !spec_reg_in_call(pre_s, inst),
        spec_resolves(binding.serving_spec().view_interface(iface), key),
    ensures
        spec_invoke(pre_s, post_s, inst, key),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(binding, post_s, iface),
{
    let t = pre_s.reg_table[pre_s.serving_reg];
    let p = spec_best_path(t, key);
    let idx = t[p].len();
    let target = SpecRegEntry { reg: pre_s.serving_reg, path: p, idx };
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table,
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: pre_s.trial_reg,
        update_phase: pre_s.update_phase,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs.insert(pre_s.serving_reg),
        step_dispatches: pre_s.step_dispatches.insert(target),
        in_call: pre_s.in_call.insert(inst, true),
        call_target: pre_s.call_target.insert(inst, Some(target)),
        base_table: pre_s.base_table,
    };
    assert(spec_invoke(pre_s, post_s, inst, key));
    post_s
}

} // verus!
