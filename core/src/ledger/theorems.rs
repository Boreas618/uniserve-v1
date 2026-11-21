//! The five theorems of `specs/ownership.md` §4.10, proved over the ledger's specification.
//!
//! - **Theorem 1 (plugin independence)**, [`theorem_plugin_independence`]: for any specification
//!   `S` whose decision points admit every rearrangement built from the candidates they lend,
//!   every behaviour of the system that lets a plugin resolve the decision points (any plugin:
//!   nothing is assumed of how it chooses) is a behaviour of `S`, so every invariant of `S` holds
//!   whatever the plugin. [`theorem_ledger_plugin_independence`] instantiates it for the ledger,
//!   whose decision answers are its `Rearrange` inputs, and [`lemma_runs_are_plugged`] shows that
//!   every sequence of the machine's steps is such a behaviour. A plugin answers through
//!   [`Loan::rearrange`](super::Loan::rearrange), which lends the loan's resources as the
//!   [`Candidates`](crate::decision::Candidates) of one branded decision and takes back
//!   [`Pick`](crate::decision::Pick)s of them: by the brand's parametricity its answer is built
//!   from the lent candidates, which is the premise the theorem states as `lent(s, c)`.
//! - **Theorem 2 (isolation)**, [`theorem_isolation`]: every action of every party is authorised
//!   by a fragment the party holds when it acts.
//! - **Theorem 3 (composition in space)**, [`theorem_composition_in_space`]: parties holding
//!   disjoint fragments that each preserve validity whatever the others hold preserve it together.
//! - **Theorem 4 (composition in time)**, [`theorem_composition_in_time`]: the implementation at a
//!   mount point is replaced only after every fragment lent at it has returned.
//! - **Theorem 5 (reclamation)**, [`theorem_reclamation`]: fragments return exactly at the end of
//!   their loan's term, by return or by evidence of the borrower's end (a timeout ends nothing),
//!   and a loan that ended is never live again, so nothing its borrower sends late reaches a
//!   resource.

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::algebra::ResourceAlgebra;
#[cfg(verus_keep_ghost)]
use vstd::resource::relations::{incl, lemma_incl_transitive};

// Everything here is proof: an ordinary build erases it, and with it every use of these.
#[cfg(verus_keep_ghost)]
use super::algebra::*;
#[cfg(verus_keep_ghost)]
use super::machine::*;
#[cfg(verus_keep_ghost)]
use super::model::*;

verus! {

// ---------------------------------------------------------------------------
// Every step preserves the invariant
// ---------------------------------------------------------------------------

/// The ledger's invariant is an inductive invariant of its specification: every step, accepted or
/// refused, keeps it.
pub proof fn lemma_step_inv(pre: Ledger, post: Ledger, input: Input)
    requires
        inv(pre.model()),
        step(pre, post, input),
    ensures
        inv(post.model()),
{
    let m = pre.model();
    match input {
        Input::Draw { quota, resource, kind, amount } => {
            if can_draw(m, quota, resource, amount) {
                lemma_draw(m, quota, resource, kind, amount);
            }
        },
        Input::Free { resource } => {
            if can_free(m, resource) {
                lemma_free(m, resource);
            }
        },
        Input::Lend { holder, term, share, items } => {
            if can_lend(m, share, items@) {
                lemma_lend(m, holder, term, share, items@);
            }
        },
        Input::Commit { resource, name } => {
            if can_commit(m, resource) {
                lemma_set_content(m, resource, Element::Excl(Content::Named(name)));
            }
        },
        Input::Publish { resource } => {
            if can_publish(m, resource) {
                lemma_set_content(
                    m,
                    resource,
                    Element::Frac(WHOLE, value_of(m.resources[resource].content)),
                );
            }
        },
        Input::Reclaim { resource } => {
            if can_reclaim(m, resource) {
                lemma_set_content(
                    m,
                    resource,
                    Element::Excl(value_of(m.resources[resource].content)),
                );
            }
        },
        Input::Mount { point, implementation } => {
            if can_mount(m, point) {
                lemma_mount(m, point, implementation);
            }
        },
        Input::Unmount { point } => {
            if can_unmount(m, point) {
                lemma_unmount(m, point);
            }
        },
        Input::Act(_) => {},
        Input::Return(x) => {
            if m.loans.contains_key(x.spec_generation()) {
                lemma_ended(m, x.spec_generation(), false, Map::empty(), false);
            }
        },
        Input::Rearrange(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(
                m,
                g,
                x.spec_picks(),
            ) {
                lemma_ended(m, g, false, pick_map(x.spec_picks()), false);
            }
        },
        Input::End(e) => {
            let g = e.spec_generation();
            if m.loans.contains_key(g) && evidence_fits(e.spec_status(), m.loans[g].term) {
                lemma_ended(m, g, true, Map::empty(), false);
            }
        },
        Input::Expire(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call {
                lemma_ended(m, g, true, Map::empty(), true);
            }
        },
        Input::TimedOut(_) => {},
    }
}

// ---------------------------------------------------------------------------
// Theorem 1: plugin independence
// ---------------------------------------------------------------------------

// NAME-PENDING: plugged
/// `run` is a behaviour of a system that resolves a specification's decision points with a
/// plugin: each of its steps is a determined step, or a decision point's step `decide(s, c, t)`
/// applying a choice `c` that the decision point lends (`lent(s, c)`: a rearrangement built from
/// its candidates). Nothing is assumed of how the plugin picks its choice: it may depend on
/// anything, keep any state, or be nondeterministic.
pub open spec fn plugged<S, C>(
    run: Seq<S>,
    determined: spec_fn(S, S) -> bool,
    lent: spec_fn(S, C) -> bool,
    decide: spec_fn(S, C, S) -> bool,
) -> bool {
    forall|i: int|
        #![trigger run[i]]
        0 <= i < run.len() - 1 ==> determined(run[i], run[i + 1]) || exists|c: C|
            #[trigger] lent(run[i], c) && decide(run[i], c, run[i + 1])
}

proof fn lemma_invariant_along<S>(
    spec: spec_fn(S, S) -> bool,
    property: spec_fn(S) -> bool,
    run: Seq<S>,
    i: int,
)
    requires
        0 <= i < run.len(),
        property(run[0]),
        forall|j: int| #![trigger run[j]] 0 <= j < run.len() - 1 ==> spec(run[j], run[j + 1]),
        forall|s: S, t: S| property(s) && #[trigger] spec(s, t) ==> property(t),
    ensures
        property(run[i]),
    decreases i,
{
    if i > 0 {
        lemma_invariant_along(spec, property, run, i - 1);
        let j = i - 1;
        assert(spec(run[j], run[j + 1]));
        assert(j + 1 == i);
    }
}

/// **Theorem 1 (plugin independence).** Let `spec` be a specification whose determined steps
/// (`determined`) are its steps, and whose decision points admit every rearrangement built from
/// the candidates they lend (Definition 4). Then every behaviour of the system in which a plugin
/// resolves the decision points is a behaviour of `spec`, and every invariant of `spec` holds on
/// it, for every plugin.
pub proof fn theorem_plugin_independence<S, C>(
    spec: spec_fn(S, S) -> bool,
    determined: spec_fn(S, S) -> bool,
    lent: spec_fn(S, C) -> bool,
    decide: spec_fn(S, C, S) -> bool,
    property: spec_fn(S) -> bool,
    run: Seq<S>,
)
    requires
        forall|s: S, t: S| #[trigger] determined(s, t) ==> spec(s, t),
        forall|s: S, c: C, t: S| lent(s, c) && #[trigger] decide(s, c, t) ==> spec(s, t),
        forall|s: S, t: S| property(s) && #[trigger] spec(s, t) ==> property(t),
        plugged(run, determined, lent, decide),
        run.len() > 0 ==> property(run[0]),
    ensures
        forall|i: int| #![trigger run[i]] 0 <= i < run.len() - 1 ==> spec(run[i], run[i + 1]),
        forall|i: int| 0 <= i < run.len() ==> property(#[trigger] run[i]),
{
    assert forall|i: int| #![trigger run[i]] 0 <= i < run.len() - 1 implies spec(
        run[i],
        run[i + 1],
    ) by {
        if !determined(run[i], run[i + 1]) {
            let c = choose|c: C| #[trigger] lent(run[i], c) && decide(run[i], c, run[i + 1]);
            assert(decide(run[i], c, run[i + 1]));
        }
    }
    assert forall|i: int| 0 <= i < run.len() implies property(#[trigger] run[i]) by {
        lemma_invariant_along(spec, property, run, i);
    }
}

/// The ledger's specification `S`: the step of some input.
pub open spec fn ledger_spec(s: Ledger, t: Ledger) -> bool {
    exists|input: Input| #[trigger] step(s, t, input)
}

/// The ledger's determined steps: every step but an accepted decision's answer (a refused answer
/// changes nothing but the refusals).
pub open spec fn ledger_determined(s: Ledger, t: Ledger) -> bool {
    exists|input: Input| #[trigger] step(s, t, input) && (input is Rearrange ==> refused(s, t))
}

/// What a decision point of the ledger lends: the rearrangements built from the candidates of a
/// live decision loan `c.0` — picks `c.1` each assigning a distinct candidate the loan may
/// rearrange to a resource the loan was lent.
pub open spec fn ledger_lent(s: Ledger, c: (Generation, Seq<(ResourceId, ResourceId)>)) -> bool {
    let m = s.model();
    &&& m.loans.contains_key(c.0)
    &&& m.loans[c.0].term == Term::Call
    &&& valid_picks(m, c.0, c.1)
}

/// The ledger's step that applies a decision's answer `c`.
pub open spec fn ledger_decide(
    s: Ledger,
    c: (Generation, Seq<(ResourceId, ResourceId)>),
    t: Ledger,
) -> bool {
    exists|x: Rearrangement|
        x.spec_generation() == c.0 && x.spec_picks() == c.1 && #[trigger] step(
            s,
            t,
            Input::Rearrange(x),
        )
}

/// Every rearrangement built from the candidates a decision point lends is an `S`-successor: the
/// ledger applies it (never refuses it), and the state it gives keeps the invariant.
pub proof fn lemma_decisions_are_successors(
    s: Ledger,
    c: (Generation, Seq<(ResourceId, ResourceId)>),
    t: Ledger,
)
    requires
        ledger_lent(s, c),
        ledger_decide(s, c, t),
    ensures
        ledger_spec(s, t),
        t.model() == ended(s.model(), c.0, false, pick_map(c.1), false),
        inv(s.model()) ==> inv(t.model()),
{
    let x = choose|x: Rearrangement|
        x.spec_generation() == c.0 && x.spec_picks() == c.1 && #[trigger] step(
            s,
            t,
            Input::Rearrange(x),
        );
    if inv(s.model()) {
        lemma_step_inv(s, t, Input::Rearrange(x));
    }
}

/// Every step of the ledger machine is a determined step or a decision point's step applying a
/// rearrangement built from the lent candidates: every run of the machine, whatever its plugins
/// answered, is a [`plugged`] behaviour.
pub proof fn lemma_runs_are_plugged(s: Ledger, t: Ledger, input: Input)
    requires
        step(s, t, input),
    ensures
        ledger_determined(s, t) || exists|c: (Generation, Seq<(ResourceId, ResourceId)>)|
            #[trigger] ledger_lent(s, c) && ledger_decide(s, c, t),
{
    match input {
        Input::Rearrange(x) => {
            let c = (x.spec_generation(), x.spec_picks());
            if ledger_lent(s, c) {
                assert(ledger_decide(s, c, t));
            } else {
                assert(ledger_determined(s, t));
            }
        },
        _ => {
            assert(ledger_determined(s, t));
        },
    }
}

/// **Theorem 1 for the ledger.** Whatever the plugins at its decision points answer, every
/// behaviour of the ledger is a behaviour of its specification and keeps its invariant.
pub proof fn theorem_ledger_plugin_independence(run: Seq<Ledger>)
    requires
        plugged(
            run,
            |s: Ledger, t: Ledger| ledger_determined(s, t),
            |s: Ledger, c: (Generation, Seq<(ResourceId, ResourceId)>)| ledger_lent(s, c),
            |s: Ledger, c: (Generation, Seq<(ResourceId, ResourceId)>), t: Ledger|
                ledger_decide(s, c, t),
        ),
        run.len() > 0 ==> inv(run[0].model()),
    ensures
        forall|i: int| #![trigger run[i]] 0 <= i < run.len() - 1 ==> ledger_spec(run[i], run[i + 1]),
        forall|i: int| 0 <= i < run.len() ==> inv(#[trigger] run[i].model()),
{
    let spec = |s: Ledger, t: Ledger| ledger_spec(s, t);
    let determined = |s: Ledger, t: Ledger| ledger_determined(s, t);
    let lent = |s: Ledger, c: (Generation, Seq<(ResourceId, ResourceId)>)| ledger_lent(s, c);
    let decide = |s: Ledger, c: (Generation, Seq<(ResourceId, ResourceId)>), t: Ledger|
        ledger_decide(s, c, t);
    let property = |s: Ledger| inv(s.model());
    assert forall|s: Ledger, t: Ledger| #[trigger] determined(s, t) implies spec(s, t) by {
        let input = choose|input: Input|
            #[trigger] step(s, t, input) && (input is Rearrange ==> refused(s, t));
        assert(step(s, t, input));
    }
    assert forall|s: Ledger, c: (Generation, Seq<(ResourceId, ResourceId)>), t: Ledger|
        lent(s, c) && #[trigger] decide(s, c, t) implies spec(s, t) by {
        lemma_decisions_are_successors(s, c, t);
    }
    assert forall|s: Ledger, t: Ledger| property(s) && #[trigger] spec(s, t) implies property(
        t,
    ) by {
        let input = choose|input: Input| #[trigger] step(s, t, input);
        lemma_step_inv(s, t, input);
    }
    theorem_plugin_independence(spec, determined, lent, decide, property, run);
    assert forall|i: int| 0 <= i < run.len() implies inv(#[trigger] run[i].model()) by {
        assert(property(run[i]));
    }
}

// ---------------------------------------------------------------------------
// What ending a loan changes
// ---------------------------------------------------------------------------

// NAME-PENDING: ended_loan
/// The loan a step ends, if it ends one: its borrower's return, a decision's accepted answer,
/// evidence of its borrower's end, or a call's expiry.
pub open spec fn ended_loan(m: Model, input: Input) -> Option<Generation> {
    match input {
        Input::Return(x) => if m.loans.contains_key(x.spec_generation()) {
            Some(x.spec_generation())
        } else {
            None
        },
        Input::Rearrange(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(
                m,
                g,
                x.spec_picks(),
            ) {
                Some(g)
            } else {
                None
            }
        },
        Input::End(e) => {
            let g = e.spec_generation();
            if m.loans.contains_key(g) && evidence_fits(e.spec_status(), m.loans[g].term) {
                Some(g)
            } else {
                None
            }
        },
        Input::Expire(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call {
                Some(g)
            } else {
                None
            }
        },
        _ => None,
    }
}

// NAME-PENDING: core_holds
/// No share or whole of `r` is lent out in `m` except shares of the loan `ending` (the core holds
/// the whole of `r`'s content once that loan's fragments have returned).
pub open spec fn core_holds(m: Model, r: ResourceId, ending: Option<Generation>) -> bool {
    forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) && k.1 == r && m.fragments[k].access != Access::Rearrange
            ==> ending == Some(k.0) && m.fragments[k].access == Access::Share
}

/// Nothing of `r`'s content is lent out when its record lends nothing.
pub proof fn lemma_no_content_lent(m: Model, r: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(r),
        m.resources[r].lent == Element::<Content>::Unit,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger]
            m.fragments.contains_key(k) && k.1 == r ==> m.fragments[k].access == Access::Rearrange,
{
    assert(record_valid(m, r));
    let parts = content_parts(m.fragments, r);
    assert forall|k: (Generation, ResourceId)| parts.contains_key(k) implies parts[k]
        != Element::<Content>::Unit by {
        assert(fragment_valid(m, k));
    }
    lemma_combine_nothing(parts);
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) && k.1 == r implies m.fragments[k].access
        == Access::Rearrange by {
        assert(fragment_valid(m, k));
        if m.fragments[k].access != Access::Rearrange {
            assert(parts.contains_key(k));
        }
    }
}

/// A mount point is lent only as shares, so one whose record lends nothing has no fragment out.
pub proof fn lemma_mount_point_whole(m: Model, p: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(p),
        m.resources[p].kind == Kind::MountPoint,
        m.resources[p].lent == Element::<Content>::Unit,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != p,
{
    lemma_no_content_lent(m, p);
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) implies k.1
        != p by {
        assert(fragment_valid(m, k));
        if k.1 == p {
            assert(m.fragments[k].access == Access::Rearrange);
        }
    }
}

/// Ending loan `g` removes exactly its fragments and forgets it; a resource's content changes only
/// if `g` held its whole, or if it is the mount point `g` held a share of and falls back once the
/// core holds it whole; an assignment changes only if `g` held the right to rearrange it and the
/// answer picked it.
pub proof fn lemma_ended_effect(
    m: Model,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
)
    requires
        inv(m),
        m.loans.contains_key(g),
    ensures
        ({
            let n = ended(m, g, fault, picks, expire);
            &&& n.resources.dom() == m.resources.dom()
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                n.fragments.contains_key(k) <==> (m.fragments.contains_key(k) && k.0 != g)
            &&& n.loans.dom() == m.loans.dom().remove(g)
            &&& n.next == m.next
            &&& forall|r: ResourceId| #[trigger]
                m.resources.contains_key(r) && n.resources[r].content != m.resources[r].content
                    ==> (m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access
                    == Access::Whole) || (m.resources[r].kind == Kind::MountPoint && core_holds(
                    m,
                    r,
                    Some(g),
                ) && forall|k: (Generation, ResourceId)| #[trigger]
                    n.fragments.contains_key(k) ==> k.1 != r)
            &&& forall|r: ResourceId| #[trigger]
                m.resources.contains_key(r) && n.resources[r].assignment
                    != m.resources[r].assignment ==> m.fragments.contains_key((g, r))
                    && m.fragments[(g, r)].access == Access::Rearrange && picks.contains_key(r)
            &&& forall|r: ResourceId| #[trigger]
                m.resources.contains_key(r) ==> n.resources[r].kind == m.resources[r].kind
        }),
{
    let n = ended(m, g, fault, picks, expire);
    let e = end_all(m, g, fault, picks);
    let mid = close(e, g);
    let mount = m.loans[g].mount;
    assert(loan_valid(m, g));
    lemma_end_all_effect(m, g, fault, picks);
    lemma_end_all(m, g, fault, picks);
    lemma_close(e, g);
    assert(mid.loans.dom() =~= m.loans.dom().remove(g));
    assert forall|r: ResourceId| #[trigger]
        m.resources.contains_key(r) && mid.resources[r].content != m.resources[r].content implies m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access == Access::Whole by {
        if m.fragments.contains_key((g, r)) {
            assert(fragment_valid(m, (g, r)));
        }
    }
    match mount {
        None => {},
        Some(p) => {
            let rec = mid.resources[p];
            if (rec.faulty || expire) && rec.lent == Element::<Content>::Unit {
                lemma_mount_point_whole(mid, p);
                assert forall|k: (Generation, ResourceId)| #[trigger]
                    m.fragments.contains_key(k) && k.1 == p && m.fragments[k].access
                        != Access::Rearrange implies Some(g) == Some(k.0) && m.fragments[k].access
                    == Access::Share by {
                    assert(fragment_valid(m, k));
                    if k.0 != g {
                        assert(mid.fragments.contains_key(k));
                    }
                }
                assert(n.resources.dom() =~= m.resources.dom());
                if rec.depth > 0 {
                    assert(n.loans.dom() =~= m.loans.dom().remove(g));
                }
            } else {
                assert(n.resources.dom() =~= m.resources.dom());
            }
        },
    }
}

// ---------------------------------------------------------------------------
// Theorem 2: isolation
// ---------------------------------------------------------------------------

/// **Theorem 2 (isolation).** Every action of every party is authorised by a fragment the party
/// holds when it acts:
///
/// - an action is allowed only through a fragment of the actor's loan whose access permits it;
/// - a resource's content changes only by the holder of its whole (the borrower of the loan the
///   step ends, which held the whole), or by the core while it holds the whole (nothing lent out
///   but shares of the loan the step ends);
/// - a resource's assignment is rearranged only by the decision holding the right to rearrange it;
/// - a resource is destroyed only while nothing of it is lent out.
pub proof fn theorem_isolation(pre: Ledger, post: Ledger, input: Input)
    requires
        inv(pre.model()),
        step(pre, post, input),
    ensures
        forall|a: Action|
            input == Input::Act(a) && !refused(pre, post) ==> allowed(
                pre.model(),
                a.spec_holder(),
                a.spec_generation(),
                a.spec_resource(),
                a.spec_access(),
            ),
        forall|r: ResourceId| #[trigger]
            pre.model().resources.contains_key(r) && post.model().resources.contains_key(r)
                && post.model().resources[r].content != pre.model().resources[r].content ==> {
                ||| (ended_loan(pre.model(), input) is Some && pre.model().fragments.contains_key(
                    (ended_loan(pre.model(), input)->Some_0, r),
                ) && pre.model().fragments[(ended_loan(pre.model(), input)->Some_0, r)].access
                    == Access::Whole)
                ||| core_holds(pre.model(), r, ended_loan(pre.model(), input))
            },
        forall|r: ResourceId| #[trigger]
            pre.model().resources.contains_key(r) && post.model().resources.contains_key(r)
                && post.model().resources[r].assignment != pre.model().resources[r].assignment ==> {
                &&& input is Rearrange
                &&& ended_loan(pre.model(), input) is Some
                &&& pre.model().fragments.contains_key(
                    (ended_loan(pre.model(), input)->Some_0, r),
                )
                &&& pre.model().fragments[(ended_loan(pre.model(), input)->Some_0, r)].access
                    == Access::Rearrange
            },
        forall|r: ResourceId| #[trigger]
            pre.model().resources.contains_key(r) && !post.model().resources.contains_key(r)
                ==> forall|k: (Generation, ResourceId)| #[trigger]
                pre.model().fragments.contains_key(k) ==> k.1 != r,
{
    let m = pre.model();
    let n = post.model();
    match input {
        Input::Draw { quota, resource, kind, amount } => {},
        Input::Free { resource } => {
            if can_free(m, resource) {
                lemma_nothing_lent(m, resource);
                assert forall|k: (Generation, ResourceId)| #[trigger]
                    m.fragments.contains_key(k) implies k.1 != resource by {
                    assert(fragment_valid(m, k));
                }
            }
        },
        Input::Lend { holder, term, share, items } => {
            if can_lend(m, share, items@) {
                let m1 = open(m, holder, term);
                assert forall|i: int| 0 <= i < items@.len() implies m1.resources.contains_key(
                    (#[trigger] items@[i]).0,
                ) by {
                    assert(lendable(m, items@[i].0, items@[i].1, share));
                }
                lemma_lend_items_frame(m1, m.next, share, items@);
            }
        },
        Input::Commit { resource, name } => {
            if can_commit(m, resource) {
                lemma_no_content_lent(m, resource);
            }
        },
        Input::Publish { resource } => {
            if can_publish(m, resource) {
                lemma_no_content_lent(m, resource);
            }
        },
        Input::Reclaim { resource } => {
            if can_reclaim(m, resource) {
                lemma_no_content_lent(m, resource);
            }
        },
        Input::Mount { point, implementation } => {
            if can_mount(m, point) {
                lemma_no_content_lent(m, point);
            }
        },
        Input::Unmount { point } => {
            if can_unmount(m, point) {
                lemma_no_content_lent(m, point);
            }
        },
        Input::Act(_) => {},
        Input::Return(x) => {
            if m.loans.contains_key(x.spec_generation()) {
                lemma_ended_effect(m, x.spec_generation(), false, Map::empty(), false);
            }
        },
        Input::Rearrange(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), false, pick_map(x.spec_picks()), false);
            }
        },
        Input::End(e) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, e.spec_generation(), true, Map::empty(), false);
            }
        },
        Input::Expire(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), true, Map::empty(), true);
            }
        },
        Input::TimedOut(_) => {},
    }
}

// ---------------------------------------------------------------------------
// Theorem 3: composition in space
// ---------------------------------------------------------------------------

// NAME-PENDING: valid_with
/// Validity (Definition 2) of the authoritative elements of `m` with the fragment map `fragments`:
/// every resource's fragments combine to something included in its authoritative element.
pub open spec fn valid_with(m: Model, fragments: Map<(Generation, ResourceId), Fragment>) -> bool {
    forall|r: ResourceId| #[trigger]
        m.resources.contains_key(r) ==> m.resources[r].content.valid() && incl(
            combine(content_parts(fragments, r)),
            m.resources[r].content,
        )
}

/// Two fragment maps name no fragment in common.
pub open spec fn disjoint(
    a: Map<(Generation, ResourceId), Fragment>,
    b: Map<(Generation, ResourceId), Fragment>,
) -> bool {
    forall|k: (Generation, ResourceId)| #[trigger] a.contains_key(k) ==> !b.contains_key(k)
}

// NAME-PENDING: preserves
/// A party's update of the fragments it holds, `mine` to `mine2`, is frame-preserving
/// (Definition 3): whatever fragments the other parties hold, validity before implies validity
/// after.
pub open spec fn preserves(
    m: Model,
    mine: Map<(Generation, ResourceId), Fragment>,
    mine2: Map<(Generation, ResourceId), Fragment>,
) -> bool {
    forall|frame: Map<(Generation, ResourceId), Fragment>|
        disjoint(mine, frame) && disjoint(mine2, frame) && #[trigger] valid_with(
            m,
            mine.union_prefer_right(frame),
        ) ==> valid_with(m, mine2.union_prefer_right(frame))
}

/// The ledger's invariant gives validity with its fragments.
pub proof fn lemma_inv_valid(m: Model)
    requires
        inv(m),
    ensures
        valid_with(m, m.fragments),
{
    assert forall|r: ResourceId| #[trigger] m.resources.contains_key(r) implies m.resources[r].content.valid() && incl(combine(content_parts(m.fragments, r)), m.resources[r].content) by {
        assert(record_valid(m, r));
        lemma_fits_included(m.resources[r].lent, m.resources[r].content);
    }
}

/// The parts of a resource in the union of disjoint fragment maps combine to the composition of
/// each map's parts: holders of disjoint fragments compose in the algebra.
pub proof fn lemma_parts_union(
    a: Map<(Generation, ResourceId), Fragment>,
    b: Map<(Generation, ResourceId), Fragment>,
    r: ResourceId,
)
    requires
        disjoint(a, b),
    ensures
        combine(content_parts(a.union_prefer_right(b), r)) == Element::op(
            combine(content_parts(a, r)),
            combine(content_parts(b, r)),
        ),
{
    assert(content_parts(a.union_prefer_right(b), r) =~= content_parts(a, r).union_prefer_right(
        content_parts(b, r),
    ));
    lemma_combine_union(content_parts(a, r), content_parts(b, r));
}

/// Returning fragments to the ledger is frame-preserving: a borrower that returns what it holds
/// keeps validity whatever the other parties hold.
pub proof fn lemma_return_preserves(m: Model, mine: Map<(Generation, ResourceId), Fragment>)
    ensures
        preserves(m, mine, Map::empty()),
{
    assert forall|frame: Map<(Generation, ResourceId), Fragment>|
        disjoint(mine, frame) && disjoint(Map::empty(), frame) && #[trigger] valid_with(
            m,
            mine.union_prefer_right(frame),
        ) implies valid_with(m, Map::empty().union_prefer_right(frame)) by {
        assert(Map::<(Generation, ResourceId), Fragment>::empty().union_prefer_right(frame)
            =~= frame);
        assert forall|r: ResourceId| #[trigger] m.resources.contains_key(r) implies m.resources[r].content.valid() && incl(combine(content_parts(frame, r)), m.resources[r].content) by {
            let all = mine.union_prefer_right(frame);
            assert(m.resources[r].content.valid() && incl(
                combine(content_parts(all, r)),
                m.resources[r].content,
            ));
            lemma_parts_union(mine, frame, r);
            let x = combine(content_parts(mine, r));
            let y = combine(content_parts(frame, r));
            Element::commutative(x, y);
            assert(Element::op(y, x) == combine(content_parts(all, r)));
            lemma_incl_transitive(y, combine(content_parts(all, r)), m.resources[r].content);
        }
    }
}

/// **Theorem 3 (composition in space).** Two parties holding disjoint fragments, each of whose
/// updates is frame-preserving (keeps validity whatever the others hold), keep validity together:
/// the frame rule of separation logic.
pub proof fn theorem_composition_in_space(
    m: Model,
    a: Map<(Generation, ResourceId), Fragment>,
    a2: Map<(Generation, ResourceId), Fragment>,
    b: Map<(Generation, ResourceId), Fragment>,
    b2: Map<(Generation, ResourceId), Fragment>,
)
    requires
        preserves(m, a, a2),
        preserves(m, b, b2),
        disjoint(a, b),
        disjoint(a, b2),
        disjoint(a2, b),
        disjoint(a2, b2),
    ensures
        preserves(m, a.union_prefer_right(b), a2.union_prefer_right(b2)),
{
    assert forall|frame: Map<(Generation, ResourceId), Fragment>|
        disjoint(a.union_prefer_right(b), frame) && disjoint(a2.union_prefer_right(b2), frame)
            && #[trigger] valid_with(
            m,
            a.union_prefer_right(b).union_prefer_right(frame),
        ) implies valid_with(m, a2.union_prefer_right(b2).union_prefer_right(frame)) by {
        // `a` updates first, with the frame `b ∪ frame`.
        let fa = b.union_prefer_right(frame);
        assert(a.union_prefer_right(b).union_prefer_right(frame) =~= a.union_prefer_right(fa));
        assert forall|k: (Generation, ResourceId)| #[trigger] a.contains_key(k) implies !fa.contains_key(k) by {
            assert(a.union_prefer_right(b).contains_key(k));
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] a2.contains_key(k) implies !fa.contains_key(k) by {
            assert(a2.union_prefer_right(b2).contains_key(k));
        }
        assert(valid_with(m, a.union_prefer_right(fa)));
        assert(valid_with(m, a2.union_prefer_right(fa)));
        // Then `b`, with the frame `a2 ∪ frame`.
        let fb = a2.union_prefer_right(frame);
        assert(a2.union_prefer_right(fa) =~= b.union_prefer_right(fb));
        assert forall|k: (Generation, ResourceId)| #[trigger] b.contains_key(k) implies !fb.contains_key(k) by {
            assert(a.union_prefer_right(b).contains_key(k));
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] b2.contains_key(k) implies !fb.contains_key(k) by {
            assert(a2.union_prefer_right(b2).contains_key(k));
        }
        assert(valid_with(m, b.union_prefer_right(fb)));
        assert(valid_with(m, b2.union_prefer_right(fb)));
        assert(b2.union_prefer_right(fb) =~= a2.union_prefer_right(b2).union_prefer_right(frame));
    }
}

// ---------------------------------------------------------------------------
// Theorem 4: composition in time
// ---------------------------------------------------------------------------

/// Every decision or mount in progress at a mount point holds a share of it.
pub proof fn lemma_decisions_hold_shares(m: Model, g: Generation)
    requires
        inv(m),
        m.loans.contains_key(g),
        m.loans[g].mount is Some,
    ensures
        m.fragments.contains_key((g, m.loans[g].mount->Some_0)),
        m.fragments[(g, m.loans[g].mount->Some_0)].access == Access::Share,
{
    let p = m.loans[g].mount->Some_0;
    assert(loan_valid(m, g));
    let i = choose|i: int| 0 <= i < m.loans[g].resources.len() && m.loans[g].resources[i] == p;
    assert(m.fragments.contains_key((g, m.loans[g].resources[i])));
    assert(fragment_valid(m, (g, p)));
}

/// **Theorem 4 (composition in time).** The implementation at a mount point is replaced only
/// after every fragment lent at it has returned: when a step changes the implementation a mount
/// point names, no fragment of the mount point is out after the step, and every loan that held one
/// before it (each decision in progress and the implementation's mount) has ended.
pub proof fn theorem_composition_in_time(pre: Ledger, post: Ledger, input: Input, p: ResourceId)
    requires
        inv(pre.model()),
        step(pre, post, input),
        pre.model().resources.contains_key(p),
        pre.model().resources[p].kind == Kind::MountPoint,
        post.model().resources.contains_key(p),
        post.model().resources[p].content != pre.model().resources[p].content,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger]
            post.model().fragments.contains_key(k) ==> k.1 != p,
        forall|g: Generation| #[trigger]
            pre.model().fragments.contains_key((g, p)) ==> !post.model().loans.contains_key(g),
{
    let m = pre.model();
    let n = post.model();
    match input {
        Input::Lend { holder, term, share, items } => {
            if can_lend(m, share, items@) {
                let m1 = open(m, holder, term);
                assert forall|i: int| 0 <= i < items@.len() implies m1.resources.contains_key(
                    (#[trigger] items@[i]).0,
                ) by {
                    assert(lendable(m, items@[i].0, items@[i].1, share));
                }
                lemma_lend_items_frame(m1, m.next, share, items@);
            }
        },
        Input::Mount { point, implementation } => {
            if can_mount(m, point) {
                lemma_mount_point_whole(m, point);
            }
        },
        Input::Unmount { point } => {
            if can_unmount(m, point) {
                lemma_mount_point_whole(m, point);
            }
        },
        Input::Return(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), false, Map::empty(), false);
            }
        },
        Input::Rearrange(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), false, pick_map(x.spec_picks()), false);
            }
        },
        Input::End(e) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, e.spec_generation(), true, Map::empty(), false);
            }
        },
        Input::Expire(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), true, Map::empty(), true);
            }
        },
        _ => {},
    }
    // In every case the step leaves no fragment of `p`; a loan that held one held a share, which
    // only the loan the step ended could have.
    assert forall|g: Generation| #[trigger] m.fragments.contains_key((g, p)) implies !n.loans.contains_key(g) by {
        assert(fragment_valid(m, (g, p)));
        if n.loans.contains_key(g) {
            match input {
                Input::Return(x) => {
                    lemma_ended_effect(m, x.spec_generation(), false, Map::empty(), false);
                },
                Input::Rearrange(x) => {
                    lemma_ended_effect(m, x.spec_generation(), false, pick_map(x.spec_picks()), false);
                },
                Input::End(e) => {
                    lemma_ended_effect(m, e.spec_generation(), true, Map::empty(), false);
                },
                Input::Expire(x) => {
                    lemma_ended_effect(m, x.spec_generation(), true, Map::empty(), true);
                },
                _ => {},
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Theorem 5: reclamation
// ---------------------------------------------------------------------------

// NAME-PENDING: answers
/// The input answers loan `g`: an action under it, its return or answer, evidence of its
/// borrower's end, its expiry, or a timeout report.
pub open spec fn answers(input: Input, g: Generation) -> bool {
    match input {
        Input::Act(a) => a.spec_generation() == g,
        Input::Return(x) => x.spec_generation() == g,
        Input::Rearrange(x) => x.spec_generation() == g,
        Input::End(e) => e.spec_generation() == g,
        Input::Expire(x) => x.spec_generation() == g,
        Input::TimedOut(t) => t.spec_generation() == g,
        _ => false,
    }
}

/// **Theorem 5 (reclamation).** A holder's fragments return to the ledger exactly at the end of
/// its loan's term — its return, or evidence of its end — and all of them at once; a timeout ends
/// nothing; a loan that ended is never live again; and every later action or answer under it is
/// refused and changes nothing, so after a loan ends (by return, evidence or completed fencing) no
/// late write of its borrower reaches any resource, another party's included.
pub proof fn theorem_reclamation(pre: Ledger, post: Ledger, input: Input)
    requires
        inv(pre.model()),
        step(pre, post, input),
    ensures
        forall|k: (Generation, ResourceId)| #[trigger]
            pre.model().fragments.contains_key(k) && !post.model().fragments.contains_key(k)
                ==> ended_loan(pre.model(), input) == Some(k.0),
        forall|k: (Generation, ResourceId)| #[trigger]
            post.model().fragments.contains_key(k) ==> ended_loan(pre.model(), input) != Some(k.0),
        input is TimedOut ==> post.model() == pre.model(),
        forall|g: Generation| #[trigger]
            post.model().loans.contains_key(g) ==> pre.model().loans.contains_key(g) || g
                == pre.model().next,
        post.model().next >= pre.model().next,
        forall|g: Generation|
            !pre.model().loans.contains_key(g) && #[trigger] answers(input, g) ==> refused(
                pre,
                post,
            ),
{
    let m = pre.model();
    let n = post.model();
    match input {
        Input::Lend { holder, term, share, items } => {
            if can_lend(m, share, items@) {
                let m1 = open(m, holder, term);
                assert forall|i: int| 0 <= i < items@.len() implies m1.resources.contains_key(
                    (#[trigger] items@[i]).0,
                ) by {
                    assert(lendable(m, items@[i].0, items@[i].1, share));
                }
                assert(m1.fragments == m.fragments);
                lemma_lend_items_frame(m1, m.next, share, items@);
            }
        },
        Input::Act(a) => {
            let g = a.spec_generation();
            if !m.loans.contains_key(g) && m.fragments.contains_key((g, a.spec_resource())) {
                assert(fragment_valid(m, (g, a.spec_resource())));
            }
        },
        Input::Return(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), false, Map::empty(), false);
            }
        },
        Input::Rearrange(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), false, pick_map(x.spec_picks()), false);
            }
        },
        Input::End(e) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, e.spec_generation(), true, Map::empty(), false);
            }
        },
        Input::Expire(x) => {
            if ended_loan(m, input) is Some {
                lemma_ended_effect(m, x.spec_generation(), true, Map::empty(), true);
            }
        },
        _ => {},
    }
}

} // verus!
