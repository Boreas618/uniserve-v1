//! The refinement of the ledger by a handle table: the abstraction function from [`Handles`] to
//! the ledger's model ([`crate::ledger::model`]), and the proof that every operation of the table
//! is a sequence of steps the ledger accepts.
//!
//! A table's abstraction ([`Handles::abstraction`], the abstraction function of Hoare's "Proof of
//! correctness of data representations", 1972) is a [`Model`] of the ledger. A table of `n` slots
//! (the CSlots of a CNode, in seL4's terms) is `n` resources drawn from one quota ([`SLOTS`]): slot
//! `r` (numbered from 1) is the resource `r`, the bytes the handle in it names. A free slot, or one
//! whose object is reborrowed by another instance's call, is a resource the core holds whole with
//! committed content (`Excl(Named(r))`). A slot whose entry writes is lent whole to the table's
//! holder (`Excl(Named(r))`); one whose entry reads is published and every share of it lent
//! (`Frac(WHOLE, Named(r))`). Each live entry is a loan of its own, of the generation the entry
//! records, held by the holder with the entry's term.
//!
//! Every operation of a table changes its abstraction by a sequence of steps the ledger accepts
//! ([`reachable`], over [`next`], the ledger's next-state relation on its model, TLA+'s `Next`):
//!
//! - a new slot is drawn from the quota, and written and committed by the core (Draw, a Lend of
//!   the whole to the core, its Return, Commit);
//! - lending a handle that writes is the Lend of the whole; one that reads publishes the content
//!   (Publish) and lends every share of it (Lend);
//! - ending a handle (its term ended, it was released, taken back, or reborrowed) is the Return of
//!   its loan, after which the core commits what was written (Commit) or collects the shares
//!   (Reclaim);
//! - narrowing a handle's access to reading returns the whole and lends a share of the committed,
//!   published content;
//! - every other operation leaves the abstraction as it is.
//!
//! The table's representation invariant implies the ledger's invariant of its abstraction
//! ([`lemma_abstraction_inv`]), so the theorems the ledger proves of its model hold of every
//! table: an instance reaches an object only through a fragment it holds whose access permits the
//! use ([`theorem_handles_isolation`]), and a loan whose term ended is never live again
//! ([`theorem_handles_reclamation`]).

use vstd::prelude::*;

use super::{Access, Handles};
#[cfg(verus_keep_ghost)]
use super::{Entry, Handle, MAX_NUMBER, spec_number};
#[cfg(verus_keep_ghost)]
use crate::ledger::algebra::*;
#[cfg(verus_keep_ghost)]
use crate::ledger::machine::{Input, Ledger, allowed, evidence_fits, step};
#[cfg(verus_keep_ghost)]
use crate::ledger::model::{self, *};
use crate::ledger::model::{Generation, QuotaId, Term};
#[cfg(verus_keep_ghost)]
use crate::ledger::model::{Holder, ResourceId};

verus! {

/// The quota every slot of a table is drawn from in its abstraction.
pub const SLOTS: QuotaId = 0;

/// The capability one slot holds in a table's abstraction (seL4's cap in a CSlot): the generation,
/// access and term of its entry's loan; none for a free slot or one whose object is reborrowed.
pub type Cap = Option<(Generation, Access, Term)>;

/// The capability the slot `slot` holds.
pub open spec fn cap<T>(slot: Option<Entry<T>>) -> Cap {
    match slot {
        Some(e) => if e.reborrowed {
            None
        } else {
            Some((e.loan, e.access, e.term))
        },
        None => None,
    }
}

/// The ledger's permission of a handle's access (a fractional permission, Boyland 2003): the
/// whole to write, a share to read.
pub open spec fn permission(access: Access) -> model::Access {
    match access {
        Access::Write => model::Access::Whole,
        Access::Read => model::Access::Share,
    }
}

/// The element a handle of `access` holds of slot `r`: the whole of its content, or every share
/// of its published content.
pub open spec fn element(r: ResourceId, access: Access) -> Element<Content> {
    match access {
        Access::Write => Element::Excl(Content::Named(r)),
        Access::Read => Element::Frac(WHOLE, Content::Named(r)),
    }
}

/// The record of slot `r` naming `n`.
pub open spec fn record(r: ResourceId, n: Cap) -> Record {
    Record {
        kind: Kind::Page,
        quota: SLOTS,
        amount: 1,
        content: match n {
            Some((_, Access::Read, _)) => Element::Frac(WHOLE, Content::Named(r)),
            _ => Element::Excl(Content::Named(r)),
        },
        lent: match n {
            Some((_, access, _)) => element(r, access),
            None => Element::Unit,
        },
        assignment: None,
        deciding: None,
        depth: 0,
        faulty: false,
    }
}

/// The fragment of slot `r` whose entry names the loan `n` (`Some`), held by `holder`.
pub open spec fn fragment(r: ResourceId, n: Cap, holder: Holder) -> Fragment {
    let (g, access, term) = n->Some_0;
    Fragment {
        resource: r,
        access: permission(access),
        element: element(r, access),
        term,
        holder,
        generation: g,
    }
}

/// The slot numbers of a CNode of `count` slots: `1..=count`.
pub open spec fn cnode(count: nat) -> Set<ResourceId> {
    Set::<ResourceId>::range(1, (count + 1) as ResourceId)
}

/// Slot `r` of the first `count` holds a live entry that is not reborrowed.
pub open spec fn holds_cap(count: nat, slot: spec_fn(ResourceId) -> Cap, r: ResourceId) -> bool {
    &&& 1 <= r <= count
    &&& slot(r) is Some
}

/// The generation of the loan slot `r` names.
pub open spec fn generation(slot: spec_fn(ResourceId) -> Cap, r: ResourceId) -> Generation {
    slot(r)->Some_0.0
}

/// The slot whose capability names the loan `g` (seL4's capability lookup, by generation).
pub open spec fn lookup(count: nat, slot: spec_fn(ResourceId) -> Cap, g: Generation) -> ResourceId {
    choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g
}

/// The representation invariant of a table's slots (Liskov and Guttag's rep invariant): no more
/// slots than numbers, every loan of a generation given before `next`, no two slots naming one.
pub open spec fn rep_inv(count: nat, slot: spec_fn(ResourceId) -> Cap, next: Generation) -> bool {
    &&& count <= MAX_NUMBER
    &&& forall|r: ResourceId| #[trigger] holds_cap(count, slot, r) ==> generation(slot, r) < next
    &&& forall|r1: ResourceId, r2: ResourceId|
        #[trigger] holds_cap(count, slot, r1) && #[trigger] holds_cap(count, slot, r2) && r1 != r2
            ==> generation(slot, r1) != generation(slot, r2)
}

/// The ledger state of a table of `count` slots, each naming `slot(r)`, whose next loan is of
/// generation `next`, held by `holder`.
pub open spec fn abstraction_of(
    count: nat,
    slot: spec_fn(ResourceId) -> Cap,
    next: Generation,
    holder: Holder,
) -> Model {
    let held = cnode(count).filter(|r: ResourceId| slot(r) is Some);
    Model {
        resources: Map::new(cnode(count), |r: ResourceId| record(r, slot(r))),
        fragments: Map::new(
            held.map_by(
                |r: ResourceId| (generation(slot, r), r),
                |k: (Generation, ResourceId)| k.1,
            ),
            |k: (Generation, ResourceId)| fragment(k.1, slot(k.1), holder),
        ),
        loans: Map::new(
            held.map(|r: ResourceId| generation(slot, r)),
            |g: Generation|
                {
                    let r = lookup(count, slot, g);
                    LoanView {
                        holder,
                        term: slot(r)->Some_0.2,
                        resources: seq![r],
                        mount: None,
                    }
                },
        ),
        quotas: Map::empty().insert(SLOTS, Quota { limit: MAX_NUMBER as u64, drawn: count as u64 }),
        covered: Map::empty(),
        next,
    }
}

/// `slot` with slot `r0` naming `n`.
pub open spec fn update(slot: spec_fn(ResourceId) -> Cap, r0: ResourceId, n: Cap) -> spec_fn(
    ResourceId,
) -> Cap {
    |r: ResourceId|
        if r == r0 {
            n
        } else {
            slot(r)
        }
}

// ---------------------------------------------------------------------------
// The ledger's step relation on its model
// ---------------------------------------------------------------------------

/// The ledger's next-state relation on its model (TLA+'s `Next`): the transition of an accepted
/// input (draw, free,
/// lend, commit, publish, reclaim, mount, unmount, a loan's return, a decision's answer, evidence
/// of a borrower's end, a call's expiry), or an input that changes nothing (an action, a timeout,
/// a refusal). Every step of the ledger machine is one ([`lemma_step_next`]).
pub open spec fn next(m: Model, n: Model) -> bool {
    ||| n == m
    ||| exists|q: QuotaId, r: ResourceId, k: Kind, a: u64|
        can_draw(m, q, r, a) && n == draw(m, q, r, k, a)
    ||| exists|r: ResourceId| can_free(m, r) && n == free(m, r)
    ||| exists|h: Holder, t: Term, s: u64, items: Seq<(ResourceId, model::Access)>|
        can_lend(m, s, items) && n == lend(m, h, t, s, items)
    ||| exists|r: ResourceId, name: u64|
        can_commit(m, r) && n == set_content(m, r, Element::Excl(Content::Named(name)))
    ||| exists|r: ResourceId|
        can_publish(m, r) && n == set_content(
            m,
            r,
            Element::Frac(WHOLE, value_of(m.resources[r].content)),
        )
    ||| exists|r: ResourceId|
        can_reclaim(m, r) && n == set_content(m, r, Element::Excl(value_of(m.resources[r].content)))
    ||| exists|p: ResourceId, i: u64| can_mount(m, p) && n == mount(m, p, i)
    ||| exists|p: ResourceId| can_unmount(m, p) && n == unmount(m, p)
    ||| exists|g: Generation|
        m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false)
    ||| exists|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
        m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(m, g, picks) && n
            == ended(m, g, false, pick_map(picks), false)
    ||| exists|g: Generation, status: Option<i32>|
        m.loans.contains_key(g) && evidence_fits(status, m.loans[g].term) && n == ended(
            m,
            g,
            true,
            Map::empty(),
            false,
        )
    ||| exists|g: Generation|
        m.loans.contains_key(g) && m.loans[g].term == Term::Call && n == ended(
            m,
            g,
            true,
            Map::empty(),
            true,
        )
}

/// `n` is reachable from `m` by a finite sequence of the ledger's steps ([`next`]).
pub open spec fn reachable(m: Model, n: Model) -> bool {
    exists|run: Seq<Model>|
        {
            &&& run.len() > 0
            &&& run[0] == m
            &&& run.last() == n
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        }
}

/// Every step of the ledger machine changes its model by a step of [`accepts`].
pub proof fn lemma_step_next(pre: Ledger, post: Ledger, input: Input)
    requires
        step(pre, post, input),
    ensures
        next(pre.model(), post.model()),
{
    let m = pre.model();
    let n = post.model();
    match input {
        Input::Draw { quota, resource, kind, amount } => {
            if can_draw(m, quota, resource, amount) {
                assert(can_draw(m, quota, resource, amount) && n == draw(m, quota, resource, kind, amount));
            }
        },
        Input::Free { resource } => {
            if can_free(m, resource) {
                assert(can_free(m, resource) && n == free(m, resource));
            }
        },
        Input::Lend { holder, term, share, items } => {
            if can_lend(m, share, items@) {
                assert(can_lend(m, share, items@) && n == lend(m, holder, term, share, items@));
            }
        },
        Input::Commit { resource, name } => {
            if can_commit(m, resource) {
                assert(can_commit(m, resource) && n == set_content(
                    m,
                    resource,
                    Element::Excl(Content::Named(name)),
                ));
            }
        },
        Input::Publish { resource } => {},
        Input::Reclaim { resource } => {},
        Input::Mount { point, implementation } => {
            if can_mount(m, point) {
                assert(can_mount(m, point) && n == mount(m, point, implementation));
            }
        },
        Input::Unmount { point } => {},
        Input::Act(_) => {},
        Input::Return(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) {
                assert(m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false));
            }
        },
        Input::Rearrange(x) => {
            let g = x.spec_generation();
            let picks = x.spec_picks();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(m, g, picks) {
                assert(m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(
                    m,
                    g,
                    picks,
                ) && n == ended(m, g, false, pick_map(picks), false));
            }
        },
        Input::End(e) => {
            let g = e.spec_generation();
            let status = e.spec_status();
            if m.loans.contains_key(g) && evidence_fits(status, m.loans[g].term) {
                assert(m.loans.contains_key(g) && evidence_fits(status, m.loans[g].term) && n
                    == ended(m, g, true, Map::empty(), false));
            }
        },
        Input::Expire(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call {
                assert(m.loans.contains_key(g) && m.loans[g].term == Term::Call && n == ended(
                    m,
                    g,
                    true,
                    Map::empty(),
                    true,
                ));
            }
        },
        Input::TimedOut(_) => {},
    }
}

/// A step the ledger accepts keeps its invariant, creates no loan but the next one, and never
/// gives a generation back.
pub proof fn lemma_next(m: Model, n: Model)
    requires
        inv(m),
        next(m, n),
    ensures
        inv(n),
        n.next >= m.next,
        forall|g: Generation| #[trigger] n.loans.contains_key(g) ==> m.loans.contains_key(g) || m.next
            <= g,
{
    if n == m {
    } else if exists|q: QuotaId, r: ResourceId, k: Kind, a: u64|
        can_draw(m, q, r, a) && n == draw(m, q, r, k, a) {
        let (q, r, k, a) = choose|q: QuotaId, r: ResourceId, k: Kind, a: u64|
            can_draw(m, q, r, a) && n == draw(m, q, r, k, a);
        lemma_draw(m, q, r, k, a);
    } else if exists|r: ResourceId| can_free(m, r) && n == free(m, r) {
        let r = choose|r: ResourceId| can_free(m, r) && n == free(m, r);
        lemma_free(m, r);
    } else if exists|h: Holder, t: Term, s: u64, items: Seq<(ResourceId, model::Access)>|
        can_lend(m, s, items) && n == lend(m, h, t, s, items) {
        let (h, t, s, items) = choose|
            h: Holder,
            t: Term,
            s: u64,
            items: Seq<(ResourceId, model::Access)>,
        | can_lend(m, s, items) && n == lend(m, h, t, s, items);
        lemma_lend(m, h, t, s, items);
        let m1 = open(m, h, t);
        assert forall|i: int| 0 <= i < items.len() implies m1.resources.contains_key(
            (#[trigger] items[i]).0,
        ) by {
            assert(lendable(m, items[i].0, items[i].1, s));
        }
        lemma_lend_items_frame(m1, m.next, s, items);
    } else if exists|r: ResourceId, name: u64|
        can_commit(m, r) && n == set_content(m, r, Element::Excl(Content::Named(name))) {
        let (r, name) = choose|r: ResourceId, name: u64|
            can_commit(m, r) && n == set_content(m, r, Element::Excl(Content::Named(name)));
        lemma_set_content(m, r, Element::Excl(Content::Named(name)));
    } else if exists|r: ResourceId|
        can_publish(m, r) && n == set_content(
            m,
            r,
            Element::Frac(WHOLE, value_of(m.resources[r].content)),
        ) {
        let r = choose|r: ResourceId|
            can_publish(m, r) && n == set_content(
                m,
                r,
                Element::Frac(WHOLE, value_of(m.resources[r].content)),
            );
        lemma_set_content(m, r, Element::Frac(WHOLE, value_of(m.resources[r].content)));
    } else if exists|r: ResourceId|
        can_reclaim(m, r) && n == set_content(
            m,
            r,
            Element::Excl(value_of(m.resources[r].content)),
        ) {
        let r = choose|r: ResourceId|
            can_reclaim(m, r) && n == set_content(
                m,
                r,
                Element::Excl(value_of(m.resources[r].content)),
            );
        assert(record_valid(m, r));
        lemma_set_content(m, r, Element::Excl(value_of(m.resources[r].content)));
    } else if exists|p: ResourceId, i: u64| can_mount(m, p) && n == mount(m, p, i) {
        let (p, i) = choose|p: ResourceId, i: u64| can_mount(m, p) && n == mount(m, p, i);
        lemma_mount(m, p, i);
    } else if exists|p: ResourceId| can_unmount(m, p) && n == unmount(m, p) {
        let p = choose|p: ResourceId| can_unmount(m, p) && n == unmount(m, p);
        lemma_unmount(m, p);
        assert(n.loans =~= m.loans);
    } else if exists|g: Generation|
        m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false) {
        let g = choose|g: Generation|
            m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false);
        lemma_ended(m, g, false, Map::empty(), false);
        lemma_ended_loans(m, g, false, Map::empty(), false);
    } else if exists|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
        m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(m, g, picks) && n
            == ended(m, g, false, pick_map(picks), false) {
        let (g, picks) = choose|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
            m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(m, g, picks)
                && n == ended(m, g, false, pick_map(picks), false);
        lemma_ended(m, g, false, pick_map(picks), false);
        lemma_ended_loans(m, g, false, pick_map(picks), false);
    } else if exists|g: Generation, status: Option<i32>|
        m.loans.contains_key(g) && evidence_fits(status, m.loans[g].term) && n == ended(
            m,
            g,
            true,
            Map::empty(),
            false,
        ) {
        let (g, status) = choose|g: Generation, status: Option<i32>|
            m.loans.contains_key(g) && evidence_fits(status, m.loans[g].term) && n == ended(
                m,
                g,
                true,
                Map::empty(),
                false,
            );
        lemma_ended(m, g, true, Map::empty(), false);
        lemma_ended_loans(m, g, true, Map::empty(), false);
    } else {
        let g = choose|g: Generation|
            m.loans.contains_key(g) && m.loans[g].term == Term::Call && n == ended(
                m,
                g,
                true,
                Map::empty(),
                true,
            );
        lemma_ended(m, g, true, Map::empty(), true);
        lemma_ended_loans(m, g, true, Map::empty(), true);
    }
}

/// Ending a loan forgets it and keeps every other loan and the next generation.
proof fn lemma_ended_loans(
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
        ended(m, g, fault, picks, expire).loans.dom() == m.loans.dom().remove(g),
        ended(m, g, fault, picks, expire).next == m.next,
{
    crate::ledger::theorems::lemma_ended_effect(m, g, fault, picks, expire);
}

/// An accepted Lend is a step.
proof fn lemma_next_lend(m: Model, h: Holder, t: Term, s: u64, items: Seq<(ResourceId, model::Access)>)
    requires
        can_lend(m, s, items),
    ensures
        next(m, lend(m, h, t, s, items)),
{
}

/// An accepted Draw is a step.
proof fn lemma_next_draw(m: Model, q: QuotaId, r: ResourceId, k: Kind, a: u64)
    requires
        can_draw(m, q, r, a),
    ensures
        next(m, draw(m, q, r, k, a)),
{
}

/// A Return is a step.
proof fn lemma_next_return(m: Model, g: Generation)
    requires
        m.loans.contains_key(g),
    ensures
        next(m, ended(m, g, false, Map::empty(), false)),
{
}

/// An accepted Commit is a step.
proof fn lemma_next_commit(m: Model, r: ResourceId, name: u64)
    requires
        can_commit(m, r),
    ensures
        next(m, set_content(m, r, Element::Excl(Content::Named(name)))),
{
}

/// An accepted Publish is a step.
proof fn lemma_next_publish(m: Model, r: ResourceId)
    requires
        can_publish(m, r),
    ensures
        next(m, set_content(m, r, Element::Frac(WHOLE, value_of(m.resources[r].content)))),
{
}

/// An accepted Reclaim is a step.
proof fn lemma_next_reclaim(m: Model, r: ResourceId)
    requires
        can_reclaim(m, r),
    ensures
        next(m, set_content(m, r, Element::Excl(value_of(m.resources[r].content)))),
{
}

/// A model follows itself.
pub proof fn lemma_reachable_refl(m: Model)
    ensures
        reachable(m, m),
{
    let run = seq![m];
    assert(run.last() == m);
}

/// One accepted step is a sequence of steps.
pub proof fn lemma_reachable_next(m: Model, n: Model)
    requires
        next(m, n),
    ensures
        reachable(m, n),
{
    let run = seq![m, n];
    assert forall|i: int| 0 <= i < run.len() - 1 implies #[trigger] next(run[i], run[i + 1]) by {
        assert(i == 0);
    }
    assert(run.last() == n);
}

/// Sequences of steps compose.
pub proof fn lemma_reachable_trans(a: Model, b: Model, c: Model)
    requires
        reachable(a, b),
        reachable(b, c),
    ensures
        reachable(a, c),
{
    let r1 = choose|run: Seq<Model>|
        {
            &&& run.len() > 0
            &&& run[0] == a
            &&& run.last() == b
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        };
    let r2 = choose|run: Seq<Model>|
        {
            &&& run.len() > 0
            &&& run[0] == b
            &&& run.last() == c
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        };
    let run = r1 + r2.subrange(1, r2.len() as int);
    assert(run.len() > 0);
    assert(run[0] == a);
    assert(run.last() == c) by {
        if r2.len() == 1 {
            assert(run =~= r1);
        } else {
            assert(run.last() == r2.last());
        }
    }
    assert forall|i: int| 0 <= i < run.len() - 1 implies #[trigger] next(run[i], run[i + 1]) by {
        if i < r1.len() - 1 {
            assert(run[i] == r1[i]);
            assert(run[i + 1] == r1[i + 1]);
        } else if i == r1.len() - 1 {
            assert(run[i] == b);
            assert(run[i + 1] == r2[1]);
            assert(next(r2[0], r2[1]));
        } else {
            let j = i - r1.len() + 1;
            assert(run[i] == r2[j]);
            assert(run[i + 1] == r2[j + 1]);
        }
    }
}

proof fn lemma_reachable_along(run: Seq<Model>, i: int)
    requires
        run.len() > 0,
        inv(run[0]),
        forall|j: int| 0 <= j < run.len() - 1 ==> #[trigger] next(run[j], run[j + 1]),
        0 <= i < run.len(),
    ensures
        inv(run[i]),
        run[i].next >= run[0].next,
        forall|g: Generation| #[trigger] run[i].loans.contains_key(g) ==> run[0].loans.contains_key(g)
            || run[0].next <= g,
    decreases i,
{
    if i > 0 {
        lemma_reachable_along(run, i - 1);
        let j = i - 1;
        assert(next(run[j], run[j + 1]));
        assert(j + 1 == i);
        lemma_next(run[j], run[i]);
    }
}

/// A sequence of steps keeps the ledger's invariant, and every loan it ends stays ended: a loan
/// live at the end was live at the start or was lent along the run, of a newer generation.
pub proof fn lemma_reachable(m: Model, n: Model)
    requires
        inv(m),
        reachable(m, n),
    ensures
        inv(n),
        n.next >= m.next,
        forall|g: Generation| #[trigger] n.loans.contains_key(g) ==> m.loans.contains_key(g) || m.next
            <= g,
{
    let run = choose|run: Seq<Model>|
        {
            &&& run.len() > 0
            &&& run[0] == m
            &&& run.last() == n
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        };
    lemma_reachable_along(run, run.len() - 1);
}

// ---------------------------------------------------------------------------
// The abstraction of a shape
// ---------------------------------------------------------------------------

/// The numbers `1..=count`.
pub proof fn lemma_cnode(count: nat)
    requires
        count <= MAX_NUMBER,
    ensures
        forall|r: ResourceId| #[trigger] cnode(count).contains(r) <==> 1 <= r <= count,
{
    broadcast use vstd::set_lib::range_set_properties;
}

/// What the abstraction's maps hold.
pub proof fn lemma_abstraction(count: nat, slot: spec_fn(ResourceId) -> Cap, next: Generation, holder: Holder)
    requires
        rep_inv(count, slot, next),
    ensures
        ({
            let m = abstraction_of(count, slot, next, holder);
            &&& forall|r: ResourceId| #[trigger] m.resources.contains_key(r) <==> 1 <= r <= count
            &&& forall|r: ResourceId| 1 <= r <= count ==> #[trigger] m.resources[r] == record(
                r,
                slot(r),
            )
            &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) <==> (
                holds_cap(count, slot, k.1) && generation(slot, k.1) == k.0)
            &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k)
                ==> m.fragments[k] == fragment(k.1, slot(k.1), holder)
            &&& forall|g: Generation| #[trigger] m.loans.contains_key(g) <==> exists|r: ResourceId|
                holds_cap(count, slot, r) && generation(slot, r) == g
            &&& forall|r: ResourceId| #[trigger] holds_cap(count, slot, r) ==> {
                &&& m.loans.contains_key(generation(slot, r))
                &&& lookup(count, slot, generation(slot, r)) == r
                &&& m.loans[generation(slot, r)] == LoanView {
                    holder,
                    term: slot(r)->Some_0.2,
                    resources: seq![r],
                    mount: None,
                }
            }
            &&& m.quotas == Map::<QuotaId, Quota>::empty().insert(
                SLOTS,
                Quota { limit: MAX_NUMBER as u64, drawn: count as u64 },
            )
            &&& m.covered == Map::<(ResourceId, u64), u64>::empty()
            &&& m.next == next
        }),
{
    broadcast use vstd::set_lib::range_set_properties;
    broadcast use Set::lemma_map_contains;
    broadcast use Set::lemma_map_by_contains;

    let m = abstraction_of(count, slot, next, holder);
    lemma_cnode(count);
    let held = cnode(count).filter(|r: ResourceId| slot(r) is Some);
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) <==> (holds_cap(
        count,
        slot,
        k.1,
    ) && generation(slot, k.1) == k.0) by {
        assert(held.contains(k.1) <==> holds_cap(count, slot, k.1));
    }
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) <==> exists|r: ResourceId|
        holds_cap(count, slot, r) && generation(slot, r) == g by {
        if m.loans.contains_key(g) {
            let r = choose|r: ResourceId| held.contains(r) && g == generation(slot, r);
            assert(holds_cap(count, slot, r));
        }
        if exists|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g {
            let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g;
            assert(held.contains(r));
        }
    }
    assert forall|r: ResourceId| #[trigger] holds_cap(count, slot, r) implies {
        &&& m.loans.contains_key(generation(slot, r))
        &&& lookup(count, slot, generation(slot, r)) == r
        &&& m.loans[generation(slot, r)] == LoanView {
            holder,
            term: slot(r)->Some_0.2,
            resources: seq![r],
            mount: None,
        }
    } by {
        assert(held.contains(r));
        lemma_lookup(count, slot, next, r);
    }
}

/// The slot that names a loan is the one `owner` picks.
pub proof fn lemma_lookup(count: nat, slot: spec_fn(ResourceId) -> Cap, next: Generation, r: ResourceId)
    requires
        rep_inv(count, slot, next),
        holds_cap(count, slot, r),
    ensures
        lookup(count, slot, generation(slot, r)) == r,
{
    let o = lookup(count, slot, generation(slot, r));
    assert(holds_cap(count, slot, o) && generation(slot, o) == generation(slot, r));
}

/// Two shapes of the same slots name the same abstraction.
pub proof fn lemma_abstraction_same(
    count: nat,
    a: spec_fn(ResourceId) -> Cap,
    b: spec_fn(ResourceId) -> Cap,
    next: Generation,
    holder: Holder,
)
    requires
        rep_inv(count, a, next),
        forall|r: ResourceId| 1 <= r <= count ==> #[trigger] a(r) == b(r),
    ensures
        rep_inv(count, b, next),
        abstraction_of(count, a, next, holder) == abstraction_of(count, b, next, holder),
{
    assert forall|r: ResourceId| holds_cap(count, a, r) <==> #[trigger] holds_cap(count, b, r) by {
        if 1 <= r <= count {
            assert(a(r) == b(r));
        }
    }
    assert(rep_inv(count, b, next)) by {
        assert forall|r: ResourceId| #[trigger] holds_cap(count, b, r) implies generation(b, r) < next by {
            assert(holds_cap(count, a, r));
            assert(a(r) == b(r));
        }
        assert forall|r1: ResourceId, r2: ResourceId|
            #[trigger] holds_cap(count, b, r1) && #[trigger] holds_cap(count, b, r2) && r1 != r2 implies generation(
            b,
            r1,
        ) != generation(b, r2) by {
            assert(holds_cap(count, a, r1) && holds_cap(count, a, r2));
            assert(a(r1) == b(r1) && a(r2) == b(r2));
        }
    }
    let ma = abstraction_of(count, a, next, holder);
    let mb = abstraction_of(count, b, next, holder);
    lemma_abstraction(count, a, next, holder);
    lemma_abstraction(count, b, next, holder);
    assert(ma.resources =~= mb.resources);
    assert(ma.fragments =~= mb.fragments) by {
        assert forall|k: (Generation, ResourceId)| ma.fragments.contains_key(k) <==> #[trigger] mb.fragments.contains_key(k) by {
            if 1 <= k.1 <= count {
                assert(a(k.1) == b(k.1));
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] ma.fragments.contains_key(k) implies ma.fragments[k] == mb.fragments[k] by {
            assert(a(k.1) == b(k.1));
        }
    }
    assert(ma.loans =~= mb.loans) by {
        assert forall|g: Generation| ma.loans.contains_key(g) <==> #[trigger] mb.loans.contains_key(g) by {
            if ma.loans.contains_key(g) {
                let r = choose|r: ResourceId| holds_cap(count, a, r) && generation(a, r) == g;
                assert(holds_cap(count, b, r) && a(r) == b(r));
            }
            if mb.loans.contains_key(g) {
                let r = choose|r: ResourceId| holds_cap(count, b, r) && generation(b, r) == g;
                assert(holds_cap(count, a, r) && a(r) == b(r));
            }
        }
        assert forall|g: Generation| #[trigger] ma.loans.contains_key(g) implies ma.loans[g] == mb.loans[g] by {
            let r = choose|r: ResourceId| holds_cap(count, a, r) && generation(a, r) == g;
            assert(holds_cap(count, b, r) && a(r) == b(r));
            assert(ma.loans[generation(a, r)] == mb.loans[generation(b, r)]);
        }
    }
    assert(ma =~= mb);
}

/// The draws of a table's abstraction: `count` resources of one unit each.
proof fn lemma_cnode_draws(count: nat)
    requires
        count <= MAX_NUMBER,
    ensures
        combine(Map::new(cnode(count), |r: ResourceId| Element::<()>::Frac(1, ())))
            == drawn_element(count as u64),
    decreases count,
{
    let parts = Map::new(cnode(count), |r: ResourceId| Element::<()>::Frac(1, ()));
    lemma_cnode(count);
    if count == 0 {
        assert(parts =~= Map::<ResourceId, Element<()>>::empty());
        lemma_combine_empty::<ResourceId, Element<()>>();
    } else {
        let c1 = (count - 1) as nat;
        lemma_cnode_draws(c1);
        lemma_cnode(c1);
        let before = Map::new(cnode(c1), |r: ResourceId| Element::<()>::Frac(1, ()));
        assert(parts =~= before.insert(count as ResourceId, Element::<()>::Frac(1, ())));
        lemma_combine_insert(before, count as ResourceId, Element::<()>::Frac(1, ()));
    }
}

/// The table's invariant gives the ledger's invariant of its abstraction.
pub proof fn lemma_abstraction_inv(count: nat, slot: spec_fn(ResourceId) -> Cap, next: Generation, holder: Holder)
    requires
        rep_inv(count, slot, next),
    ensures
        inv(abstraction_of(count, slot, next, holder)),
{
    let m = abstraction_of(count, slot, next, holder);
    lemma_abstraction(count, slot, next, holder);
    assert forall|r: ResourceId| #[trigger] m.resources.contains_key(r) implies record_valid(m, r) by {
        let parts = content_parts(m.fragments, r);
        if slot(r) is Some {
            let k = (generation(slot, r), r);
            let e = element(r, slot(r)->Some_0.1);
            assert(parts =~= Map::<(Generation, ResourceId), Element<Content>>::empty().insert(k, e));
            lemma_combine_insert(Map::<(Generation, ResourceId), Element<Content>>::empty(), k, e);
            lemma_combine_empty::<(Generation, ResourceId), Element<Content>>();
        } else {
            assert(parts =~= Map::<(Generation, ResourceId), Element<Content>>::empty());
            lemma_combine_empty::<(Generation, ResourceId), Element<Content>>();
        }
        assert forall|g: Generation| #[trigger]
            m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access == model::Access::Rearrange
                implies m.resources[r].deciding == Some(g) by {}
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) implies fragment_valid(m, k) by {
        assert(holds_cap(count, slot, k.1));
        assert(m.loans[k.0].resources == seq![k.1]);
        assert(m.loans[k.0].resources[0] == k.1);
    }
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) implies loan_valid(m, g) by {
        let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g;
        assert(m.loans[g].resources == seq![r]);
        assert(m.fragments.contains_key((g, r)));
        assert forall|i: int| 0 <= i < m.loans[g].resources.len() implies m.fragments.contains_key(
            (g, #[trigger] m.loans[g].resources[i]),
        ) by {
            assert(i == 0);
        }
    }
    assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies quota_valid(m, q) by {
        assert(q == SLOTS);
        lemma_cnode_draws(count);
        assert(draws(m.resources, q) =~= Map::new(
            cnode(count),
            |r: ResourceId| Element::<()>::Frac(1, ()),
        ));
    }
}

// ---------------------------------------------------------------------------
// The steps of a shape
// ---------------------------------------------------------------------------

/// Lending the free slot `r0` for `term` with `access` is the Lend of the whole, or the Publish
/// of its content and the Lend of every share.
pub proof fn lemma_lend_next(
    count: nat,
    slot: spec_fn(ResourceId) -> Cap,
    next: Generation,
    holder: Holder,
    r0: ResourceId,
    access: Access,
    term: Term,
)
    requires
        rep_inv(count, slot, next),
        1 <= r0 <= count,
        slot(r0) is None,
        next < u64::MAX,
    ensures
        rep_inv(count, update(slot, r0, Some((next, access, term))), (next + 1) as Generation),
        reachable(
            abstraction_of(count, slot, next, holder),
            abstraction_of(
                count,
                update(slot, r0, Some((next, access, term))),
                (next + 1) as Generation,
                holder,
            ),
        ),
{
    let after = update(slot, r0, Some((next, access, term)));
    let m = abstraction_of(count, slot, next, holder);
    let m2 = abstraction_of(count, after, (next + 1) as Generation, holder);
    assert(rep_inv(count, after, (next + 1) as Generation)) by {
        assert forall|r: ResourceId| #[trigger] holds_cap(count, after, r) implies generation(after, r) < next
            + 1 by {
            if r != r0 {
                assert(holds_cap(count, slot, r));
            }
        }
        assert forall|r1: ResourceId, r2: ResourceId|
            #[trigger] holds_cap(count, after, r1) && #[trigger] holds_cap(count, after, r2) && r1 != r2 implies generation(
            after,
            r1,
        ) != generation(after, r2) by {
            if r1 != r0 {
                assert(holds_cap(count, slot, r1));
            }
            if r2 != r0 {
                assert(holds_cap(count, slot, r2));
            }
        }
    }
    lemma_abstraction(count, slot, next, holder);
    lemma_abstraction(count, after, (next + 1) as Generation, holder);
    lemma_abstraction_inv(count, slot, next, holder);
    // The model the Lend starts from: `m` itself to lend the whole, `m` with `r0`'s content
    // published to lend shares.
    let content = match access {
        Access::Write => Element::Excl(Content::Named(r0)),
        Access::Read => Element::Frac(WHOLE, Content::Named(r0)),
    };
    let m1 = match access {
        Access::Write => m,
        Access::Read => set_content(m, r0, content),
    };
    let share: u64 = match access {
        Access::Write => 1,
        Access::Read => WHOLE,
    };
    let items = seq![(r0, permission(access))];
    if access == Access::Read {
        assert(can_publish(m, r0));
        assert(value_of(m.resources[r0].content) == Content::Named(r0));
        lemma_next_publish(m, r0);
    }
    assert(m1.resources[r0] == Record { content, ..record(r0, None) });
    assert(lendable(m1, r0, permission(access), share));
    assert(item_resources(items) =~= seq![r0]);
    assert(item_resources(items).no_duplicates());
    assert(items.last() == (r0, permission(access)));
    assert(mount_items(m1, items) == 0) by {
        assert(items.drop_last() =~= Seq::<(ResourceId, model::Access)>::empty());
        assert(mount_items(m1, Seq::<(ResourceId, model::Access)>::empty()) == 0);
    }
    assert(can_lend(m1, share, items));
    // The Lend of one item is the opening of the loan and the lending of its fragment.
    let o = open(m1, holder, term);
    assert(items.drop_last() =~= Seq::<(ResourceId, model::Access)>::empty());
    assert(lend_items(o, next, share, items.drop_last()) == o);
    let l = lend(m1, holder, term, share, items);
    assert(l == lend_one(o, next, share, r0, permission(access)));
    assert(l.resources =~= m2.resources) by {
        assert forall|r: ResourceId| #[trigger] l.resources.contains_key(r) implies l.resources[r]
            == m2.resources[r] by {
            if r == r0 {
                assert(after(r0) == Some((next, access, term)));
            } else {
                assert(after(r) == slot(r));
            }
        }
    }
    assert(l.fragments =~= m2.fragments) by {
        assert forall|k: (Generation, ResourceId)| #[trigger] l.fragments.contains_key(k)
            <==> m2.fragments.contains_key(k) by {
            if k.1 != r0 {
                assert(after(k.1) == slot(k.1));
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] l.fragments.contains_key(k) implies l.fragments[k]
            == m2.fragments[k] by {
            if k.1 != r0 {
                assert(after(k.1) == slot(k.1));
            }
        }
    }
    assert(l.loans =~= m2.loans) by {
        assert forall|g: Generation| #[trigger] l.loans.contains_key(g) <==> m2.loans.contains_key(g) by {
            if l.loans.contains_key(g) && g != next {
                let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g;
                assert(holds_cap(count, after, r) && generation(after, r) == g);
            }
            if m2.loans.contains_key(g) && g != next {
                let r = choose|r: ResourceId| holds_cap(count, after, r) && generation(after, r) == g;
                assert(r != r0);
                assert(holds_cap(count, slot, r) && generation(slot, r) == g);
            }
            if g == next {
                assert(holds_cap(count, after, r0) && generation(after, r0) == g);
            }
        }
        assert forall|g: Generation| #[trigger] l.loans.contains_key(g) implies l.loans[g] == m2.loans[g] by {
            if g == next {
                assert(holds_cap(count, after, r0));
            } else {
                let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g;
                assert(r != r0);
                assert(holds_cap(count, after, r) && after(r) == slot(r));
            }
        }
    }
    assert(l.quotas =~= m2.quotas);
    assert(l =~= m2);
    lemma_next_lend(m1, holder, term, share, items);
    if access == Access::Read {
        lemma_reachable_next(m, m1);
        lemma_reachable_next(m1, m2);
        lemma_reachable_trans(m, m1, m2);
    } else {
        lemma_reachable_next(m, m2);
    }
}

/// Ending the loan slot `r0` names is its Return, after which the core commits what was written
/// or collects every share.
pub proof fn lemma_end_next(
    count: nat,
    slot: spec_fn(ResourceId) -> Cap,
    next: Generation,
    holder: Holder,
    r0: ResourceId,
)
    requires
        rep_inv(count, slot, next),
        holds_cap(count, slot, r0),
    ensures
        rep_inv(count, update(slot, r0, None), next),
        reachable(abstraction_of(count, slot, next, holder), abstraction_of(count, update(slot, r0, None), next, holder)),
{
    let after = update(slot, r0, None);
    let (g, access, term) = slot(r0)->Some_0;
    let m = abstraction_of(count, slot, next, holder);
    let m2 = abstraction_of(count, after, next, holder);
    assert(rep_inv(count, after, next)) by {
        assert forall|r: ResourceId| #[trigger] holds_cap(count, after, r) implies generation(after, r) < next by {
            assert(holds_cap(count, slot, r));
        }
        assert forall|r1: ResourceId, r2: ResourceId|
            #[trigger] holds_cap(count, after, r1) && #[trigger] holds_cap(count, after, r2) && r1 != r2 implies generation(
            after,
            r1,
        ) != generation(after, r2) by {
            assert(holds_cap(count, slot, r1) && holds_cap(count, slot, r2));
        }
    }
    lemma_abstraction(count, slot, next, holder);
    lemma_abstraction(count, after, next, holder);
    lemma_abstraction_inv(count, slot, next, holder);
    assert(m.loans.contains_key(g));
    assert(m.loans[g].resources == seq![r0]);
    // The Return: the loan's one fragment comes back.
    let e1 = end_one(m, g, false, Map::empty());
    assert(m.loans[g].resources.last() == r0);
    assert(seq![r0].drop_last() =~= Seq::<ResourceId>::empty());
    assert(end_all(e1, g, false, Map::empty()) == e1);
    assert(end_all(m, g, false, Map::empty()) == e1);
    let e = ended(m, g, false, Map::empty(), false);
    assert(e == close(e1, g));
    let written = end_record(m.resources[r0], m.fragments[(g, r0)], false, Map::empty());
    assert(written.lent == Element::<Content>::Unit);
    assert(e.resources == m.resources.insert(r0, written));
    assert(e.fragments == m.fragments.remove((g, r0)));
    lemma_next_return(m, g);
    // The core's own step on what came back whole.
    let n = match access {
        Access::Write => set_content(e, r0, Element::Excl(Content::Named(r0))),
        Access::Read => set_content(e, r0, Element::Excl(value_of(e.resources[r0].content))),
    };
    if access == Access::Write {
        assert(written.content == Element::Excl(Content::Written));
        assert(can_commit(e, r0));
        lemma_next_commit(e, r0, r0);
    } else {
        assert(written.content == Element::Frac(WHOLE, Content::Named(r0)));
        assert(can_reclaim(e, r0));
        lemma_next_reclaim(e, r0);
    }
    assert(n.resources =~= m2.resources) by {
        assert forall|r: ResourceId| #[trigger] n.resources.contains_key(r) implies n.resources[r]
            == m2.resources[r] by {
            if r != r0 {
                assert(after(r) == slot(r));
            }
        }
    }
    assert(n.fragments =~= m2.fragments) by {
        assert forall|k: (Generation, ResourceId)| #[trigger] n.fragments.contains_key(k)
            <==> m2.fragments.contains_key(k) by {
            if k.1 != r0 {
                assert(after(k.1) == slot(k.1));
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] n.fragments.contains_key(k) implies n.fragments[k]
            == m2.fragments[k] by {
            assert(k.1 != r0);
            assert(after(k.1) == slot(k.1));
        }
    }
    assert(n.loans =~= m2.loans) by {
        assert forall|h: Generation| #[trigger] n.loans.contains_key(h) <==> m2.loans.contains_key(h) by {
            if n.loans.contains_key(h) {
                let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == h;
                assert(r != r0);
                assert(holds_cap(count, after, r) && generation(after, r) == h);
            }
            if m2.loans.contains_key(h) {
                let r = choose|r: ResourceId| holds_cap(count, after, r) && generation(after, r) == h;
                assert(holds_cap(count, slot, r) && generation(slot, r) == h);
                assert(r != r0);
            }
        }
        assert forall|h: Generation| #[trigger] n.loans.contains_key(h) implies n.loans[h] == m2.loans[h] by {
            let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == h;
            assert(r != r0);
            assert(holds_cap(count, after, r) && after(r) == slot(r));
        }
    }
    assert(n =~= m2);
    lemma_reachable_next(m, e);
    lemma_reachable_next(e, m2);
    lemma_reachable_trans(m, e, m2);
}

/// A new slot is drawn from the quota, written by the core under a loan of its own, and
/// committed: the slot's resource the core holds whole with committed content.
pub proof fn lemma_grow_next(
    count: nat,
    slot: spec_fn(ResourceId) -> Cap,
    next: Generation,
    holder: Holder,
)
    requires
        rep_inv(count, slot, next),
        count < MAX_NUMBER,
        next < u64::MAX,
    ensures
        rep_inv(count + 1, update(slot, (count + 1) as ResourceId, None), (next + 1) as Generation),
        reachable(
            abstraction_of(count, slot, next, holder),
            abstraction_of(
                count + 1,
                update(slot, (count + 1) as ResourceId, None),
                (next + 1) as Generation,
                holder,
            ),
        ),
{
    let r0 = (count + 1) as ResourceId;
    let after = update(slot, r0, None);
    let m = abstraction_of(count, slot, next, holder);
    let m2 = abstraction_of(count + 1, after, (next + 1) as Generation, holder);
    assert forall|r: ResourceId| holds_cap(count + 1, after, r) <==> #[trigger] holds_cap(count, slot, r) by {}
    assert(rep_inv(count + 1, after, (next + 1) as Generation)) by {
        assert forall|r: ResourceId| #[trigger] holds_cap(count + 1, after, r) implies generation(after, r)
            < next + 1 by {
            assert(holds_cap(count, slot, r));
        }
        assert forall|r1: ResourceId, r2: ResourceId|
            #[trigger] holds_cap(count + 1, after, r1) && #[trigger] holds_cap(count + 1, after, r2) && r1
                != r2 implies generation(after, r1) != generation(after, r2) by {
            assert(holds_cap(count, slot, r1) && holds_cap(count, slot, r2));
        }
    }
    lemma_abstraction(count, slot, next, holder);
    lemma_abstraction(count + 1, after, (next + 1) as Generation, holder);
    lemma_abstraction_inv(count, slot, next, holder);
    // Draw.
    let d = draw(m, SLOTS, r0, Kind::Page, 1);
    assert(can_draw(m, SLOTS, r0, 1));
    lemma_next_draw(m, SLOTS, r0, Kind::Page, 1);
    // The core writes it, under a loan of its own.
    let items = seq![(r0, model::Access::Whole)];
    assert(item_resources(items) =~= seq![r0]);
    assert(items.drop_last() =~= Seq::<(ResourceId, model::Access)>::empty());
    assert(items.last() == (r0, model::Access::Whole));
    assert(mount_items(d, Seq::<(ResourceId, model::Access)>::empty()) == 0);
    assert(mount_items(d, items) == 0);
    assert(can_lend(d, 1, items));
    let o = open(d, Holder::Core, Term::Completion);
    assert(lend_items(o, next, 1, items.drop_last()) == o);
    let l = lend(d, Holder::Core, Term::Completion, 1, items);
    assert(l == lend_one(o, next, 1, r0, model::Access::Whole));
    lemma_next_lend(d, Holder::Core, Term::Completion, 1, items);
    // Its loan returns, with the content written.
    assert(l.loans.contains_key(next));
    assert(l.loans[next].resources == seq![r0]);
    let e1 = end_one(l, next, false, Map::empty());
    assert(seq![r0].drop_last() =~= Seq::<ResourceId>::empty());
    assert(end_all(e1, next, false, Map::empty()) == e1);
    assert(end_all(l, next, false, Map::empty()) == e1);
    let e = ended(l, next, false, Map::empty(), false);
    assert(e == close(e1, next));
    lemma_next_return(l, next);
    // The core commits it.
    let c = set_content(e, r0, Element::Excl(Content::Named(r0)));
    assert(can_commit(e, r0));
    lemma_next_commit(e, r0, r0);
    lemma_cnode(count + 1);
    assert(c.resources =~= m2.resources) by {
        assert forall|r: ResourceId| #[trigger] c.resources.contains_key(r) implies c.resources[r]
            == m2.resources[r] by {
            if r != r0 {
                assert(after(r) == slot(r));
            }
        }
    }
    assert(!m.fragments.contains_key((next, r0)));
    assert(c.fragments =~= m2.fragments) by {
        assert forall|k: (Generation, ResourceId)| #[trigger] c.fragments.contains_key(k)
            <==> m2.fragments.contains_key(k) by {
            if 1 <= k.1 <= count {
                assert(after(k.1) == slot(k.1));
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] c.fragments.contains_key(k) implies c.fragments[k]
            == m2.fragments[k] by {
            assert(after(k.1) == slot(k.1));
        }
    }
    assert(!m.loans.contains_key(next)) by {
        if m.loans.contains_key(next) {
            let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == next;
        }
    }
    assert(c.loans =~= m2.loans) by {
        assert forall|g: Generation| #[trigger] c.loans.contains_key(g) <==> m2.loans.contains_key(g) by {
            if c.loans.contains_key(g) {
                let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g;
                assert(holds_cap(count + 1, after, r) && generation(after, r) == g);
            }
            if m2.loans.contains_key(g) {
                let r = choose|r: ResourceId| holds_cap(count + 1, after, r) && generation(after, r) == g;
                assert(holds_cap(count, slot, r) && generation(slot, r) == g);
            }
        }
        assert forall|g: Generation| #[trigger] c.loans.contains_key(g) implies c.loans[g] == m2.loans[g] by {
            let r = choose|r: ResourceId| holds_cap(count, slot, r) && generation(slot, r) == g;
            assert(holds_cap(count + 1, after, r) && after(r) == slot(r));
        }
    }
    assert(c.quotas =~= m2.quotas);
    assert(c =~= m2);
    lemma_reachable_next(m, d);
    lemma_reachable_next(d, l);
    lemma_reachable_next(l, e);
    lemma_reachable_next(e, m2);
    lemma_reachable_trans(m, d, l);
    lemma_reachable_trans(m, l, e);
    lemma_reachable_trans(m, e, m2);
}

// ---------------------------------------------------------------------------
// The abstraction of a table
// ---------------------------------------------------------------------------

impl<T> Handles<T> {
    /// What slot `r` of the table names (none beyond its slots).
    pub closed spec fn cslot(&self, r: ResourceId) -> Cap {
        if 1 <= r <= self.slots@.len() {
            cap(self.slots@[r - 1])
        } else {
            None
        }
    }

    /// The ledger state the table names: what its instance, `holder`, holds of the ledger.
    pub closed spec fn abstraction(&self, holder: Holder) -> Model {
        abstraction_of(self.slots@.len(), |r: ResourceId| self.cslot(r), self.next, holder)
    }

    /// The table's slots and loans are a shape of an abstraction.
    pub(super) proof fn lemma_rep_inv(&self)
        requires
            self.wf(),
        ensures
            rep_inv(self.slots@.len(), |r: ResourceId| self.cslot(r), self.next),
    {
        let slot = |r: ResourceId| self.cslot(r);
        self.lemma_slots();
        assert forall|r: ResourceId| #[trigger] holds_cap(self.slots@.len(), slot, r) implies generation(
            slot,
            r,
        ) < self.next by {
            assert(self.slots@[r - 1] is Some);
        }
        assert forall|r1: ResourceId, r2: ResourceId|
            #[trigger] holds_cap(self.slots@.len(), slot, r1) && #[trigger] holds_cap(
                self.slots@.len(),
                slot,
                r2,
            ) && r1 != r2 implies generation(slot, r1) != generation(slot, r2) by {
            assert(self.slots@[r1 - 1] is Some);
            assert(self.slots@[r2 - 1] is Some);
        }
    }

    /// The table's invariant implies the ledger's invariant of its abstraction.
    pub proof fn lemma_abstraction_inv(&self, holder: Holder)
        requires
            self.wf(),
        ensures
            inv(self.abstraction(holder)),
    {
        self.lemma_rep_inv();
        lemma_abstraction_inv(self.slots@.len(), |r: ResourceId| self.cslot(r), self.next, holder);
    }

    /// Two tables whose slots name the same, with the same next generation, have one abstraction.
    pub(super) proof fn lemma_same_abstraction(&self, post: &Self)
        requires
            self.wf(),
            post.slots@.len() == self.slots@.len(),
            post.next == self.next,
            forall|i: int| 0 <= i < self.slots@.len() ==> #[trigger] cap(post.slots@[i]) == cap(
                self.slots@[i],
            ),
        ensures
            forall|holder: Holder| #[trigger] post.abstraction(holder) == self.abstraction(holder),
            self.reachable(post),
    {
        self.lemma_rep_inv();
        assert forall|holder: Holder| #[trigger] post.abstraction(holder) == self.abstraction(holder) by {
            let a = |r: ResourceId| self.cslot(r);
            let b = |r: ResourceId| post.cslot(r);
            assert forall|r: ResourceId| 1 <= r <= self.slots@.len() implies #[trigger] a(r) == b(r) by {
                assert(cap(post.slots@[r - 1]) == cap(self.slots@[r - 1]));
            }
            lemma_abstraction_same(self.slots@.len(), a, b, self.next, holder);
        }
        assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
            lemma_reachable_refl(self.abstraction(holder));
            assert(post.abstraction(holder) == self.abstraction(holder));
        }
    }

    /// A table whose slot `idx` ends the loan it named (it is freed, or its object reborrowed), all
    /// else alike: its abstraction follows by the loan's Return and the core's step on what came back.
    pub(super) proof fn lemma_end_abstraction(&self, post: &Self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            post.slots@.len() == self.slots@.len(),
            post.next == self.next,
            cap(self.slots@[idx]) is Some,
            cap(post.slots@[idx]) is None,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> #[trigger] cap(post.slots@[i])
                == cap(self.slots@[i]),
        ensures
            forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)),
    {
        self.lemma_rep_inv();
        let count = self.slots@.len();
        let slot = |r: ResourceId| self.cslot(r);
        let r0 = (idx + 1) as ResourceId;
        assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
            lemma_end_next(count, slot, self.next, holder, r0);
            let after = update(slot, r0, None);
            let b = |r: ResourceId| post.cslot(r);
            assert forall|r: ResourceId| 1 <= r <= count implies #[trigger] after(r) == b(r) by {
                if r != r0 {
                    assert(cap(post.slots@[r - 1]) == cap(self.slots@[r - 1]));
                }
            }
            lemma_abstraction_same(count, after, b, self.next, holder);
        }
    }

    /// A table whose free slot `idx` (or one whose object is reborrowed) names a new loan of the
    /// table's next generation, all else alike: its abstraction follows by the loan's Lend.
    pub(super) proof fn lemma_lend_abstraction(&self, post: &Self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            post.slots@.len() == self.slots@.len(),
            post.next == self.next + 1,
            cap(self.slots@[idx]) is None,
            cap(post.slots@[idx]) is Some,
            cap(post.slots@[idx])->Some_0.0 == self.next,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> #[trigger] cap(post.slots@[i])
                == cap(self.slots@[i]),
        ensures
            forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)),
    {
        self.lemma_rep_inv();
        let count = self.slots@.len();
        let slot = |r: ResourceId| self.cslot(r);
        let r0 = (idx + 1) as ResourceId;
        let (_, access, term) = cap(post.slots@[idx])->Some_0;
        assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
            lemma_lend_next(count, slot, self.next, holder, r0, access, term);
            let after = update(slot, r0, Some((self.next, access, term)));
            let b = |r: ResourceId| post.cslot(r);
            assert forall|r: ResourceId| 1 <= r <= count implies #[trigger] after(r) == b(r) by {
                if r != r0 {
                    assert(cap(post.slots@[r - 1]) == cap(self.slots@[r - 1]));
                }
            }
            lemma_abstraction_same(count, after, b, (self.next + 1) as Generation, holder);
        }
    }

    /// A table whose slot `idx` names, in place of what it named, a new loan of the table's next
    /// generation, all else alike: its abstraction follows by the Return of the old loan, if any, and
    /// the Lend of the new one.
    pub(super) proof fn lemma_renew_abstraction(&self, post: &Self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            post.slots@.len() == self.slots@.len(),
            post.next == self.next + 1,
            cap(post.slots@[idx]) is Some,
            cap(post.slots@[idx])->Some_0.0 == self.next,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> #[trigger] cap(post.slots@[i])
                == cap(self.slots@[i]),
        ensures
            forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)),
    {
        self.lemma_rep_inv();
        let count = self.slots@.len();
        let slot = |r: ResourceId| self.cslot(r);
        let r0 = (idx + 1) as ResourceId;
        let (_, access, term) = cap(post.slots@[idx])->Some_0;
        assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
            let freed = if slot(r0) is Some {
                lemma_end_next(count, slot, self.next, holder, r0);
                update(slot, r0, None)
            } else {
                lemma_reachable_refl(self.abstraction(holder));
                assert forall|r: ResourceId| 1 <= r <= count implies #[trigger] slot(r) == update(
                    slot,
                    r0,
                    None,
                )(r) by {}
                lemma_abstraction_same(count, slot, update(slot, r0, None), self.next, holder);
                update(slot, r0, None)
            };
            lemma_lend_next(count, freed, self.next, holder, r0, access, term);
            let after = update(freed, r0, Some((self.next, access, term)));
            let b = |r: ResourceId| post.cslot(r);
            assert forall|r: ResourceId| 1 <= r <= count implies #[trigger] after(r) == b(r) by {
                if r != r0 {
                    assert(cap(post.slots@[r - 1]) == cap(self.slots@[r - 1]));
                }
            }
            lemma_abstraction_same(count, after, b, (self.next + 1) as Generation, holder);
            lemma_reachable_trans(
                self.abstraction(holder),
                abstraction_of(count, freed, self.next, holder),
                post.abstraction(holder),
            );
        }
    }

    /// A table whose slot `idx` names nothing any more (it is freed, or its object reborrowed), all
    /// else alike: its abstraction follows by the Return of the loan the slot named, if any.
    pub(super) proof fn lemma_free_abstraction(&self, post: &Self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            post.slots@.len() == self.slots@.len(),
            post.next == self.next,
            cap(post.slots@[idx]) is None,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> #[trigger] cap(post.slots@[i])
                == cap(self.slots@[i]),
        ensures
            forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)),
    {
        if cap(self.slots@[idx]) is Some {
            self.lemma_end_abstraction(post, idx);
        } else {
            assert forall|i: int| 0 <= i < self.slots@.len() implies #[trigger] cap(post.slots@[i])
                == cap(self.slots@[i]) by {}
            self.lemma_same_abstraction(post);
            assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
                lemma_reachable_refl(self.abstraction(holder));
            }
        }
    }

    /// A table with a new entry in slot `idx`, naming a loan of the generation before the
    /// table's next: a free slot of the table, or a new slot after its last whose preparation
    /// took the generation before the loan's. Its abstraction follows by the new slot's Draw, write and
    /// Commit if it is new, and the loan's Lend.
    pub(super) proof fn lemma_insert_abstraction(&self, post: &Self, idx: int)
        requires
            self.wf(),
            0 <= idx < post.slots@.len(),
            post.slots@.len() == self.slots@.len() ==> {
                &&& cap(self.slots@[idx]) is None
                &&& post.next == self.next + 1
            },
            post.slots@.len() != self.slots@.len() ==> {
                &&& post.slots@.len() == self.slots@.len() + 1
                &&& idx == self.slots@.len()
                &&& self.slots@.len() < MAX_NUMBER
                &&& post.next == self.next + 2
            },
            cap(post.slots@[idx]) is Some,
            cap(post.slots@[idx])->Some_0.0 == post.next - 1,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> #[trigger] cap(post.slots@[i])
                == cap(self.slots@[i]),
        ensures
            forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)),
    {
        if post.slots@.len() == self.slots@.len() {
            self.lemma_lend_abstraction(post, idx);
        } else {
            self.lemma_rep_inv();
            let count = self.slots@.len();
            let slot = |r: ResourceId| self.cslot(r);
            let r0 = (count + 1) as ResourceId;
            let (_, access, term) = cap(post.slots@[idx])->Some_0;
            assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
                lemma_grow_next(count, slot, self.next, holder);
                let grown = update(slot, r0, None);
                let after = (self.next + 1) as Generation;
                lemma_lend_next(count + 1, grown, after, holder, r0, access, term);
                let lent = update(grown, r0, Some((after, access, term)));
                let b = |r: ResourceId| post.cslot(r);
                assert forall|r: ResourceId| 1 <= r <= count + 1 implies #[trigger] lent(r) == b(r) by {
                    if r != r0 {
                        assert(cap(post.slots@[r - 1]) == cap(self.slots@[r - 1]));
                    }
                }
                lemma_abstraction_same(count + 1, lent, b, (after + 1) as Generation, holder);
                lemma_reachable_trans(
                    self.abstraction(holder),
                    abstraction_of(count + 1, grown, after, holder),
                    post.abstraction(holder),
                );
            }
        }
    }

    /// The abstraction of `post` follows from this table's by steps the ledger accepts, whoever the
    /// table's instance is.
    pub open spec fn reachable(&self, post: &Self) -> bool {
        forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder))
    }

    /// A table's abstraction follows from itself.
    pub(super) proof fn lemma_reachable_refl(&self)
        ensures
            self.reachable(self),
    {
        assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), self.abstraction(holder)) by {
            lemma_reachable_refl(self.abstraction(holder));
        }
    }

    /// Steps compose.
    pub(super) proof fn lemma_reachable_trans(&self, mid: &Self, post: &Self)
        requires
            self.reachable(mid),
            mid.reachable(post),
        ensures
            self.reachable(post),
    {
        assert forall|holder: Holder| #[trigger] reachable(self.abstraction(holder), post.abstraction(holder)) by {
            assert(reachable(self.abstraction(holder), mid.abstraction(holder)));
            assert(reachable(mid.abstraction(holder), post.abstraction(holder)));
            lemma_reachable_trans(self.abstraction(holder), mid.abstraction(holder), post.abstraction(holder));
        }
    }
}

// ---------------------------------------------------------------------------
// The ledger's theorems, of the tables
// ---------------------------------------------------------------------------

/// **Theorem 2 (isolation), of a table.** A handle reaches its object for a use only through a
/// fragment of the table's abstraction: the fragment of the loan its entry names, held by the table's
/// instance, whose access permits the use (the ledger's `allowed`).
pub proof fn theorem_handles_isolation<T>(
    table: &Handles<T>,
    holder: Holder,
    handle: Handle,
    interface: &'static str,
    access: Access,
)
    requires
        table.wf(),
        table.check_spec(handle, interface, access),
    ensures
        allowed(
            table.abstraction(holder),
            holder,
            table.view_map()[handle].loan,
            spec_number(handle) as ResourceId,
            permission(access),
        ),
{
    table.lemma_rep_inv();
    table.lemma_slots();
    let r = spec_number(handle) as ResourceId;
    let slot = |x: ResourceId| table.cslot(x);
    lemma_abstraction(table.slots@.len(), slot, table.next, holder);
    assert(holds_cap(table.slots@.len(), slot, r));
    let e = table.view_map()[handle];
    assert(slot(r) == Some((e.loan, e.access, e.term)));
}

/// **Theorem 5 (reclamation), of a table.** The loan of a handle whose entry the table no longer
/// holds (its term ended, it was released, taken back, or reborrowed) is not live in the table's
/// abstraction, and once a loan is not live, no sequence of steps the ledger accepts makes it live
/// again: what the instance held through the handle came back to the ledger, and nothing it does
/// with the handle afterwards reaches it.
pub proof fn theorem_handles_reclamation<T>(
    pre: &Handles<T>,
    post: &Handles<T>,
    holder: Holder,
    handle: Handle,
)
    requires
        pre.wf(),
        post.wf(),
        pre.visible(handle),
        !post.visible(handle),
        post.spec_next() >= pre.spec_next(),
        forall|h: Handle| #[trigger] post.view_map().dom().contains(h) && h != handle ==> (
            pre.view_map().dom().contains(h) && post.view_map()[h].loan == pre.view_map()[h].loan)
            || pre.spec_next() <= post.view_map()[h].loan,
        post.view_map().dom().contains(handle) ==> post.view_map()[handle].loan
            == pre.view_map()[handle].loan || pre.spec_next() <= post.view_map()[handle].loan,
    ensures
        !post.abstraction(holder).loans.contains_key(pre.view_map()[handle].loan),
        forall|later: Model| #[trigger] reachable(post.abstraction(holder), later) ==> !later.loans.contains_key(
            pre.view_map()[handle].loan,
        ),
{
    let g = pre.view_map()[handle].loan;
    pre.lemma_slots();
    post.lemma_slots();
    post.lemma_rep_inv();
    post.lemma_abstraction_inv(holder);
    let slot = |x: ResourceId| post.cslot(x);
    lemma_abstraction(post.slots@.len(), slot, post.next, holder);
    assert(g < pre.next);
    assert(!post.abstraction(holder).loans.contains_key(g)) by {
        if post.abstraction(holder).loans.contains_key(g) {
            let r = choose|r: ResourceId| holds_cap(post.slots@.len(), slot, r) && generation(slot, r) == g;
            assert(post.slots@[r - 1] is Some);
            let h = post.handle_at(r - 1);
            assert(post.view_map().dom().contains(h));
            assert(post.view_map()[h].loan == g);
            if h == handle {
                assert(post.visible(handle));
            } else {
                assert(pre.view_map().dom().contains(h));
                assert(pre.view_map()[h].loan == g);
                assert(pre.slots@[spec_number(h) - 1] is Some);
                assert(pre.slots@[spec_number(handle) - 1] is Some);
                assert(spec_number(h) != spec_number(handle));
            }
        }
    }
    assert forall|later: Model| #[trigger] reachable(post.abstraction(holder), later) implies !later.loans.contains_key(g) by {
        lemma_reachable(post.abstraction(holder), later);
    }
}

} // verus!
