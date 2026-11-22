//! The ledger as a [`Machine`]: the executable tables, the inputs that change them, and the
//! outputs (effect tokens) that leave them.
//!
//! The state is Atmosphere's flat layout: one table from resource to its authoritative
//! [`Record`], one table of [`Fragment`]s named by `(generation, resource)`, the loans, the quotas
//! and the mount points' covered implementations. [`Ledger::model`] is their specification view,
//! and every `take` is proved to keep [`inv`] and to perform exactly the step of [`step`].

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::algebra::ResourceAlgebra;

use super::algebra::*;
use super::model::*;
use crate::collections::{DenseMap, FifoQueue};
use crate::decision::{Brand, Candidates, Pick};
use crate::machine::Machine;

verus! {

// NAME-PENDING: Refusal
/// Why the ledger refused an input. A refused input changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    UnknownQuota(QuotaId),
    UnknownResource(ResourceId),
    ResourceExists(ResourceId),
    /// A draw of nothing, or past the quota's limit.
    QuotaExceeded(QuotaId),
    /// The core does not hold the whole the operation needs: something of the resource is lent
    /// out, it is published, or it covers implementations.
    NotWhole(ResourceId),
    /// The resource cannot be lent as asked (Rule 2).
    NotLendable(ResourceId),
    /// A resource named twice in one loan, or a candidate picked twice.
    Duplicate(ResourceId),
    /// A loan of shares of two mount points.
    TwoMountPoints,
    /// A loan of nothing.
    EmptyLoan,
    /// No generation (or covering depth) is left.
    Exhausted,
    /// No live loan has this generation: it was never made, or it has ended.
    UnknownLoan(Generation),
    /// The loan holds no fragment of the resource, or not the right to rearrange it.
    NotHeld(Generation, ResourceId),
    /// The fragment does not permit the action, or another holder holds it.
    NotPermitted(Generation, ResourceId),
    /// The loan's term does not end, or is not reported, this way.
    WrongTerm(Generation),
    /// The content is not what the operation needs: written to commit, named to publish, shared
    /// to reclaim, an implementation to unmount.
    WrongContent(ResourceId),
    /// The resource is a mount point where one is not accepted, or is not one where one is needed.
    WrongKind(ResourceId),
}

/// Everything that reaches the ledger.
///
/// The core's own operations (draw, free, lend, commit, publish, reclaim, mount, unmount) are
/// plain values. Every response to a loan is made only by consuming or reading the token it
/// answers: the borrower's [`Loan`] ([`Loan::returned`], [`Loan::rearranged`], [`Loan::act`]),
/// the lender's [`Watch`] over the borrower ([`Watch::exited`], [`Watch::expired`],
/// [`Watch::timed_out`]) or a [`Fence`] ([`Fence::revoked`]). Its payload's fields are private
/// and it has no public constructor, so evidence of a borrower's end is a value only the lender's
/// side constructs, and only from what proves the end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Creates `resource` by drawing `amount` units from `quota` (Rule 1).
    Draw { quota: QuotaId, resource: ResourceId, kind: Kind, amount: u64 },
    /// Destroys `resource`, returning its units to its quota (Rule 1).
    Free { resource: ResourceId },
    /// Lends `items` to `holder` until `term` ends, each share with `share` units.
    Lend { holder: Holder, term: Term, share: u64, items: Vec<(ResourceId, Access)> },
    /// Private writes become readable content named `name`.
    Commit { resource: ResourceId, name: u64 },
    /// The whole becomes every share of its named content.
    Publish { resource: ResourceId },
    /// Every share has returned: the core recovers the whole.
    Reclaim { resource: ResourceId },
    /// Mounts `implementation` at `point`, covering the one mounted there.
    Mount { point: ResourceId, implementation: u64 },
    /// Unmounts the implementation at `point`, revealing the one it covered.
    Unmount { point: ResourceId },
    /// A holder asks to act through a fragment it holds; from [`Loan::act`].
    Act(Action),
    /// A loan's borrower returns every fragment; from [`Loan::returned`].
    Return(Return),
    /// A decision's answer; from [`Loan::rearranged`].
    Rearrange(Rearrangement),
    /// Evidence that a loan's borrower ended without returning; from [`Watch::exited`] or
    /// [`Fence::revoked`]. The loan ends: its shares and rights return, and every whole it held
    /// returns with its content undefined.
    End(Evidence),
    /// A plugin call ended without an answer; from [`Watch::expired`]. The loan ends as on
    /// evidence, and the mount point of a decision falls back.
    Expire(Expiry),
    /// A loan's borrower passed its time bound; from [`Watch::timed_out`]. It is a report, not
    /// evidence (Rule 3): the loan stays, and the ledger asks for the borrower to be fenced.
    TimedOut(Timeout),
}

/// Evidence that a borrower ended: the exit status of the local process that held the loan, or
/// confirmation that a fenced borrower's access was revoked; only [`Watch::exited`] and
/// [`Fence::revoked`] make one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evidence {
    generation: Generation,
    /// The exit status for a local process; `None` for a completed revocation.
    status: Option<i32>,
}

// NAME-PENDING: Expiry
/// The end of a plugin call that gave no answer; only [`Watch::expired`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expiry {
    generation: Generation,
}

/// A report that a borrower passed its time bound; only [`Watch::timed_out`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timeout {
    generation: Generation,
}

/// An action a holder asks to take through a fragment (Definition 3); only [`Loan::act`] makes
/// one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    holder: Holder,
    generation: Generation,
    resource: ResourceId,
    access: Access,
}

/// The return of a loan's every fragment; only [`Loan::returned`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Return {
    generation: Generation,
}

/// A decision's answer: each pick assigns a candidate to a candidate (Definition 4); only
/// [`Loan::rearranged`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rearrangement {
    generation: Generation,
    picks: Vec<(ResourceId, ResourceId)>,
}

/// Everything the ledger asks a backend to do, and what it records.
///
/// A [`Loan`], a [`Watch`] and a [`Fence`] are values only the ledger constructs (private fields,
/// no public constructor) and are not `Clone`: a borrower acts only under a loan it was handed and
/// answers it only by consuming it, and the lender's side reports a borrower's end only by
/// consuming the watch or fence of that loan. The records (`Allowed`, `Mounted`, `Refused`)
/// permit nothing.
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// A loan to its borrower.
    Lent(Loan),
    /// The lender's watch over the borrower of a loan whose term is not a mount: to whoever
    /// observes the borrower's end (the runtime that runs a call, the supervisor of a backend
    /// process, the transfer backend of a remote host).
    Watch(Watch),
    /// Fence the borrower of a loan that timed out, so its late writes have no effect.
    Fence(Fence),
    /// The action may be taken: the actor holds a fragment that permits it.
    Allowed(Action),
    /// The implementation now mounted at `point`, if any.
    Mounted { point: ResourceId, implementation: Option<u64> },
    /// The input was refused and changed nothing.
    Refused(Refusal),
}

/// A loan: the fragments lent to one holder until one term ends.
#[derive(Debug, PartialEq, Eq)]
pub struct Loan {
    generation: Generation,
    holder: Holder,
    term: Term,
    items: Vec<(ResourceId, Access)>,
}

// NAME-PENDING: Watch
/// The lender's watch over a loan's borrower: the only way to report the borrower's end without
/// its return.
#[derive(Debug, PartialEq, Eq)]
pub struct Watch {
    generation: Generation,
    term: Term,
}

// NAME-PENDING: Fence
/// A request to fence a loan's borrower: revoke its access (a remote host's memory registration,
/// a local process), after which its late writes have no effect.
#[derive(Debug, PartialEq, Eq)]
pub struct Fence {
    generation: Generation,
}

impl Evidence {
    pub closed spec fn spec_generation(&self) -> Generation {
        self.generation
    }

    pub closed spec fn spec_status(&self) -> Option<i32> {
        self.status
    }
}

impl Expiry {
    pub closed spec fn spec_generation(&self) -> Generation {
        self.generation
    }
}

impl Timeout {
    pub closed spec fn spec_generation(&self) -> Generation {
        self.generation
    }
}

impl Watch {
    pub closed spec fn spec_new(generation: Generation, term: Term) -> Watch {
        Watch { generation, term }
    }
}

impl Fence {
    pub closed spec fn spec_new(generation: Generation) -> Fence {
        Fence { generation }
    }
}

impl Action {
    pub closed spec fn spec_holder(&self) -> Holder {
        self.holder
    }

    pub closed spec fn spec_generation(&self) -> Generation {
        self.generation
    }

    pub closed spec fn spec_resource(&self) -> ResourceId {
        self.resource
    }

    pub closed spec fn spec_access(&self) -> Access {
        self.access
    }
}

impl Return {
    pub closed spec fn spec_generation(&self) -> Generation {
        self.generation
    }
}

impl Rearrangement {
    pub closed spec fn spec_generation(&self) -> Generation {
        self.generation
    }

    pub closed spec fn spec_picks(&self) -> Seq<(ResourceId, ResourceId)> {
        self.picks@
    }
}

impl Loan {
    pub closed spec fn spec_new(
        generation: Generation,
        holder: Holder,
        term: Term,
        items: Vec<(ResourceId, Access)>,
    ) -> Loan {
        Loan { generation, holder, term, items }
    }
}

/// The ledger's record of a loan: its holder, term, the resources of its fragments in the order
/// they were lent, and the mount point it holds a share of.
struct Lending {
    holder: Holder,
    term: Term,
    resources: Vec<ResourceId>,
    mount: Option<ResourceId>,
}

impl Lending {
    closed spec fn view(&self) -> LoanView {
        LoanView { holder: self.holder, term: self.term, resources: self.resources@, mount: self.mount }
    }
}

/// The ledger: the authoritative record of every resource and of every fragment lent out of it.
pub struct Ledger {
    resources: DenseMap<ResourceId, Record>,
    fragments: DenseMap<(Generation, ResourceId), Fragment>,
    loans: DenseMap<Generation, Lending>,
    quotas: DenseMap<QuotaId, Quota>,
    covered: DenseMap<(ResourceId, u64), u64>,
    next: Generation,
    outputs: FifoQueue<Output>,
    refusals: u64,
}

impl Ledger {
    /// The specification view of the tables.
    pub closed spec fn model(&self) -> Model {
        Model {
            resources: self.resources.map_view(),
            fragments: self.fragments.map_view(),
            loans: self.loans.map_view().map_values(|l: Lending| l.view()),
            quotas: self.quotas.map_view(),
            covered: self.covered.map_view(),
            next: self.next,
        }
    }

    /// The outputs not yet taken, oldest first.
    pub closed spec fn spec_outputs(&self) -> Seq<Output> {
        self.outputs@
    }

    /// The tables are well formed.
    pub closed spec fn wf(&self) -> bool {
        &&& self.resources.wf()
        &&& self.fragments.wf()
        &&& self.loans.wf()
        &&& self.quotas.wf()
        &&& self.covered.wf()
        &&& self.outputs.wf()
    }
}

// ---------------------------------------------------------------------------
// The step relation
// ---------------------------------------------------------------------------

/// A refused input changes nothing and gives one refusal.
pub open spec fn refused(pre: Ledger, post: Ledger) -> bool {
    &&& post.model() == pre.model()
    &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
    &&& post.spec_outputs().drop_last() == pre.spec_outputs()
    &&& post.spec_outputs().last() is Refused
}

/// The implementation a mount point's record names, if one is mounted.
pub open spec fn implementation_of(rec: Record) -> Option<u64> {
    if rec.content is Frac && value_of(rec.content) is Named {
        Some(value_of(rec.content)->Named_0)
    } else {
        None
    }
}

/// Ending loan `g` makes its mount point fall back.
pub open spec fn falls_back(
    m: Model,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
) -> bool {
    let mid = close(end_all(m, g, fault, picks), g);
    match m.loans[g].mount {
        None => false,
        Some(p) => (mid.resources[p].faulty || expire) && mid.resources[p].lent
            == Element::<Content>::Unit,
    }
}

/// The outputs after ending loan `g`: the implementation revealed, if its mount point fell back.
pub open spec fn ended_outputs(
    m: Model,
    out: Seq<Output>,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
) -> Seq<Output> {
    if falls_back(m, g, fault, picks, expire) {
        let p = m.loans[g].mount->Some_0;
        out.push(
            Output::Mounted {
                point: p,
                implementation: implementation_of(ended(m, g, fault, picks, expire).resources[p]),
            },
        )
    } else {
        out
    }
}

/// Loan `g` ends this step.
pub open spec fn ends(
    pre: Ledger,
    post: Ledger,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
) -> bool {
    &&& post.model() == ended(pre.model(), g, fault, picks, expire)
    &&& post.spec_outputs() == ended_outputs(
        pre.model(),
        pre.spec_outputs(),
        g,
        fault,
        picks,
        expire,
    )
}

/// The holder may act with `access` on `resource` through loan `g`.
pub open spec fn allowed(
    m: Model,
    holder: Holder,
    g: Generation,
    resource: ResourceId,
    access: Access,
) -> bool {
    &&& m.fragments.contains_key((g, resource))
    &&& m.fragments[(g, resource)].holder == holder
    &&& permits(m.fragments[(g, resource)].access, access)
}

/// The outputs of a loan: the loan itself, to its borrower, and unless its term is a mount, the
/// lender's watch over the borrower.
pub open spec fn lend_outputs(
    out: Seq<Output>,
    g: Generation,
    holder: Holder,
    term: Term,
    items: Vec<(ResourceId, Access)>,
) -> Seq<Output> {
    let lent = out.push(Output::Lent(Loan::spec_new(g, holder, term, items)));
    if term == Term::Mount {
        lent
    } else {
        lent.push(Output::Watch(Watch::spec_new(g, term)))
    }
}

/// Evidence fits the term it ends: an exit status ends a loan to a local backend process; a
/// completed revocation ends a loan to a backend or to a remote host.
pub open spec fn evidence_fits(status: Option<i32>, term: Term) -> bool {
    match status {
        Some(_) => term == Term::Completion,
        None => term == Term::Completion || term == Term::CrossHost,
    }
}

/// The ledger's step relation: an accepted input changes the state by its transition and gives
/// its outputs; any other input is refused.
pub open spec fn step(pre: Ledger, post: Ledger, input: Input) -> bool {
    let m = pre.model();
    let n = post.model();
    let out = pre.spec_outputs();
    let out2 = post.spec_outputs();
    match input {
        Input::Draw { quota, resource, kind, amount } => if can_draw(m, quota, resource, amount) {
            n == draw(m, quota, resource, kind, amount) && out2 == out
        } else {
            refused(pre, post)
        },
        Input::Free { resource } => if can_free(m, resource) {
            n == free(m, resource) && out2 == out
        } else {
            refused(pre, post)
        },
        Input::Lend { holder, term, share, items } => if can_lend(m, share, items@) {
            n == lend(m, holder, term, share, items@) && out2 == lend_outputs(
                out,
                m.next,
                holder,
                term,
                items,
            )
        } else {
            refused(pre, post)
        },
        Input::Commit { resource, name } => if can_commit(m, resource) {
            n == set_content(m, resource, Element::Excl(Content::Named(name))) && out2 == out
        } else {
            refused(pre, post)
        },
        Input::Publish { resource } => if can_publish(m, resource) {
            n == set_content(
                m,
                resource,
                Element::Frac(WHOLE, value_of(m.resources[resource].content)),
            ) && out2 == out
        } else {
            refused(pre, post)
        },
        Input::Reclaim { resource } => if can_reclaim(m, resource) {
            n == set_content(m, resource, Element::Excl(value_of(m.resources[resource].content)))
                && out2 == out
        } else {
            refused(pre, post)
        },
        Input::Mount { point, implementation } => if can_mount(m, point) {
            n == mount(m, point, implementation) && out2 == out.push(
                Output::Mounted { point, implementation: Some(implementation) },
            )
        } else {
            refused(pre, post)
        },
        Input::Unmount { point } => if can_unmount(m, point) {
            n == unmount(m, point) && out2 == out.push(
                Output::Mounted { point, implementation: implementation_of(n.resources[point]) },
            )
        } else {
            refused(pre, post)
        },
        Input::Act(a) => if allowed(
            m,
            a.spec_holder(),
            a.spec_generation(),
            a.spec_resource(),
            a.spec_access(),
        ) {
            n == m && out2 == out.push(Output::Allowed(a))
        } else {
            refused(pre, post)
        },
        Input::Return(x) => if m.loans.contains_key(x.spec_generation()) {
            ends(pre, post, x.spec_generation(), false, Map::empty(), false)
        } else {
            refused(pre, post)
        },
        Input::Rearrange(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call && valid_picks(
                m,
                g,
                x.spec_picks(),
            ) {
                ends(pre, post, g, false, pick_map(x.spec_picks()), false)
            } else {
                refused(pre, post)
            }
        },
        Input::End(e) => {
            let g = e.spec_generation();
            if m.loans.contains_key(g) && evidence_fits(e.spec_status(), m.loans[g].term) {
                ends(pre, post, g, true, Map::empty(), false)
            } else {
                refused(pre, post)
            }
        },
        Input::Expire(x) => {
            let g = x.spec_generation();
            if m.loans.contains_key(g) && m.loans[g].term == Term::Call {
                ends(pre, post, g, true, Map::empty(), true)
            } else {
                refused(pre, post)
            }
        },
        Input::TimedOut(t) => {
            let g = t.spec_generation();
            if m.loans.contains_key(g) && (m.loans[g].term == Term::Completion || m.loans[g].term
                == Term::CrossHost) {
                n == m && out2 == out.push(Output::Fence(Fence::spec_new(g)))
            } else {
                refused(pre, post)
            }
        },
    }
}

// ---------------------------------------------------------------------------
// Executable pieces of the transitions
// ---------------------------------------------------------------------------

fn is_mount_point(kind: Kind) -> (res: bool)
    ensures
        res == (kind == Kind::MountPoint),
{
    match kind {
        Kind::MountPoint => true,
        _ => false,
    }
}

fn is_unit(e: Element<Content>) -> (res: bool)
    ensures
        res == (e == Element::<Content>::Unit),
{
    match e {
        Element::Unit => true,
        _ => false,
    }
}

fn same_holder(a: Holder, b: Holder) -> (res: bool)
    ensures
        res == (a == b),
{
    match (a, b) {
        (Holder::Core, Holder::Core) => true,
        (Holder::Plugin(x), Holder::Plugin(y)) => x == y,
        (Holder::Backend(x), Holder::Backend(y)) => x == y,
        (Holder::Remote(x), Holder::Remote(y)) => x == y,
        (Holder::Implementation(x), Holder::Implementation(y)) => x == y,
        _ => false,
    }
}

fn permitted(held: Access, needed: Access) -> (res: bool)
    ensures
        res == permits(held, needed),
{
    match (held, needed) {
        (Access::Whole, Access::Whole) => true,
        (Access::Whole, Access::Share) => true,
        (Access::Share, Access::Share) => true,
        (Access::Rearrange, Access::Rearrange) => true,
        _ => false,
    }
}

fn is_call(term: Term) -> (res: bool)
    ensures
        res == (term == Term::Call),
{
    match term {
        Term::Call => true,
        _ => false,
    }
}

fn record_lendable_exec(rec: &Record, access: Access, share: u64) -> (res: bool)
    ensures
        res == record_lendable(*rec, access, share),
{
    match access {
        Access::Whole => !is_mount_point(rec.kind) && is_unit(rec.lent) && match rec.content {
            Element::Excl(_) => true,
            _ => false,
        },
        Access::Share => {
            share > 0 && !rec.faulty && match rec.content {
                Element::Frac(_, _) => true,
                _ => false,
            } && match rec.lent {
                Element::Unit => true,
                Element::Frac(s, _) => share <= WHOLE - s,
                _ => false,
            }
        },
        Access::Rearrange => !is_mount_point(rec.kind) && rec.deciding.is_none(),
    }
}

fn lent_element_exec(content: Element<Content>, access: Access, share: u64) -> (res: Element<
    Content,
>)
    requires
        content is Excl || content is Frac,
    ensures
        res == lent_element(content, access, share),
{
    match access {
        Access::Whole => content,
        Access::Share => match content {
            Element::Excl(v) => Element::Frac(share, v),
            Element::Frac(_, v) => Element::Frac(share, v),
            _ => Element::Unit,
        },
        Access::Rearrange => Element::Unit,
    }
}

/// The record after lending a fragment of it: `rec.lent` joined with the fragment's element.
fn lend_record_exec(rec: Record, access: Access, share: u64, g: Generation) -> (res: Record)
    requires
        authoritative(rec.content),
        fits(rec.lent, rec.content),
        record_lendable(rec, access, share),
    ensures
        res == lend_record(rec, access, share, g),
{
    match access {
        Access::Rearrange => Record { deciding: Some(g), ..rec },
        Access::Whole => Record { lent: rec.content, ..rec },
        Access::Share => {
            let v = match rec.content {
                Element::Frac(_, v) => v,
                _ => Content::Undefined,
            };
            let lent = match rec.lent {
                Element::Frac(s, _) => Element::Frac(share + s, v),
                _ => Element::Frac(share, v),
            };
            Record { lent, ..rec }
        },
    }
}

/// `l` without the returned element `e` ([`without`]).
fn without_exec(l: Element<Content>, e: Element<Content>) -> (res: Element<Content>)
    ensures
        res == without(l, e),
{
    match (l, e) {
        (_, Element::Unit) => l,
        (Element::Frac(s, v), Element::Frac(q, _)) => {
            if s <= q {
                Element::Unit
            } else {
                Element::Frac(s - q, v)
            }
        },
        _ => Element::Unit,
    }
}

/// The record after its fragment `f` of an ending loan returns ([`end_record`]).
fn end_record_exec(
    rec: Record,
    f: Fragment,
    fault: bool,
    picks: &DenseMap<ResourceId, ResourceId>,
) -> (res: Record)
    requires
        picks.wf(),
    ensures
        res == end_record(rec, f, fault, picks.map_view()),
{
    match f.access {
        Access::Whole => Record {
            lent: without_exec(rec.lent, f.element),
            content: Element::Excl(
                if fault {
                    Content::Undefined
                } else {
                    Content::Written
                },
            ),
            ..rec
        },
        Access::Share => Record { lent: without_exec(rec.lent, f.element), ..rec },
        Access::Rearrange => {
            let assignment = match picks.get(&f.resource) {
                Some(t) => Some(*t),
                None => rec.assignment,
            };
            Record { deciding: None, assignment, ..rec }
        },
    }
}

// ---------------------------------------------------------------------------
// The machine
// ---------------------------------------------------------------------------

impl Ledger {
    /// A ledger with the given quotas (a later entry for a quota replaces an earlier one), from
    /// which nothing is drawn.
    pub fn new(quotas: Vec<(QuotaId, u64)>) -> (res: Self)
        ensures
            res.wf(),
            inv(res.model()),
            res.spec_outputs() == Seq::<Output>::empty(),
    {
        let mut table: DenseMap<QuotaId, Quota> = DenseMap::new();
        let mut i: usize = 0;
        while i < quotas.len()
            invariant
                table.wf(),
                0 <= i <= quotas.len(),
                forall|q: QuotaId| #[trigger]
                    table.map_view().contains_key(q) ==> table.map_view()[q].drawn == 0,
            decreases quotas.len() - i,
        {
            let (q, limit) = quotas[i];
            table.insert(q, Quota { limit, drawn: 0 });
            i = i + 1;
        }
        let res = Ledger {
            resources: DenseMap::new(),
            fragments: DenseMap::new(),
            loans: DenseMap::new(),
            quotas: table,
            covered: DenseMap::new(),
            next: 0,
            outputs: FifoQueue::new(),
            refusals: 0,
        };
        proof {
            let m = res.model();
            assert(m.loans =~= Map::empty());
            assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies quota_valid(
                m,
                q,
            ) by {
                assert(draws(m.resources, q) =~= Map::empty());
                lemma_combine_empty::<ResourceId, Element<()>>();
            }
        }
        res
    }

    /// Refuses the input being taken: one refusal output, nothing else changes.
    fn refuse(&mut self, why: Refusal)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            refused(*old(self), *final(self)),
    {
        self.outputs.push_back(Output::Refused(why));
        if self.refusals < u64::MAX {
            self.refusals = self.refusals + 1;
        }
        proof {
            assert(self.spec_outputs().drop_last() =~= old(self).spec_outputs());
        }
    }

    fn record_of(&self, r: ResourceId) -> (res: Option<Record>)
        requires
            self.wf(),
        ensures
            res == self.model().resources.get(r),
    {
        match self.resources.get(&r) {
            Some(rec) => Some(*rec),
            None => None,
        }
    }

    fn loan_len(&self, g: Generation) -> (res: usize)
        requires
            self.wf(),
            self.model().loans.contains_key(g),
        ensures
            res == self.model().loans[g].resources.len(),
    {
        match self.loans.get(&g) {
            Some(l) => l.resources.len(),
            None => 0,
        }
    }

    fn take_draw(&mut self, quota: QuotaId, resource: ResourceId, kind: Kind, amount: u64)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Draw { quota, resource, kind, amount }),
    {
        let q = match self.quotas.get(&quota) {
            Some(q) => *q,
            None => {
                self.refuse(Refusal::UnknownQuota(quota));
                return ;
            },
        };
        if self.resources.contains_key(&resource) {
            self.refuse(Refusal::ResourceExists(resource));
            return ;
        }
        proof {
            assert(quota_valid(self.model(), quota));
        }
        if amount == 0 || amount > q.limit - q.drawn {
            self.refuse(Refusal::QuotaExceeded(quota));
            return ;
        }
        let ghost pre = self.model();
        self.resources.insert(
            resource,
            Record {
                kind,
                quota,
                amount,
                content: Element::Excl(Content::Undefined),
                lent: Element::Unit,
                assignment: None,
                deciding: None,
                depth: 0,
                faulty: false,
            },
        );
        self.quotas.insert(quota, Quota { limit: q.limit, drawn: q.drawn + amount });
        proof {
            lemma_draw(pre, quota, resource, kind, amount);
            assert(self.model() =~= draw(pre, quota, resource, kind, amount));
        }
    }

    fn take_free(&mut self, resource: ResourceId)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Free { resource }),
    {
        let rec = match self.record_of(resource) {
            Some(rec) => rec,
            None => {
                self.refuse(Refusal::UnknownResource(resource));
                return ;
            },
        };
        let excl = match rec.content {
            Element::Excl(_) => true,
            _ => false,
        };
        if !is_unit(rec.lent) || rec.deciding.is_some() || !excl || rec.depth != 0 {
            self.refuse(Refusal::NotWhole(resource));
            return ;
        }
        let ghost pre = self.model();
        proof {
            lemma_free(pre, resource);
            assert(record_valid(pre, resource));
        }
        let q = match self.quotas.get(&rec.quota) {
            Some(q) => *q,
            None => {
                return ;
            },
        };
        self.resources.remove(&resource);
        self.quotas.insert(rec.quota, Quota { limit: q.limit, drawn: q.drawn - rec.amount });
        proof {
            assert(self.model() =~= free(pre, resource));
        }
    }

    /// Checks a loan's items before anything changes: `None` exactly when the ledger accepts them.
    fn check_lend(&self, share: u64, items: &Vec<(ResourceId, Access)>) -> (res: Option<Refusal>)
        requires
            self.wf(),
            inv(self.model()),
        ensures
            res is None <==> can_lend(self.model(), share, items@),
    {
        let ghost m = self.model();
        if self.next == u64::MAX {
            return Some(Refusal::Exhausted);
        }
        if items.len() == 0 {
            return Some(Refusal::EmptyLoan);
        }
        let mut seen: DenseMap<ResourceId, ()> = DenseMap::new();
        let mut mounts: u64 = 0;
        let mut i: usize = 0;
        while i < items.len()
            invariant
                self.wf(),
                inv(m),
                m == self.model(),
                m.next < u64::MAX,
                items@.len() > 0,
                0 <= i <= items.len(),
                seen.wf(),
                forall|x: ResourceId| #[trigger]
                    seen.map_view().contains_key(x) <==> item_resources(
                        items@.take(i as int),
                    ).contains(x),
                item_resources(items@.take(i as int)).no_duplicates(),
                mounts as nat == mount_items(m, items@.take(i as int)),
                mounts <= 1,
                forall|j: int|
                    0 <= j < i ==> lendable(m, (#[trigger] items@[j]).0, items@[j].1, share),
            decreases items.len() - i,
        {
            let item = items[i];
            let r = item.0;
            let ghost before = item_resources(items@.take(i as int));
            proof {
                assert(items@.take(i + 1).drop_last() =~= items@.take(i as int));
                assert(item_resources(items@.take(i + 1)) =~= before.push(r));
                assert(item_resources(items@)[i as int] == r);
                assert(seen.map_view().dom() == seen.dom_spec());
            }
            if seen.contains_key(&r) {
                proof {
                    assert(seen.map_view().contains_key(r));
                    let k = choose|k: int| 0 <= k < before.len() && before[k] == r;
                    assert(item_resources(items@)[k] == r);
                }
                return Some(Refusal::Duplicate(r));
            }
            let rec = match self.record_of(r) {
                Some(rec) => rec,
                None => {
                    return Some(Refusal::UnknownResource(r));
                },
            };
            if !record_lendable_exec(&rec, item.1, share) {
                return Some(Refusal::NotLendable(r));
            }
            if is_mount_point(rec.kind) {
                if mounts == 1 {
                    proof {
                        lemma_mount_items_prefix(m, items@, i + 1);
                    }
                    return Some(Refusal::TwoMountPoints);
                }
                mounts = 1;
            }
            proof {
                assert(!before.contains(r));
                lemma_push_no_duplicates(before, r);
            }
            seen.insert(r, ());
            i = i + 1;
            proof {
                assert forall|x: ResourceId| #[trigger]
                    seen.map_view().contains_key(x) <==> item_resources(
                        items@.take(i as int),
                    ).contains(x) by {
                    lemma_push_contains(before, r, x);
                }
            }
        }
        proof {
            assert(items@.take(items@.len() as int) =~= items@);
        }
        None
    }

    /// Lends every item of an accepted loan as loan `next`, one at a time.
    // Verified in a solver of its own: in the solver the module's other functions share, the
    // loop's proof exceeds the resource limit.
    #[verifier::spinoff_prover]
    fn lend_checked(
        &mut self,
        holder: Holder,
        term: Term,
        share: u64,
        items: &Vec<(ResourceId, Access)>,
    )
        requires
            old(self).wf(),
            inv(old(self).model()),
            can_lend(old(self).model(), share, items@),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            final(self).model() == lend(old(self).model(), holder, term, share, items@),
            final(self).spec_outputs() == old(self).spec_outputs(),
    {
        let ghost pre = self.model();
        let g = self.next;
        self.loans.insert(g, Lending { holder, term, resources: Vec::new(), mount: None });
        self.next = g + 1;
        let ghost m1 = open(pre, holder, term);
        proof {
            lemma_open(pre, holder, term);
            assert(self.model().loans =~= m1.loans);
            assert(self.model() =~= m1);
            assert(items@.take(0) =~= Seq::<(ResourceId, Access)>::empty());
            assert(item_resources(items@.take(0)) =~= Seq::<ResourceId>::empty());
        }
        let mut i: usize = 0;
        while i < items.len()
            invariant
                self.wf(),
                inv(self.model()),
                self.spec_outputs() == old(self).spec_outputs(),
                g == pre.next,
                pre == old(self).model(),
                m1 == open(pre, holder, term),
                0 <= i <= items.len(),
                can_lend(pre, share, items@),
                self.model() == lend_items(m1, g, share, items@.take(i as int)),
                self.model().resources.dom() == pre.resources.dom(),
                self.model().loans.contains_key(g),
                self.model().loans[g].holder == holder,
                self.model().loans[g].term == term,
                self.model().loans[g].resources == item_resources(items@.take(i as int)),
                self.model().loans[g].mount is None <==> mount_items(pre, items@.take(i as int))
                    == 0,
                forall|j: int|
                    i <= j < items.len() ==> self.model().resources[(#[trigger] items@[j]).0]
                        == pre.resources[items@[j].0],
            decreases items.len() - i,
        {
            let item = items[i];
            let r = item.0;
            let a = item.1;
            let ghost prev = self.model();
            let ghost before = item_resources(items@.take(i as int));
            proof {
                assert(items@.take(i + 1).drop_last() =~= items@.take(i as int));
                assert(item_resources(items@.take(i + 1)) =~= before.push(r));
                assert(lendable(pre, r, a, share));
                assert(lendable(prev, r, a, share));
                assert(item_resources(items@)[i as int] == r);
                if prev.loans[g].resources.contains(r) {
                    let k = choose|k: int| 0 <= k < before.len() && before[k] == r;
                    assert(item_resources(items@)[k] == r);
                }
                if prev.resources[r].kind == Kind::MountPoint {
                    lemma_mount_items_prefix(pre, items@, i + 1);
                }
                assert(record_valid(prev, r));
                lemma_lend_one(prev, g, share, r, a);
            }
            let rec = match self.record_of(r) {
                Some(rec) => rec,
                None => {
                    return ;
                },
            };
            let element = lent_element_exec(rec.content, a, share);
            self.resources.insert(r, lend_record_exec(rec, a, share, g));
            self.fragments.insert(
                (g, r),
                Fragment { resource: r, access: a, element, term, holder, generation: g },
            );
            let mut lending = match self.loans.remove(&g) {
                Some(l) => l,
                None => {
                    return ;
                },
            };
            lending.resources.push(r);
            if is_mount_point(rec.kind) {
                lending.mount = Some(r);
            }
            self.loans.insert(g, lending);
            i = i + 1;
            proof {
                assert(self.model().resources.dom() =~= pre.resources.dom());
                assert(self.model().loans =~= lend_one(prev, g, share, r, a).loans);
                assert(self.model() =~= lend_one(prev, g, share, r, a));
                assert forall|j: int| i <= j < items.len() implies self.model().resources[(
                #[trigger] items@[j]).0] == pre.resources[items@[j].0] by {
                    assert(item_resources(items@)[j] == items@[j].0);
                    assert(item_resources(items@)[i - 1] == r);
                }
            }
        }
        proof {
            assert(items@.take(items@.len() as int) =~= items@);
        }
    }

    fn take_lend(
        &mut self,
        holder: Holder,
        term: Term,
        share: u64,
        items: Vec<(ResourceId, Access)>,
    )
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Lend { holder, term, share, items }),
    {
        // Every item is checked before anything changes, so a refusal leaves the ledger as it
        // was; then the loan is opened and its items lent one at a time.
        match self.check_lend(share, &items) {
            Some(why) => {
                self.refuse(why);
            },
            None => {
                let g = self.next;
                self.lend_checked(holder, term, share, &items);
                self.outputs.push_back(Output::Lent(Loan { generation: g, holder, term, items }));
                let mounted = match term {
                    Term::Mount => true,
                    _ => false,
                };
                if !mounted {
                    self.outputs.push_back(Output::Watch(Watch { generation: g, term }));
                }
            },
        }
    }

    /// Replaces the content of a resource the core holds whole.
    fn set_content_exec(&mut self, r: ResourceId, rec: Record, content: Element<Content>)
        requires
            old(self).wf(),
            inv(old(self).model()),
            old(self).model().resources.get(r) == Some(rec),
            rec.lent == Element::<Content>::Unit,
            authoritative(content),
            content is Frac ==> value_of(content) is Named,
        ensures
            final(self).wf(),
            inv(final(self).model()),
            final(self).model() == set_content(old(self).model(), r, content),
            final(self).spec_outputs() == old(self).spec_outputs(),
    {
        let ghost pre = self.model();
        self.resources.insert(
            r,
            Record {
                kind: rec.kind,
                quota: rec.quota,
                amount: rec.amount,
                content,
                lent: rec.lent,
                assignment: rec.assignment,
                deciding: rec.deciding,
                depth: rec.depth,
                faulty: rec.faulty,
            },
        );
        proof {
            lemma_set_content(pre, r, content);
            assert(self.model() =~= set_content(pre, r, content));
        }
    }

    fn take_commit(&mut self, resource: ResourceId, name: u64)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Commit { resource, name }),
    {
        let rec = match self.record_of(resource) {
            Some(rec) => rec,
            None => {
                self.refuse(Refusal::UnknownResource(resource));
                return ;
            },
        };
        if is_mount_point(rec.kind) {
            self.refuse(Refusal::WrongKind(resource));
            return ;
        }
        if !is_unit(rec.lent) {
            self.refuse(Refusal::NotWhole(resource));
            return ;
        }
        match rec.content {
            Element::Excl(Content::Written) => {},
            _ => {
                self.refuse(Refusal::WrongContent(resource));
                return ;
            },
        }
        self.set_content_exec(resource, rec, Element::Excl(Content::Named(name)));
    }

    fn take_publish(&mut self, resource: ResourceId)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Publish { resource }),
    {
        let rec = match self.record_of(resource) {
            Some(rec) => rec,
            None => {
                self.refuse(Refusal::UnknownResource(resource));
                return ;
            },
        };
        if is_mount_point(rec.kind) {
            self.refuse(Refusal::WrongKind(resource));
            return ;
        }
        if !is_unit(rec.lent) {
            self.refuse(Refusal::NotWhole(resource));
            return ;
        }
        match rec.content {
            Element::Excl(Content::Named(n)) => {
                self.set_content_exec(resource, rec, Element::Frac(WHOLE, Content::Named(n)));
            },
            _ => {
                self.refuse(Refusal::WrongContent(resource));
            },
        }
    }

    fn take_reclaim(&mut self, resource: ResourceId)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Reclaim { resource }),
    {
        let rec = match self.record_of(resource) {
            Some(rec) => rec,
            None => {
                self.refuse(Refusal::UnknownResource(resource));
                return ;
            },
        };
        if is_mount_point(rec.kind) {
            self.refuse(Refusal::WrongKind(resource));
            return ;
        }
        let v = match rec.content {
            Element::Frac(_, v) => v,
            _ => {
                self.refuse(Refusal::WrongContent(resource));
                return ;
            },
        };
        if !is_unit(rec.lent) {
            self.refuse(Refusal::NotWhole(resource));
            return ;
        }
        self.set_content_exec(resource, rec, Element::Excl(v));
    }

    /// Unmounts the implementation at mount point `p`, revealing the one it covered.
    fn fall_back(&mut self, p: ResourceId) -> (implementation: Option<u64>)
        requires
            old(self).wf(),
            inv(old(self).model()),
            old(self).model().resources.contains_key(p),
            old(self).model().resources[p].kind == Kind::MountPoint,
            old(self).model().resources[p].lent == Element::<Content>::Unit,
        ensures
            final(self).wf(),
            inv(final(self).model()),
            final(self).model() == unmount(old(self).model(), p),
            implementation == implementation_of(final(self).model().resources[p]),
            final(self).spec_outputs() == old(self).spec_outputs(),
    {
        let ghost pre = self.model();
        proof {
            lemma_unmount(pre, p);
            assert(record_valid(pre, p));
        }
        let rec = match self.record_of(p) {
            Some(rec) => rec,
            None => {
                return None;
            },
        };
        if rec.depth > 0 {
            let below = rec.depth - 1;
            proof {
                assert(pre.covered.contains_key((p, below)));
            }
            let revealed = match self.covered.remove(&(p, below)) {
                Some(i) => i,
                None => {
                    return None;
                },
            };
            self.resources.insert(
                p,
                Record {
                    kind: rec.kind,
                    quota: rec.quota,
                    amount: rec.amount,
                    content: Element::Frac(WHOLE, Content::Named(revealed)),
                    lent: rec.lent,
                    assignment: rec.assignment,
                    deciding: rec.deciding,
                    depth: below,
                    faulty: false,
                },
            );
            proof {
                assert(self.model() =~= unmount(pre, p));
            }
            Some(revealed)
        } else {
            self.resources.insert(
                p,
                Record {
                    kind: rec.kind,
                    quota: rec.quota,
                    amount: rec.amount,
                    content: Element::Excl(Content::Undefined),
                    lent: rec.lent,
                    assignment: rec.assignment,
                    deciding: rec.deciding,
                    depth: rec.depth,
                    faulty: false,
                },
            );
            proof {
                assert(self.model() =~= unmount(pre, p));
            }
            None
        }
    }

    fn take_mount(&mut self, point: ResourceId, implementation: u64)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Mount { point, implementation }),
    {
        let rec = match self.record_of(point) {
            Some(rec) => rec,
            None => {
                self.refuse(Refusal::UnknownResource(point));
                return ;
            },
        };
        if !is_mount_point(rec.kind) {
            self.refuse(Refusal::WrongKind(point));
            return ;
        }
        if !is_unit(rec.lent) {
            self.refuse(Refusal::NotWhole(point));
            return ;
        }
        if rec.depth == u64::MAX {
            self.refuse(Refusal::Exhausted);
            return ;
        }
        let ghost pre = self.model();
        proof {
            lemma_mount(pre, point, implementation);
            assert(record_valid(pre, point));
        }
        let depth = match rec.content {
            Element::Frac(_, Content::Named(current)) => {
                self.covered.insert((point, rec.depth), current);
                rec.depth + 1
            },
            _ => rec.depth,
        };
        self.resources.insert(
            point,
            Record {
                kind: rec.kind,
                quota: rec.quota,
                amount: rec.amount,
                content: Element::Frac(WHOLE, Content::Named(implementation)),
                lent: rec.lent,
                assignment: rec.assignment,
                deciding: rec.deciding,
                depth,
                faulty: false,
            },
        );
        self.outputs.push_back(Output::Mounted { point, implementation: Some(implementation) });
        proof {
            assert(self.model() =~= mount(pre, point, implementation));
        }
    }

    fn take_unmount(&mut self, point: ResourceId)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Unmount { point }),
    {
        let rec = match self.record_of(point) {
            Some(rec) => rec,
            None => {
                self.refuse(Refusal::UnknownResource(point));
                return ;
            },
        };
        if !is_mount_point(rec.kind) {
            self.refuse(Refusal::WrongKind(point));
            return ;
        }
        if !is_unit(rec.lent) {
            self.refuse(Refusal::NotWhole(point));
            return ;
        }
        match rec.content {
            Element::Frac(_, _) => {},
            _ => {
                self.refuse(Refusal::WrongContent(point));
                return ;
            },
        }
        let implementation = self.fall_back(point);
        self.outputs.push_back(Output::Mounted { point, implementation });
    }

    fn take_act(&mut self, action: Action)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Act(action)),
    {
        let g = action.generation;
        let r = action.resource;
        let f = match self.fragments.get(&(g, r)) {
            Some(f) => *f,
            None => {
                self.refuse(Refusal::NotHeld(g, r));
                return ;
            },
        };
        if !same_holder(f.holder, action.holder) || !permitted(f.access, action.access) {
            self.refuse(Refusal::NotPermitted(g, r));
            return ;
        }
        self.outputs.push_back(Output::Allowed(action));
    }

    /// Ends loan `g`: returns every fragment ([`end_all`]), forgets the loan, and settles the
    /// mount point it held a share of ([`ended`]).
    fn end_loan(
        &mut self,
        g: Generation,
        fault: bool,
        picks: &DenseMap<ResourceId, ResourceId>,
        expire: bool,
    )
        requires
            old(self).wf(),
            inv(old(self).model()),
            old(self).model().loans.contains_key(g),
            picks.wf(),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            final(self).model() == ended(old(self).model(), g, fault, picks.map_view(), expire),
            final(self).spec_outputs() == ended_outputs(
                old(self).model(),
                old(self).spec_outputs(),
                g,
                fault,
                picks.map_view(),
                expire,
            ),
    {
        let ghost m0 = self.model();
        let ghost pm = picks.map_view();
        proof {
            lemma_ended(m0, g, fault, pm, expire);
            lemma_end_all(m0, g, fault, pm);
            assert(loan_valid(m0, g));
        }
        let mount = match self.loans.get(&g) {
            Some(l) => l.mount,
            None => {
                return ;
            },
        };
        while self.loan_len(g) > 0
            invariant
                self.wf(),
                inv(self.model()),
                self.model().loans.contains_key(g),
                end_all(self.model(), g, fault, pm) == end_all(m0, g, fault, pm),
                self.spec_outputs() == old(self).spec_outputs(),
                picks.wf(),
                pm == picks.map_view(),
            decreases self.model().loans[g].resources.len(),
        {
            let ghost prev = self.model();
            proof {
                lemma_end_one(prev, g, fault, pm);
                assert(loan_valid(prev, g));
                assert(prev.fragments.contains_key((g, prev.loans[g].resources.last())));
            }
            let mut lending = match self.loans.remove(&g) {
                Some(l) => l,
                None => {
                    return ;
                },
            };
            let r = match lending.resources.pop() {
                Some(r) => r,
                None => {
                    return ;
                },
            };
            let mount_returns = match lending.mount {
                Some(p) => p == r,
                None => false,
            };
            if mount_returns {
                lending.mount = None;
            }
            self.loans.insert(g, lending);
            let f = match self.fragments.remove(&(g, r)) {
                Some(f) => f,
                None => {
                    return ;
                },
            };
            let rec = match self.record_of(r) {
                Some(rec) => rec,
                None => {
                    return ;
                },
            };
            self.resources.insert(r, end_record_exec(rec, f, fault, picks));
            proof {
                assert(self.model().loans =~= end_one(prev, g, fault, pm).loans);
                assert(self.model() =~= end_one(prev, g, fault, pm));
            }
        }
        let ghost done = self.model();
        self.loans.remove(&g);
        proof {
            assert(done == end_all(m0, g, fault, pm));
            assert(self.model().loans =~= close(done, g).loans);
            assert(self.model() =~= close(done, g));
        }
        match mount {
            None => {},
            Some(p) => {
                let ghost mid = self.model();
                proof {
                    assert(mid.resources.contains_key(p));
                }
                let rec = match self.record_of(p) {
                    Some(rec) => rec,
                    None => {
                        return ;
                    },
                };
                let faulty = rec.faulty || expire;
                if faulty && is_unit(rec.lent) {
                    proof {
                        lemma_close(done, g);
                    }
                    let implementation = self.fall_back(p);
                    self.outputs.push_back(Output::Mounted { point: p, implementation });
                } else {
                    self.resources.insert(
                        p,
                        Record {
                            kind: rec.kind,
                            quota: rec.quota,
                            amount: rec.amount,
                            content: rec.content,
                            lent: rec.lent,
                            assignment: rec.assignment,
                            deciding: rec.deciding,
                            depth: rec.depth,
                            faulty,
                        },
                    );
                    proof {
                        assert(self.model() =~= settle(mid, mount, expire));
                    }
                }
            },
        }
    }

    fn take_return(&mut self, x: Return)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Return(x)),
    {
        let g = x.generation;
        if !self.loans.contains_key(&g) {
            self.refuse(Refusal::UnknownLoan(g));
            return ;
        }
        let picks: DenseMap<ResourceId, ResourceId> = DenseMap::new();
        self.end_loan(g, false, &picks, false);
    }

    fn take_rearrange(&mut self, x: Rearrangement)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Rearrange(x)),
    {
        let ghost pre = self.model();
        let g = x.generation;
        let term = match self.loans.get(&g) {
            Some(l) => l.term,
            None => {
                self.refuse(Refusal::UnknownLoan(g));
                return ;
            },
        };
        if !is_call(term) {
            self.refuse(Refusal::WrongTerm(g));
            return ;
        }
        // Check every pick before anything changes: a candidate the decision may rearrange,
        // assigned once, to a resource the decision was lent.
        let mut picks: DenseMap<ResourceId, ResourceId> = DenseMap::new();
        let mut i: usize = 0;
        while i < x.picks.len()
            invariant
                self.wf(),
                inv(pre),
                self.model() == pre,
                pre == old(self).model(),
                self.spec_outputs() == old(self).spec_outputs(),
                g == x.spec_generation(),
                pre.loans.contains_key(g),
                pre.loans[g].term == Term::Call,
                0 <= i <= x.picks.len(),
                picks.wf(),
                picks.map_view() == pick_map(x.picks@.take(i as int)),
                x.picks@.take(i as int).map_values(|p: (ResourceId, ResourceId)| p.0).no_duplicates(),
                forall|j: int|
                    0 <= j < i ==> {
                        &&& pre.fragments.contains_key((g, (#[trigger] x.picks@[j]).0))
                        &&& pre.fragments[(g, x.picks@[j].0)].access == Access::Rearrange
                        &&& pre.fragments.contains_key((g, x.picks@[j].1))
                    },
            decreases x.picks.len() - i,
        {
            let pick = x.picks[i];
            let ghost firsts = x.picks@.take(i as int).map_values(
                |p: (ResourceId, ResourceId)| p.0,
            );
            proof {
                assert(x.picks@.take(i + 1).drop_last() =~= x.picks@.take(i as int));
                assert(x.picks@.take(i + 1).map_values(|p: (ResourceId, ResourceId)| p.0)
                    =~= firsts.push(pick.0));
                lemma_pick_map_dom(x.picks@.take(i as int));
            }
            if picks.contains_key(&pick.0) {
                proof {
                    let k = choose|k: int| 0 <= k < i && firsts[k] == pick.0;
                    let all = x.picks@.map_values(|p: (ResourceId, ResourceId)| p.0);
                    assert(all[k] == pick.0);
                    assert(all[i as int] == pick.0);
                }
                self.refuse(Refusal::Duplicate(pick.0));
                return ;
            }
            proof {
                assert(self.fragments.map_view().dom() == self.fragments.dom_spec());
                assert(x.picks@[i as int] == pick);
                assert(x.spec_picks() == x.picks@);
            }
            let candidate = match self.fragments.get(&(g, pick.0)) {
                Some(f) => *f,
                None => {
                    proof {
                        assert(!pre.fragments.contains_key((g, x.spec_picks()[i as int].0)));
                        assert(!valid_picks(pre, g, x.spec_picks()));
                    }
                    self.refuse(Refusal::NotHeld(g, pick.0));
                    return ;
                },
            };
            let rearranges = match candidate.access {
                Access::Rearrange => true,
                _ => false,
            };
            if !rearranges {
                proof {
                    assert(pre.fragments[(g, x.spec_picks()[i as int].0)].access
                        != Access::Rearrange);
                }
                self.refuse(Refusal::NotHeld(g, pick.0));
                return ;
            }
            if !self.fragments.contains_key(&(g, pick.1)) {
                proof {
                    assert(!pre.fragments.contains_key((g, x.spec_picks()[i as int].1)));
                }
                self.refuse(Refusal::NotHeld(g, pick.1));
                return ;
            }
            picks.insert(pick.0, pick.1);
            i = i + 1;
        }
        proof {
            assert(x.picks@.take(x.picks@.len() as int) =~= x.picks@);
        }
        self.end_loan(g, false, &picks, false);
    }

    /// Ends a loan on evidence of its borrower's end: shares and rights return as they were, and
    /// every whole returns with its content undefined, since the borrower may have stopped in the
    /// middle of a write.
    fn take_end(&mut self, e: Evidence)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::End(e)),
    {
        let g = e.generation;
        let term = match self.loans.get(&g) {
            Some(l) => l.term,
            None => {
                self.refuse(Refusal::UnknownLoan(g));
                return ;
            },
        };
        let fits = match (e.status, term) {
            (Some(_), Term::Completion) => true,
            (None, Term::Completion) => true,
            (None, Term::CrossHost) => true,
            _ => false,
        };
        if !fits {
            self.refuse(Refusal::WrongTerm(g));
            return ;
        }
        let picks: DenseMap<ResourceId, ResourceId> = DenseMap::new();
        self.end_loan(g, true, &picks, false);
    }

    /// Ends a plugin call that gave no answer: as on evidence, and a decision's mount point falls
    /// back to the implementation it covered once no decision holds a share of it.
    fn take_expire(&mut self, x: Expiry)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::Expire(x)),
    {
        let g = x.generation;
        let term = match self.loans.get(&g) {
            Some(l) => l.term,
            None => {
                self.refuse(Refusal::UnknownLoan(g));
                return ;
            },
        };
        if !is_call(term) {
            self.refuse(Refusal::WrongTerm(g));
            return ;
        }
        let picks: DenseMap<ResourceId, ResourceId> = DenseMap::new();
        self.end_loan(g, true, &picks, true);
    }

    /// A timeout is a report, never the end of a loan: the ledger asks for the borrower to be
    /// fenced and keeps every fragment lent until evidence of its end arrives.
    fn take_timed_out(&mut self, t: Timeout)
        requires
            old(self).wf(),
            inv(old(self).model()),
        ensures
            final(self).wf(),
            inv(final(self).model()),
            step(*old(self), *final(self), Input::TimedOut(t)),
    {
        let g = t.generation;
        let term = match self.loans.get(&g) {
            Some(l) => l.term,
            None => {
                self.refuse(Refusal::UnknownLoan(g));
                return ;
            },
        };
        let fenced = match term {
            Term::Completion => true,
            Term::CrossHost => true,
            _ => false,
        };
        if !fenced {
            self.refuse(Refusal::WrongTerm(g));
            return ;
        }
        self.outputs.push_back(Output::Fence(Fence { generation: g }));
    }
}

proof fn lemma_push_contains<A>(s: Seq<A>, a: A, x: A)
    ensures
        s.push(a).contains(x) <==> (s.contains(x) || x == a),
{
    if s.push(a).contains(x) {
        let k = choose|k: int| 0 <= k < s.push(a).len() && s.push(a)[k] == x;
        if k < s.len() {
            assert(s[k] == x);
        }
    }
    if s.contains(x) {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
        assert(s.push(a)[k] == x);
    }
    if x == a {
        assert(s.push(a)[s.len() as int] == x);
    }
}

proof fn lemma_push_no_duplicates<A>(s: Seq<A>, a: A)
    requires
        s.no_duplicates(),
        !s.contains(a),
    ensures
        s.push(a).no_duplicates(),
{
    assert forall|i: int, j: int| 0 <= i < j < s.push(a).len() implies s.push(a)[i] != s.push(
        a,
    )[j] by {
        if j == s.len() {
            assert(s[i] == s.push(a)[i]);
        }
    }
}

/// The domain of a pick map is the candidates picked.
pub proof fn lemma_pick_map_dom(picks: Seq<(ResourceId, ResourceId)>)
    ensures
        forall|r: ResourceId|
            #[trigger] pick_map(picks).contains_key(r) <==> picks.map_values(
                |p: (ResourceId, ResourceId)| p.0,
            ).contains(r),
    decreases picks.len(),
{
    if picks.len() > 0 {
        let prefix_picks = picks.drop_last();
        lemma_pick_map_dom(prefix_picks);
        let firsts = picks.map_values(|p: (ResourceId, ResourceId)| p.0);
        let prefix = prefix_picks.map_values(|p: (ResourceId, ResourceId)| p.0);
        let last = picks.last().0;
        assert(firsts =~= prefix.push(last));
        assert forall|r: ResourceId|
            #[trigger] pick_map(picks).contains_key(r) <==> firsts.contains(r) by {
            assert(pick_map(picks) == pick_map(prefix_picks).insert(last, picks.last().1));
            assert(pick_map(prefix_picks).contains_key(r) <==> prefix.contains(r));
            if firsts.contains(r) {
                let k = choose|k: int| 0 <= k < firsts.len() && firsts[k] == r;
                if k < prefix.len() {
                    assert(prefix[k] == r);
                } else {
                    assert(r == last);
                }
            }
            if prefix.contains(r) {
                let k = choose|k: int| 0 <= k < prefix.len() && prefix[k] == r;
                assert(firsts[k] == r);
            }
            if r == last {
                assert(firsts[prefix.len() as int] == r);
            }
        }
    } else {
        assert(pick_map(picks) =~= Map::empty());
    }
}

impl Machine for Ledger {
    type Input = Input;

    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf() && super::model::inv(self.model())
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        step(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            Input::Draw { quota, resource, kind, amount } => self.take_draw(
                quota,
                resource,
                kind,
                amount,
            ),
            Input::Free { resource } => self.take_free(resource),
            Input::Lend { holder, term, share, items } => self.take_lend(holder, term, share, items),
            Input::Commit { resource, name } => self.take_commit(resource, name),
            Input::Publish { resource } => self.take_publish(resource),
            Input::Reclaim { resource } => self.take_reclaim(resource),
            Input::Mount { point, implementation } => self.take_mount(point, implementation),
            Input::Unmount { point } => self.take_unmount(point),
            Input::Act(action) => self.take_act(action),
            Input::Return(x) => self.take_return(x),
            Input::Rearrange(x) => self.take_rearrange(x),
            Input::End(e) => self.take_end(e),
            Input::Expire(x) => self.take_expire(x),
            Input::TimedOut(t) => self.take_timed_out(t),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

// ---------------------------------------------------------------------------
// Reading the ledger, and answering a loan
// ---------------------------------------------------------------------------

impl Ledger {
    /// The authoritative record of `resource`, if it exists.
    pub fn record(&self, resource: ResourceId) -> Option<Record> {
        self.resources.get(&resource).copied()
    }

    /// The fragment of `resource` lent to loan `generation`, if it is live.
    pub fn fragment(&self, generation: Generation, resource: ResourceId) -> Option<Fragment> {
        self.fragments.get(&(generation, resource)).copied()
    }

    /// The quota `quota`, if it exists.
    pub fn quota(&self, quota: QuotaId) -> Option<Quota> {
        self.quotas.get(&quota).copied()
    }

    /// Whether loan `generation` is live: lent and not yet ended.
    pub fn is_live(&self, generation: Generation) -> bool {
        self.loans.contains_key(&generation)
    }

    /// The implementations covered at mount point `point`, the deepest first.
    pub fn covered(&self, point: ResourceId) -> Vec<u64> {
        let depth = self.record(point).map_or(0, |rec| rec.depth);
        (0..depth)
            .filter_map(|i| self.covered.get(&(point, i)).copied())
            .collect()
    }

    /// Every resource with its record.
    pub fn resources(&self) -> impl Iterator<Item = (ResourceId, Record)> + '_ {
        self.resources.iter().map(|(r, rec)| (*r, *rec))
    }

    /// Every live fragment.
    pub fn fragments(&self) -> impl Iterator<Item = Fragment> + '_ {
        self.fragments.iter().map(|(_, f)| *f)
    }

    /// Every quota.
    pub fn quotas(&self) -> impl Iterator<Item = (QuotaId, Quota)> + '_ {
        self.quotas.iter().map(|(q, quota)| (*q, *quota))
    }

    /// The live loans' generations with their holder, term and resources.
    pub fn loans(&self) -> impl Iterator<Item = (Generation, Holder, Term, &[ResourceId])> + '_ {
        self.loans
            .iter()
            .map(|(g, l)| (*g, l.holder, l.term, l.resources.as_slice()))
    }

    /// How many inputs the ledger refused.
    pub fn refusals(&self) -> u64 {
        self.refusals
    }
}

impl Loan {
    /// The loan's generation: its name on the ledger, never given to another loan.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    pub fn holder(&self) -> Holder {
        self.holder
    }

    pub fn term(&self) -> Term {
        self.term
    }

    /// The resources lent, each with the access lent.
    pub fn items(&self) -> &[(ResourceId, Access)] {
        &self.items
    }

    // NAME-PENDING: act
    /// Asks to act on `resource` with `access` through this loan: the ledger allows it only if
    /// the loan holds a fragment of `resource` that permits `access`.
    pub fn act(&self, resource: ResourceId, access: Access) -> Input {
        Input::Act(Action {
            holder: self.holder,
            generation: self.generation,
            resource,
            access,
        })
    }

    /// The borrower returns every fragment: a call returned, a completion was reported, an
    /// implementation was unmounted.
    pub fn returned(self) -> Input {
        Input::Return(Return {
            generation: self.generation,
        })
    }

    /// A decision's answer as numbers (for an answer that crossed a module boundary as indices
    /// and was converted back): each pick `(candidate, target)` assigns a candidate whose
    /// assignment this loan may rearrange to a resource this loan was lent. The ledger accepts it
    /// only if it is built from this loan's candidates.
    pub fn rearranged(self, picks: Vec<(ResourceId, ResourceId)>) -> Input {
        Input::Rearrange(Rearrangement {
            generation: self.generation,
            picks,
        })
    }

    /// Lends this decision loan's resources to `choose` as the [`Candidates`] of one decision,
    /// and gives back its answer as the decision's rearrangement: each target with the candidates
    /// assigned to it.
    ///
    /// `choose` is generic over the decision's brand, so every pick it returns is one of this
    /// loan's candidates and names it once ([`crate::decision`]): its answer is built from the
    /// lent candidates by construction, which is what Theorem 1 requires of a plugin. The ledger
    /// still checks that each assigned candidate is one whose assignment the loan may rearrange.
    pub fn rearrange<F>(self, choose: F) -> Input
    where
        F: for<'s> FnOnce(
            Candidates<'s, (ResourceId, Access)>,
        ) -> Vec<(
            Pick<'s, (ResourceId, Access)>,
            Vec<Pick<'s, (ResourceId, Access)>>,
        )>,
    {
        let views = self.items.clone();
        let picks = Brand::new(|brand| {
            let answer = choose(brand.lend(views.clone()));
            let mut picks = Vec::new();
            for (target, assigned) in answer {
                let target = views[brand.index(target)].0;
                for candidate in assigned {
                    picks.push((views[brand.index(candidate)].0, target));
                }
            }
            picks
        });
        self.rearranged(picks)
    }
}

impl Watch {
    /// The generation of the loan watched.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    pub fn term(&self) -> Term {
        self.term
    }

    // NAME-PENDING: exited
    /// The local process that held the loan exited with `status` (from `waitpid`): evidence of
    /// its end, which only its supervisor observes.
    pub fn exited(self, status: i32) -> Input {
        Input::End(Evidence {
            generation: self.generation,
            status: Some(status),
        })
    }

    // NAME-PENDING: expired
    /// The plugin call that held the loan ended without an answer: it trapped, ran out of its
    /// instruction budget or passed its wall-clock bound, which the runtime that runs it observes.
    pub fn expired(self) -> Input {
        Input::Expire(Expiry {
            generation: self.generation,
        })
    }

    // NAME-PENDING: timed_out
    /// The borrower passed its time bound. This is a report, not evidence: the watch stays, and
    /// the ledger answers with a [`Fence`].
    pub fn timed_out(&self) -> Input {
        Input::TimedOut(Timeout {
            generation: self.generation,
        })
    }
}

impl Fence {
    /// The generation of the loan whose borrower is fenced.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    // NAME-PENDING: revoked
    /// The borrower's access was revoked (a remote host's memory registration, writes relayed
    /// under the loan's generation): its late writes have no effect, which is evidence of its end.
    pub fn revoked(self) -> Input {
        Input::End(Evidence {
            generation: self.generation,
            status: None,
        })
    }
}

impl Evidence {
    pub fn generation(&self) -> Generation {
        self.generation
    }

    /// The exit status, for evidence from a local process.
    pub fn status(&self) -> Option<i32> {
        self.status
    }
}

impl Action {
    pub fn holder(&self) -> Holder {
        self.holder
    }

    pub fn generation(&self) -> Generation {
        self.generation
    }

    pub fn resource(&self) -> ResourceId {
        self.resource
    }

    pub fn access(&self) -> Access {
        self.access
    }
}
