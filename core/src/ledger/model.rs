//! The ledger's specification: its state, its invariant, and every transition as a closed form
//! over the state (`specs/ownership.md` Part II §II.4).
//!
//! The state follows Atmosphere's flat permission layout: one map from resource to its
//! authoritative record (the core's `●a`, Definition 2) and one map of fragments (`◯b`), each
//! fragment named by the generation of the loan that lent it and the resource it is of. The
//! invariant ([`inv`]) is validity: for every resource, the combination of every fragment lent out
//! of it ([`content_parts`], [`crate::ledger::algebra::combine`]) is included in its
//! authoritative element, the right to rearrange its assignment is held by at most one decision,
//! and the resources drawn from every quota stay within it (Rule 1).
//!
//! Each transition is a function of the state ([`draw`], [`lend`], [`ended`], ...), guarded by a
//! predicate that says when the ledger accepts it ([`can_draw`], [`lendable`], ...); each
//! `lemma_*` proves that the transition preserves the invariant. A transition that lends or ends a
//! loan of several fragments is the sequence of its single-fragment steps ([`lend_items`],
//! [`end_all`]), each a frame-preserving update of one fragment (Definition 3).

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::algebra::ResourceAlgebra;
#[cfg(verus_keep_ghost)]
use vstd::resource::pcm::PCM;

use super::algebra::*;

verus! {

// NAME-PENDING: ResourceId
/// The name of a resource on the ledger.
pub type ResourceId = u64;

// NAME-PENDING: QuotaId
/// The name of a quota on the ledger.
pub type QuotaId = u64;

/// The generation of a loan: a number the ledger gives each loan once and never again, so an
/// ended loan's name is recognisable as such forever.
pub type Generation = u64;

/// What a fragment lets its holder do with its resource (§4.3): read it, write it, or decide who
/// holds it next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// A share: reading.
    Share,
    /// The whole: writing, freeing and reusing.
    Whole,
    /// The right to rearrange the resource's assignment, lent to a decision.
    Rearrange,
}

/// How long a loan lasts, and so how it may end (Definition 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    /// Until a plugin call returns; a call that ends without an answer expires.
    Call,
    /// Until a backend reports the completion event; the exit of its process is evidence.
    Completion,
    /// Until the implementation is unmounted.
    Mount,
    /// Until a remote host's end report; completed fencing is evidence.
    CrossHost,
}

/// Who holds a fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    Core,
    /// A plugin instance.
    Plugin(u64),
    /// A backend: the native code that performs an effect.
    Backend(u64),
    /// A remote host.
    Remote(u64),
    /// An implementation mounted at a mount point.
    Implementation(u64),
}

// NAME-PENDING: Kind
/// What a resource is (Definition 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A byte range of device or host memory that a kernel reads from one starting address.
    Page,
    /// The next positions of a request.
    Positions,
    /// One step of a group of GPUs.
    Step,
    /// The unread or unsent bytes of a connection.
    Bytes,
    /// An in-flight copy or device batch.
    Flight,
    /// The decision right at a mount point of the plugin registry; its content names the
    /// implementation mounted there.
    MountPoint,
}

// NAME-PENDING: Content
/// The value of a resource's authoritative element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// Nothing readable: fresh, or written by a borrower that ended without returning. Only a
    /// rewrite (a new loan of the whole), a recompute (the same) or a free is accepted.
    Undefined,
    /// Written by a borrower that returned normally, not yet committed.
    Written,
    /// Readable content, named by what determines it (for a mount point, the implementation).
    Named(u64),
}

// NAME-PENDING: Record
/// The authoritative record of one resource (the core's `●a` and what is lent out of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub kind: Kind,
    /// The quota the resource was drawn from.
    pub quota: QuotaId,
    /// The units drawn from the quota for it.
    pub amount: u64,
    /// The authoritative element: `Excl(c)` while whole, `Frac(WHOLE, Named(n))` while published.
    pub content: Element<Content>,
    /// The combination of every share or whole lent out of `content`.
    pub lent: Element<Content>,
    /// The resource the last decision assigned this one to.
    pub assignment: Option<ResourceId>,
    /// The decision loan holding the right to rearrange the assignment (`Excl` on it).
    pub deciding: Option<Generation>,
    /// For a mount point, how many implementations its current one covers.
    pub depth: u64,
    /// For a mount point, a decision at it expired: it falls back once it is whole.
    pub faulty: bool,
}

/// One fragment lent out of a resource (`◯b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fragment {
    pub resource: ResourceId,
    pub access: Access,
    /// `Excl(c)` for the whole, `Frac(q, Named(n))` for a share, the unit for the right to
    /// rearrange (whose exclusivity is recorded in [`Record::deciding`]).
    pub element: Element<Content>,
    pub term: Term,
    pub holder: Holder,
    pub generation: Generation,
}

/// A quota: the units its resources may draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quota {
    pub limit: u64,
    pub drawn: u64,
}

// NAME-PENDING: LoanView
/// A loan in the specification: its holder and term, and the resources of its fragments in the
/// order they were lent.
pub ghost struct LoanView {
    pub holder: Holder,
    pub term: Term,
    pub resources: Seq<ResourceId>,
    /// The mount point the loan holds a share of: it is a decision (or the mount) at it.
    pub mount: Option<ResourceId>,
}

// NAME-PENDING: Model
/// The state of the ledger.
#[verifier::ext_equal]
pub ghost struct Model {
    pub resources: Map<ResourceId, Record>,
    pub fragments: Map<(Generation, ResourceId), Fragment>,
    pub loans: Map<Generation, LoanView>,
    pub quotas: Map<QuotaId, Quota>,
    /// `(mount point, depth)` to the implementation covered at that depth.
    pub covered: Map<(ResourceId, u64), u64>,
    /// The generation the next loan gets.
    pub next: Generation,
}

// ---------------------------------------------------------------------------
// Validity
// ---------------------------------------------------------------------------

/// The value an authoritative element holds.
pub open spec fn value_of<V>(e: Element<V>) -> V {
    match e {
        Element::Excl(v) => v,
        Element::Frac(_, v) => v,
        Element::Ag(v) => v,
        _ => arbitrary(),
    }
}

/// `held` lets its holder do what `needed` asks: the whole includes a share.
pub open spec fn permits(held: Access, needed: Access) -> bool {
    held == needed || (held == Access::Whole && needed == Access::Share)
}

/// The elements of every share or whole lent out of resource `r`.
pub open spec fn content_parts(
    fragments: Map<(Generation, ResourceId), Fragment>,
    r: ResourceId,
) -> Map<(Generation, ResourceId), Element<Content>> {
    Map::new(
        fragments.dom().filter(
            |k: (Generation, ResourceId)|
                fragments[k].resource == r && fragments[k].access != Access::Rearrange,
        ),
        |k: (Generation, ResourceId)| fragments[k].element,
    )
}

/// What every resource drawn from quota `q` holds of it: the share `amount` of its units.
pub open spec fn draws(resources: Map<ResourceId, Record>, q: QuotaId) -> Map<ResourceId, Element<()>> {
    Map::new(
        resources.dom().filter(|r: ResourceId| resources[r].quota == q),
        |r: ResourceId| Element::Frac(resources[r].amount, ()),
    )
}

/// The combination of draws totalling `drawn` units.
pub open spec fn drawn_element(drawn: u64) -> Element<()> {
    if drawn == 0 {
        Element::Unit
    } else {
        Element::Frac(drawn, ())
    }
}

/// Resource `r`'s record is valid against the fragments lent out of it.
pub open spec fn record_valid(m: Model, r: ResourceId) -> bool {
    let rec = m.resources[r];
    &&& authoritative(rec.content)
    &&& (rec.content is Frac ==> value_of(rec.content) is Named)
    &&& fits(rec.lent, rec.content)
    &&& rec.lent == combine(content_parts(m.fragments, r))
    &&& (rec.deciding is Some ==> m.fragments.contains_key((rec.deciding->Some_0, r))
        && m.fragments[(rec.deciding->Some_0, r)].access == Access::Rearrange)
    &&& forall|g: Generation| #[trigger]
        m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access == Access::Rearrange
            ==> rec.deciding == Some(g)
    &&& m.quotas.contains_key(rec.quota)
    &&& rec.amount > 0
    &&& (rec.kind == Kind::MountPoint ==> forall|i: u64|
        i < rec.depth ==> #[trigger] m.covered.contains_key((r, i)))
    &&& (rec.kind != Kind::MountPoint ==> rec.depth == 0 && !rec.faulty)
}

/// The fragment named `k` is a fragment of a live loan and of a live resource, with the element
/// its access requires.
pub open spec fn fragment_valid(m: Model, k: (Generation, ResourceId)) -> bool {
    let f = m.fragments[k];
    &&& f.generation == k.0
    &&& f.resource == k.1
    &&& m.resources.contains_key(k.1)
    &&& m.loans.contains_key(k.0)
    &&& m.loans[k.0].resources.contains(k.1)
    &&& f.holder == m.loans[k.0].holder
    &&& f.term == m.loans[k.0].term
    &&& match f.access {
        Access::Whole => f.element is Excl,
        Access::Share => f.element is Frac && f.element->Frac_0 > 0,
        Access::Rearrange => f.element == Element::<Content>::Unit,
    }
    &&& (m.resources[k.1].kind == Kind::MountPoint ==> f.access == Access::Share)
}

/// Loan `g` names exactly its fragments, and its mount point when it holds a share of one.
pub open spec fn loan_valid(m: Model, g: Generation) -> bool {
    let l = m.loans[g];
    &&& g < m.next
    &&& l.resources.no_duplicates()
    &&& forall|i: int|
        0 <= i < l.resources.len() ==> m.fragments.contains_key((g, #[trigger] l.resources[i]))
    &&& (l.mount is Some ==> l.resources.contains(l.mount->Some_0) && m.resources.contains_key(
        l.mount->Some_0,
    ) && m.resources[l.mount->Some_0].kind == Kind::MountPoint)
    &&& forall|i: int|
        0 <= i < l.resources.len() && m.resources[#[trigger] l.resources[i]].kind
            == Kind::MountPoint ==> l.mount == Some(l.resources[i])
}

/// The resources drawn from quota `q` combine to its drawn units, within its limit (Rule 1).
pub open spec fn quota_valid(m: Model, q: QuotaId) -> bool {
    &&& combine(draws(m.resources, q)) == drawn_element(m.quotas[q].drawn)
    &&& m.quotas[q].drawn <= m.quotas[q].limit
}

/// The ledger's invariant: validity of every resource, fragment, loan and quota.
pub open spec fn inv(m: Model) -> bool {
    &&& forall|r: ResourceId| #[trigger] m.resources.contains_key(r) ==> record_valid(m, r)
    &&& forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) ==> fragment_valid(m, k)
    &&& forall|g: Generation| #[trigger] m.loans.contains_key(g) ==> loan_valid(m, g)
    &&& forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) ==> quota_valid(m, q)
    &&& forall|k: (ResourceId, u64)| #[trigger]
        m.covered.contains_key(k) ==> m.resources.contains_key(k.0) && m.resources[k.0].kind
            == Kind::MountPoint && k.1 < m.resources[k.0].depth
}

/// The ledger before anything is drawn: the given quotas, nothing drawn from them.
pub open spec fn initial(quotas: Map<QuotaId, Quota>) -> Model {
    Model {
        resources: Map::empty(),
        fragments: Map::empty(),
        loans: Map::empty(),
        quotas,
        covered: Map::empty(),
        next: 0,
    }
}

// ---------------------------------------------------------------------------
// Facts the invariant gives
// ---------------------------------------------------------------------------

/// The parts of `r` after inserting a fresh fragment.
pub proof fn lemma_parts_insert(
    fragments: Map<(Generation, ResourceId), Fragment>,
    k: (Generation, ResourceId),
    f: Fragment,
    r: ResourceId,
)
    requires
        !fragments.contains_key(k),
    ensures
        content_parts(fragments.insert(k, f), r) == if f.resource == r && f.access
            != Access::Rearrange {
            content_parts(fragments, r).insert(k, f.element)
        } else {
            content_parts(fragments, r)
        },
{
    if f.resource == r && f.access != Access::Rearrange {
        assert(content_parts(fragments.insert(k, f), r) =~= content_parts(fragments, r).insert(
            k,
            f.element,
        ));
    } else {
        assert(content_parts(fragments.insert(k, f), r) =~= content_parts(fragments, r));
    }
}

/// The parts of `r` after removing a fragment.
pub proof fn lemma_parts_remove(
    fragments: Map<(Generation, ResourceId), Fragment>,
    k: (Generation, ResourceId),
    r: ResourceId,
)
    ensures
        content_parts(fragments.remove(k), r) == content_parts(fragments, r).remove(k),
{
    assert(content_parts(fragments.remove(k), r) =~= content_parts(fragments, r).remove(k));
}

/// No fragment is lent out of a resource whose record lends nothing and decides nothing.
pub proof fn lemma_nothing_lent(m: Model, r: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(r),
        m.resources[r].lent == Element::<Content>::Unit,
        m.resources[r].deciding is None,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger]
            m.fragments.contains_key(k) ==> m.fragments[k].resource != r,
{
    assert(record_valid(m, r));
    let parts = content_parts(m.fragments, r);
    assert forall|k: (Generation, ResourceId)| parts.contains_key(k) implies parts[k]
        != Element::<Content>::Unit by {
        assert(fragment_valid(m, k));
    }
    lemma_combine_nothing(parts);
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) implies m.fragments[k].resource != r by {
        assert(fragment_valid(m, k));
        if m.fragments[k].resource == r {
            if m.fragments[k].access == Access::Rearrange {
                assert(m.fragments.contains_key((k.0, r)));
            } else {
                assert(parts.contains_key(k));
            }
        }
    }
}

/// Removing or replacing resources other than those a quota's draws name, with the same quota
/// and amount, leaves its draws.
pub proof fn lemma_draws_same(
    a: Map<ResourceId, Record>,
    b: Map<ResourceId, Record>,
    q: QuotaId,
)
    requires
        a.dom() =~= b.dom(),
        forall|r: ResourceId| #[trigger]
            a.contains_key(r) ==> a[r].quota == b[r].quota && a[r].amount == b[r].amount,
    ensures
        draws(a, q) == draws(b, q),
{
    assert(draws(a, q) =~= draws(b, q));
}

// ---------------------------------------------------------------------------
// Drawing and returning to a quota (Rule 1)
// ---------------------------------------------------------------------------

/// The record of a resource just drawn: whole at the core, content undefined.
pub open spec fn fresh(kind: Kind, quota: QuotaId, amount: u64) -> Record {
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
    }
}

pub open spec fn can_draw(m: Model, quota: QuotaId, resource: ResourceId, amount: u64) -> bool {
    &&& m.quotas.contains_key(quota)
    &&& !m.resources.contains_key(resource)
    &&& amount > 0
    &&& m.quotas[quota].drawn + amount <= m.quotas[quota].limit
}

/// Creates `resource` by drawing `amount` units from `quota`.
pub open spec fn draw(
    m: Model,
    quota: QuotaId,
    resource: ResourceId,
    kind: Kind,
    amount: u64,
) -> Model {
    Model {
        resources: m.resources.insert(resource, fresh(kind, quota, amount)),
        quotas: m.quotas.insert(
            quota,
            Quota { drawn: (m.quotas[quota].drawn + amount) as u64, ..m.quotas[quota] },
        ),
        ..m
    }
}

pub proof fn lemma_draw(m: Model, quota: QuotaId, resource: ResourceId, kind: Kind, amount: u64)
    requires
        inv(m),
        can_draw(m, quota, resource, amount),
    ensures
        inv(draw(m, quota, resource, kind, amount)),
{
    let post = draw(m, quota, resource, kind, amount);
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) implies k.1 != resource by {
        assert(fragment_valid(m, k));
    }
    assert(content_parts(m.fragments, resource) =~= Map::empty());
    assert forall|r: ResourceId| #[trigger] post.resources.contains_key(r) implies record_valid(
        post,
        r,
    ) by {
        if r != resource {
            assert(record_valid(m, r));
        } else {
            lemma_combine_empty::<(Generation, ResourceId), Element<Content>>();
            assert forall|g: Generation| #[trigger]
                post.fragments.contains_key((g, r)) implies post.fragments[(g, r)].access
                != Access::Rearrange by {
                assert(fragment_valid(m, (g, r)));
            }
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
    }
    assert forall|g: Generation| #[trigger] post.loans.contains_key(g) implies loan_valid(
        post,
        g,
    ) by {
        assert(loan_valid(m, g));
        let l = m.loans[g];
        assert forall|i: int| 0 <= i < l.resources.len() implies l.resources[i] != resource by {
            assert(m.fragments.contains_key((g, l.resources[i])));
        }
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
        if q == quota {
            assert(draws(post.resources, q) =~= draws(m.resources, q).insert(
                resource,
                Element::Frac(amount, ()),
            ));
            lemma_combine_insert(draws(m.resources, q), resource, Element::Frac(amount, ()));
        } else {
            assert(draws(post.resources, q) =~= draws(m.resources, q));
        }
    }
}

/// A resource is freed only from the whole at the core: nothing lent, no decision over it, not
/// published, nothing covered.
pub open spec fn can_free(m: Model, resource: ResourceId) -> bool {
    &&& m.resources.contains_key(resource)
    &&& m.resources[resource].lent == Element::<Content>::Unit
    &&& m.resources[resource].deciding is None
    &&& m.resources[resource].content is Excl
    &&& m.resources[resource].depth == 0
}

/// Destroys `resource`, returning its units to its quota.
pub open spec fn free(m: Model, resource: ResourceId) -> Model {
    let rec = m.resources[resource];
    Model {
        resources: m.resources.remove(resource),
        quotas: m.quotas.insert(
            rec.quota,
            Quota { drawn: (m.quotas[rec.quota].drawn - rec.amount) as u64, ..m.quotas[rec.quota] },
        ),
        ..m
    }
}

pub proof fn lemma_free(m: Model, resource: ResourceId)
    requires
        inv(m),
        can_free(m, resource),
    ensures
        inv(free(m, resource)),
        m.quotas[m.resources[resource].quota].drawn >= m.resources[resource].amount,
{
    let post = free(m, resource);
    let rec = m.resources[resource];
    lemma_nothing_lent(m, resource);
    assert(record_valid(m, resource));
    assert forall|r: ResourceId| #[trigger] post.resources.contains_key(r) implies record_valid(
        post,
        r,
    ) by {
        assert(record_valid(m, r));
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
    }
    assert forall|g: Generation| #[trigger] post.loans.contains_key(g) implies loan_valid(
        post,
        g,
    ) by {
        assert(loan_valid(m, g));
        let l = m.loans[g];
        assert forall|i: int| 0 <= i < l.resources.len() implies l.resources[i] != resource by {
            assert(m.fragments.contains_key((g, l.resources[i])));
            assert(fragment_valid(m, (g, l.resources[i])));
        }
    }
    let q0 = rec.quota;
    assert(quota_valid(m, q0));
    let d = draws(m.resources, q0);
    assert(d.contains_key(resource));
    lemma_combine_remove(d, resource);
    lemma_without(Element::Frac(rec.amount, ()), combine(d.remove(resource)));
    assert(m.quotas[q0].drawn >= rec.amount);
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
        if q == q0 {
            assert(draws(post.resources, q) =~= d.remove(resource));
        } else {
            assert(draws(post.resources, q) =~= draws(m.resources, q));
        }
    }
    assert forall|k: (ResourceId, u64)| #[trigger] post.covered.contains_key(k) implies k.0
        != resource by {
    }
}

// ---------------------------------------------------------------------------
// Commit, publish, reclaim: actions of the core on what it holds whole
// ---------------------------------------------------------------------------

/// Replaces resource `r`'s authoritative content.
pub open spec fn set_content(m: Model, r: ResourceId, content: Element<Content>) -> Model {
    Model {
        resources: m.resources.insert(r, Record { content, ..m.resources[r] }),
        ..m
    }
}

/// Commit: private writes become readable content named `name`. The core holds the whole, and the
/// content was written by a borrower that returned normally.
pub open spec fn can_commit(m: Model, r: ResourceId) -> bool {
    &&& m.resources.contains_key(r)
    &&& m.resources[r].kind != Kind::MountPoint
    &&& m.resources[r].lent == Element::<Content>::Unit
    &&& m.resources[r].content == Element::Excl(Content::Written)
}

/// Publish: the whole becomes every share of its named content.
pub open spec fn can_publish(m: Model, r: ResourceId) -> bool {
    &&& m.resources.contains_key(r)
    &&& m.resources[r].kind != Kind::MountPoint
    &&& m.resources[r].lent == Element::<Content>::Unit
    &&& m.resources[r].content is Excl
    &&& value_of(m.resources[r].content) is Named
}

/// Reclaim: every share has returned, so the core recovers the whole.
pub open spec fn can_reclaim(m: Model, r: ResourceId) -> bool {
    &&& m.resources.contains_key(r)
    &&& m.resources[r].kind != Kind::MountPoint
    &&& m.resources[r].content is Frac
    &&& m.resources[r].lent == Element::<Content>::Unit
}

/// The content of a whole the core holds changes: commit, publish, reclaim, mount, unmount.
pub proof fn lemma_set_content(m: Model, r: ResourceId, content: Element<Content>)
    requires
        inv(m),
        m.resources.contains_key(r),
        m.resources[r].lent == Element::<Content>::Unit,
        authoritative(content),
        content is Frac ==> value_of(content) is Named,
    ensures
        inv(set_content(m, r, content)),
{
    let post = set_content(m, r, content);
    assert forall|x: ResourceId| #[trigger] post.resources.contains_key(x) implies record_valid(
        post,
        x,
    ) by {
        assert(record_valid(m, x));
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
    }
    assert forall|g: Generation| #[trigger] post.loans.contains_key(g) implies loan_valid(
        post,
        g,
    ) by {
        assert(loan_valid(m, g));
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
        lemma_draws_same(m.resources, post.resources, q);
    }
}

// ---------------------------------------------------------------------------
// Mount points (§4.7): replacement requires the whole
// ---------------------------------------------------------------------------

/// A mount point is replaced only while whole: no decision and no mount holds a share of it.
pub open spec fn can_mount(m: Model, p: ResourceId) -> bool {
    &&& m.resources.contains_key(p)
    &&& m.resources[p].kind == Kind::MountPoint
    &&& m.resources[p].lent == Element::<Content>::Unit
    &&& m.resources[p].depth < u64::MAX
}

/// Mounts `implementation` at `p`, covering the implementation mounted there, if any.
pub open spec fn mount(m: Model, p: ResourceId, implementation: u64) -> Model {
    let rec = m.resources[p];
    let covers = rec.content is Frac;
    Model {
        resources: m.resources.insert(
            p,
            Record {
                content: Element::Frac(WHOLE, Content::Named(implementation)),
                depth: if covers {
                    (rec.depth + 1) as u64
                } else {
                    rec.depth
                },
                faulty: false,
                ..rec
            },
        ),
        covered: if covers {
            m.covered.insert((p, rec.depth), value_of(rec.content)->Named_0)
        } else {
            m.covered
        },
        ..m
    }
}

/// A mount point with an implementation unmounts it only while whole.
pub open spec fn can_unmount(m: Model, p: ResourceId) -> bool {
    &&& m.resources.contains_key(p)
    &&& m.resources[p].kind == Kind::MountPoint
    &&& m.resources[p].lent == Element::<Content>::Unit
    &&& m.resources[p].content is Frac
}

/// Unmounts the implementation at `p`, revealing the one it covered (or leaving `p` empty).
pub open spec fn unmount(m: Model, p: ResourceId) -> Model {
    let rec = m.resources[p];
    if rec.depth > 0 {
        let below = (rec.depth - 1) as u64;
        Model {
            resources: m.resources.insert(
                p,
                Record {
                    content: Element::Frac(WHOLE, Content::Named(m.covered[(p, below)])),
                    depth: below,
                    faulty: false,
                    ..rec
                },
            ),
            covered: m.covered.remove((p, below)),
            ..m
        }
    } else {
        Model {
            resources: m.resources.insert(
                p,
                Record { content: Element::Excl(Content::Undefined), faulty: false, ..rec },
            ),
            ..m
        }
    }
}

/// Mounting and unmounting change only the mount point's own record and covered stack.
pub proof fn lemma_mount_point(m: Model, p: ResourceId, post: Model)
    requires
        inv(m),
        m.resources.contains_key(p),
        m.resources[p].kind == Kind::MountPoint,
        post.fragments == m.fragments,
        post.loans == m.loans,
        post.quotas == m.quotas,
        post.next == m.next,
        post.resources.dom() =~= m.resources.dom(),
        forall|r: ResourceId| #[trigger]
            m.resources.contains_key(r) && r != p ==> post.resources[r] == m.resources[r],
        forall|k: (ResourceId, u64)| #[trigger]
            m.covered.contains_key(k) && k.0 != p ==> post.covered.contains_key(k),
        ({
            let a = m.resources[p];
            let b = post.resources[p];
            &&& b.kind == a.kind && b.quota == a.quota && b.amount == a.amount
            &&& b.lent == a.lent && b.deciding == a.deciding && b.assignment == a.assignment
            &&& authoritative(b.content)
            &&& (b.content is Frac ==> value_of(b.content) is Named)
            &&& fits(b.lent, b.content)
        }),
        forall|i: u64| i < post.resources[p].depth ==> #[trigger] post.covered.contains_key((p, i)),
        forall|k: (ResourceId, u64)| #[trigger]
            post.covered.contains_key(k) ==> (m.covered.contains_key(k) && k.0 != p) || (k.0 == p
                && k.1 < post.resources[p].depth),
    ensures
        inv(post),
{
    assert forall|x: ResourceId| #[trigger] post.resources.contains_key(x) implies record_valid(
        post,
        x,
    ) by {
        assert(record_valid(m, x));
        if x != p && m.resources[x].kind == Kind::MountPoint {
            assert forall|i: u64| i < post.resources[x].depth implies #[trigger]
                post.covered.contains_key((x, i)) by {
                assert(m.covered.contains_key((x, i)));
            }
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
    }
    assert forall|g: Generation| #[trigger] post.loans.contains_key(g) implies loan_valid(
        post,
        g,
    ) by {
        assert(loan_valid(m, g));
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
        lemma_draws_same(m.resources, post.resources, q);
    }
    assert forall|k: (ResourceId, u64)| #[trigger] post.covered.contains_key(k) implies post.resources.contains_key(k.0) && post.resources[k.0].kind == Kind::MountPoint && k.1 < post.resources[k.0].depth by {
        if k.0 != p {
            assert(m.covered.contains_key(k));
        }
    }
}

pub proof fn lemma_mount(m: Model, p: ResourceId, implementation: u64)
    requires
        inv(m),
        can_mount(m, p),
    ensures
        inv(mount(m, p, implementation)),
{
    let post = mount(m, p, implementation);
    assert(record_valid(m, p));
    lemma_mount_point(m, p, post);
}

pub proof fn lemma_unmount(m: Model, p: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(p),
        m.resources[p].kind == Kind::MountPoint,
        m.resources[p].lent == Element::<Content>::Unit,
    ensures
        inv(unmount(m, p)),
{
    let post = unmount(m, p);
    assert(record_valid(m, p));
    if m.resources[p].depth > 0 {
        assert(m.covered.contains_key((p, (m.resources[p].depth - 1) as u64)));
    }
    lemma_mount_point(m, p, post);
}

// ---------------------------------------------------------------------------
// Lending (§4.3)
// ---------------------------------------------------------------------------

/// Resource `r` can be lent with `access` (and `share` units for a share).
///
/// Writing needs the whole (Rule 2): the core lends the whole only of an unpublished resource of
/// which nothing is lent; its content may be undefined (a rewrite or recompute). Reading needs a
/// share of published, named content, which never exceeds the whole. The right to rearrange is
/// lent to one decision at a time. A mount point is lent only as shares, to the decisions at it
/// and to its mount, and not while it falls back.
pub open spec fn lendable(m: Model, r: ResourceId, access: Access, share: u64) -> bool {
    m.resources.contains_key(r) && record_lendable(m.resources[r], access, share)
}

/// [`lendable`] for the record of the resource.
pub open spec fn record_lendable(rec: Record, access: Access, share: u64) -> bool {
    match access {
        Access::Whole => {
            &&& rec.kind != Kind::MountPoint
            &&& rec.lent == Element::<Content>::Unit
            &&& rec.content is Excl
        },
        Access::Share => {
            &&& share > 0
            &&& rec.content is Frac
            &&& !rec.faulty
            &&& match rec.lent {
                Element::Unit => true,
                Element::Frac(s, _) => s + share <= WHOLE,
                _ => false,
            }
        },
        Access::Rearrange => {
            &&& rec.kind != Kind::MountPoint
            &&& rec.deciding is None
        },
    }
}

/// The element a fragment lent with `access` holds out of the authoritative `content`.
pub open spec fn lent_element(content: Element<Content>, access: Access, share: u64) -> Element<
    Content,
> {
    match access {
        Access::Whole => content,
        Access::Share => Element::Frac(share, value_of(content)),
        Access::Rearrange => Element::Unit,
    }
}

/// The record of a resource after lending a fragment of it to loan `g`.
pub open spec fn lend_record(rec: Record, access: Access, share: u64, g: Generation) -> Record {
    match access {
        Access::Rearrange => Record { deciding: Some(g), ..rec },
        _ => Record {
            lent: Element::op(lent_element(rec.content, access, share), rec.lent),
            ..rec
        },
    }
}

/// Opens loan `next` with no fragment yet.
pub open spec fn open(m: Model, holder: Holder, term: Term) -> Model {
    Model {
        loans: m.loans.insert(
            m.next,
            LoanView { holder, term, resources: Seq::empty(), mount: None },
        ),
        next: (m.next + 1) as Generation,
        ..m
    }
}

/// Lends one fragment of `r` to the open loan `g`.
pub open spec fn lend_one(m: Model, g: Generation, share: u64, r: ResourceId, access: Access) -> Model {
    let rec = m.resources[r];
    let l = m.loans[g];
    Model {
        resources: m.resources.insert(r, lend_record(rec, access, share, g)),
        fragments: m.fragments.insert(
            (g, r),
            Fragment {
                resource: r,
                access,
                element: lent_element(rec.content, access, share),
                term: l.term,
                holder: l.holder,
                generation: g,
            },
        ),
        loans: m.loans.insert(
            g,
            LoanView {
                resources: l.resources.push(r),
                mount: if rec.kind == Kind::MountPoint {
                    Some(r)
                } else {
                    l.mount
                },
                ..l
            },
        ),
        ..m
    }
}

/// Lends every item to the open loan `g`, in order.
pub open spec fn lend_items(
    m: Model,
    g: Generation,
    share: u64,
    items: Seq<(ResourceId, Access)>,
) -> Model
    decreases items.len(),
{
    if items.len() == 0 {
        m
    } else {
        let last = items.last();
        lend_one(lend_items(m, g, share, items.drop_last()), g, share, last.0, last.1)
    }
}

/// The resources of a loan's items.
pub open spec fn item_resources(items: Seq<(ResourceId, Access)>) -> Seq<ResourceId> {
    items.map_values(|x: (ResourceId, Access)| x.0)
}

/// The number of items of mount points.
pub open spec fn mount_items(m: Model, items: Seq<(ResourceId, Access)>) -> nat
    decreases items.len(),
{
    if items.len() == 0 {
        0
    } else {
        mount_items(m, items.drop_last()) + if m.resources[items.last().0].kind
            == Kind::MountPoint {
            1nat
        } else {
            0nat
        }
    }
}

/// The ledger lends `items` as one loan: at least one, of distinct resources, at most one of a
/// mount point, each lendable, and a generation is left to name it.
pub open spec fn can_lend(m: Model, share: u64, items: Seq<(ResourceId, Access)>) -> bool {
    &&& m.next < u64::MAX
    &&& items.len() > 0
    &&& item_resources(items).no_duplicates()
    &&& mount_items(m, items) <= 1
    &&& forall|i: int| 0 <= i < items.len() ==> lendable(m, (#[trigger] items[i]).0, items[i].1, share)
}

/// A prefix of a loan's items has no more mount points than all of them.
pub proof fn lemma_mount_items_prefix(m: Model, items: Seq<(ResourceId, Access)>, i: int)
    requires
        0 <= i <= items.len(),
    ensures
        mount_items(m, items.take(i)) <= mount_items(m, items),
    decreases items.len() - i,
{
    if i < items.len() {
        lemma_mount_items_prefix(m, items, i + 1);
        assert(items.take(i + 1).drop_last() =~= items.take(i));
    } else {
        assert(items.take(i) =~= items);
    }
}

/// Lends `items` to `holder` until `term` ends, as loan `m.next`.
pub open spec fn lend(
    m: Model,
    holder: Holder,
    term: Term,
    share: u64,
    items: Seq<(ResourceId, Access)>,
) -> Model {
    lend_items(open(m, holder, term), m.next, share, items)
}

pub proof fn lemma_open(m: Model, holder: Holder, term: Term)
    requires
        inv(m),
        m.next < u64::MAX,
    ensures
        inv(open(m, holder, term)),
        !m.loans.contains_key(m.next),
{
    let post = open(m, holder, term);
    if m.loans.contains_key(m.next) {
        assert(loan_valid(m, m.next));
    }
    assert forall|r: ResourceId| #[trigger] post.resources.contains_key(r) implies record_valid(
        post,
        r,
    ) by {
        assert(record_valid(m, r));
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
        assert(loan_valid(m, k.0));
    }
    assert forall|g: Generation| #[trigger] post.loans.contains_key(g) implies loan_valid(
        post,
        g,
    ) by {
        if g != m.next {
            assert(loan_valid(m, g));
        }
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
    }
}

/// Lending one fragment is a frame-preserving update: the fragment's element is split off the
/// core's part of the authoritative element, so every resource stays valid.
pub proof fn lemma_lend_one(m: Model, g: Generation, share: u64, r: ResourceId, access: Access)
    requires
        inv(m),
        m.loans.contains_key(g),
        lendable(m, r, access, share),
        !m.loans[g].resources.contains(r),
        m.resources[r].kind == Kind::MountPoint ==> m.loans[g].mount is None,
    ensures
        inv(lend_one(m, g, share, r, access)),
{
    let post = lend_one(m, g, share, r, access);
    let rec = m.resources[r];
    let elem = lent_element(rec.content, access, share);
    let f = post.fragments[(g, r)];
    assert(record_valid(m, r));
    assert(loan_valid(m, g));
    if m.fragments.contains_key((g, r)) {
        assert(fragment_valid(m, (g, r)));
    }
    assert(!m.fragments.contains_key((g, r)));
    assert forall|x: ResourceId| #[trigger] post.resources.contains_key(x) implies record_valid(
        post,
        x,
    ) by {
        assert(record_valid(m, x));
        lemma_parts_insert(m.fragments, (g, r), f, x);
        if x == r {
            if access != Access::Rearrange {
                lemma_combine_insert(content_parts(m.fragments, r), (g, r), elem);
                if access == Access::Share {
                    match rec.lent {
                        Element::Frac(s, v) => {
                            assert(v == value_of(rec.content));
                        },
                        _ => {},
                    }
                }
            } else {
                assert forall|h: Generation| #[trigger]
                    post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                        == Access::Rearrange implies post.resources[x].deciding == Some(h) by {
                    if h != g {
                        assert(m.fragments.contains_key((h, x)));
                    }
                }
            }
        } else {
            assert forall|h: Generation| #[trigger]
                post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                    == Access::Rearrange implies post.resources[x].deciding == Some(h) by {
                assert(m.fragments.contains_key((h, x)));
            }
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        let l = m.loans[g];
        if k != (g, r) {
            assert(fragment_valid(m, k));
            if k.0 == g {
                let j = choose|j: int| 0 <= j < l.resources.len() && l.resources[j] == k.1;
                assert(post.loans[g].resources[j] == k.1);
            }
        } else {
            assert(post.loans[g].resources[l.resources.len() as int] == r);
        }
    }
    assert forall|h: Generation| #[trigger] post.loans.contains_key(h) implies loan_valid(
        post,
        h,
    ) by {
        assert(loan_valid(m, h));
        if h == g {
            let l = m.loans[g];
            let l2 = post.loans[g];
            assert forall|i: int| 0 <= i < l2.resources.len() implies post.fragments.contains_key(
                (g, #[trigger] l2.resources[i]),
            ) by {
                if i < l.resources.len() {
                    assert(l2.resources[i] == l.resources[i]);
                }
            }
            assert forall|i: int|
                0 <= i < l2.resources.len() && post.resources[#[trigger] l2.resources[i]].kind
                    == Kind::MountPoint implies l2.mount == Some(l2.resources[i]) by {
                if i < l.resources.len() {
                    assert(l2.resources[i] == l.resources[i]);
                }
            }
            if l2.mount is Some {
                if rec.kind != Kind::MountPoint {
                    assert(l.resources.contains(l.mount->Some_0));
                    let j = choose|j: int| 0 <= j < l.resources.len() && l.resources[j] == l.mount->Some_0;
                    assert(l2.resources[j] == l.mount->Some_0);
                } else {
                    assert(l2.resources[l.resources.len() as int] == r);
                }
            }
        }
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
        lemma_draws_same(m.resources, post.resources, q);
    }
}

// ---------------------------------------------------------------------------
// Ending a loan (Definition 5, Rule 3)
// ---------------------------------------------------------------------------

/// The pick map a decision's answer gives: each candidate resource to the candidate it is
/// assigned to.
pub open spec fn pick_map(picks: Seq<(ResourceId, ResourceId)>) -> Map<ResourceId, ResourceId>
    decreases picks.len(),
{
    if picks.len() == 0 {
        Map::empty()
    } else {
        pick_map(picks.drop_last()).insert(picks.last().0, picks.last().1)
    }
}

/// A decision's answer is built from the candidates lent to it: every pick assigns a distinct
/// candidate whose assignment loan `g` may rearrange, to a resource loan `g` was lent.
pub open spec fn valid_picks(m: Model, g: Generation, picks: Seq<(ResourceId, ResourceId)>) -> bool {
    &&& picks.map_values(|p: (ResourceId, ResourceId)| p.0).no_duplicates()
    &&& forall|i: int|
        0 <= i < picks.len() ==> {
            &&& m.fragments.contains_key((g, (#[trigger] picks[i]).0))
            &&& m.fragments[(g, picks[i].0)].access == Access::Rearrange
            &&& m.fragments.contains_key((g, picks[i].1))
        }
}

/// The record of a resource after its fragment `f` of an ending loan returns: a whole returned
/// normally leaves its content written, one whose borrower ended without returning leaves it
/// undefined; a share returns its units; the right to rearrange returns with the picked
/// assignment, if any.
pub open spec fn end_record(
    rec: Record,
    f: Fragment,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
) -> Record {
    match f.access {
        Access::Whole => Record {
            lent: without(rec.lent, f.element),
            content: Element::Excl(
                if fault {
                    Content::Undefined
                } else {
                    Content::Written
                },
            ),
            ..rec
        },
        Access::Share => Record { lent: without(rec.lent, f.element), ..rec },
        Access::Rearrange => Record {
            deciding: None,
            assignment: if picks.contains_key(f.resource) {
                Some(picks[f.resource])
            } else {
                rec.assignment
            },
            ..rec
        },
    }
}

/// Returns the last fragment of loan `g`.
pub open spec fn end_one(
    m: Model,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
) -> Model {
    let l = m.loans[g];
    let r = l.resources.last();
    let f = m.fragments[(g, r)];
    Model {
        resources: m.resources.insert(r, end_record(m.resources[r], f, fault, picks)),
        fragments: m.fragments.remove((g, r)),
        loans: m.loans.insert(
            g,
            LoanView {
                resources: l.resources.drop_last(),
                mount: if l.mount == Some(r) {
                    None
                } else {
                    l.mount
                },
                ..l
            },
        ),
        ..m
    }
}

/// Returns every fragment of loan `g`, last lent first.
pub open spec fn end_all(
    m: Model,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
) -> Model
    decreases m.loans[g].resources.len(),
{
    if m.loans[g].resources.len() == 0 {
        m
    } else {
        end_all(end_one(m, g, fault, picks), g, fault, picks)
    }
}

/// Forgets loan `g` once it holds nothing: its generation never names a loan again.
pub open spec fn close(m: Model, g: Generation) -> Model {
    Model { loans: m.loans.remove(g), ..m }
}

// NAME-PENDING: settle
/// After a loan that held a share of mount point `mount` ends: if a decision at it expired the
/// mount point is faulty, and a faulty mount point falls back to the implementation it covered as
/// soon as it is whole (the second new transition).
pub open spec fn settle(m: Model, mount: Option<ResourceId>, expire: bool) -> Model {
    match mount {
        None => m,
        Some(p) => {
            let rec = m.resources[p];
            let faulty = rec.faulty || expire;
            if faulty && rec.lent == Element::<Content>::Unit {
                unmount(m, p)
            } else {
                Model { resources: m.resources.insert(p, Record { faulty, ..rec }), ..m }
            }
        },
    }
}

/// Ends loan `g`: every fragment returns ([`end_all`]), the loan is forgotten, and a mount point it
/// held a share of settles.
///
/// `fault` is whether the borrower ended without returning (on evidence of its end, or a call
/// whose term expired): then every whole it held is left with undefined content (the first new
/// transition). `picks` is the decision's answer applied to the assignments it was lent; `expire`
/// is whether a decision's term expired, which makes its mount point fall back.
pub open spec fn ended(
    m: Model,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
) -> Model {
    settle(close(end_all(m, g, fault, picks), g), m.loans[g].mount, expire)
}

/// Returning one fragment is a frame-preserving update: the fragment's element rejoins the core's
/// part, and a whole may come back rewritten (written, or undefined after a fault).
pub proof fn lemma_end_one(m: Model, g: Generation, fault: bool, picks: Map<ResourceId, ResourceId>)
    requires
        inv(m),
        m.loans.contains_key(g),
        m.loans[g].resources.len() > 0,
    ensures
        inv(end_one(m, g, fault, picks)),
        end_one(m, g, fault, picks).loans.contains_key(g),
        end_one(m, g, fault, picks).loans[g].resources == m.loans[g].resources.drop_last(),
        end_one(m, g, fault, picks).resources.dom() == m.resources.dom(),
        forall|x: ResourceId| #[trigger]
            m.resources.contains_key(x) ==> end_one(m, g, fault, picks).resources[x].kind
                == m.resources[x].kind,
{
    let post = end_one(m, g, fault, picks);
    let l = m.loans[g];
    let r = l.resources.last();
    let f = m.fragments[(g, r)];
    assert(loan_valid(m, g));
    assert(m.fragments.contains_key((g, r)));
    assert(fragment_valid(m, (g, r)));
    let rec = m.resources[r];
    assert(record_valid(m, r));
    assert forall|x: ResourceId| #[trigger] post.resources.contains_key(x) implies record_valid(
        post,
        x,
    ) by {
        assert(record_valid(m, x));
        lemma_parts_remove(m.fragments, (g, r), x);
        if x == r {
            if f.access != Access::Rearrange {
                let parts = content_parts(m.fragments, r);
                assert(parts.contains_key((g, r)));
                lemma_combine_remove(parts, (g, r));
                lemma_without(f.element, combine(parts.remove((g, r))));
                match rec.lent {
                    Element::Frac(s, v) => {
                        assert(f.element is Frac);
                    },
                    _ => {},
                }
                assert forall|h: Generation| #[trigger]
                    post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                        == Access::Rearrange implies post.resources[x].deciding == Some(h) by {
                    assert(m.fragments.contains_key((h, x)));
                }
            } else {
                assert(content_parts(m.fragments, r).remove((g, r)) =~= content_parts(
                    m.fragments,
                    r,
                ));
                assert forall|h: Generation| #[trigger]
                    post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                        == Access::Rearrange implies post.resources[x].deciding == Some(h) by {
                    assert(m.fragments.contains_key((h, x)));
                }
            }
        } else {
            assert(content_parts(m.fragments, x).remove((g, r)) =~= content_parts(m.fragments, x));
            assert forall|h: Generation| #[trigger]
                post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                    == Access::Rearrange implies post.resources[x].deciding == Some(h) by {
                assert(m.fragments.contains_key((h, x)));
            }
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
        if k.0 == g {
            let j = choose|j: int| 0 <= j < l.resources.len() && l.resources[j] == k.1;
            assert(j != l.resources.len() - 1);
            assert(post.loans[g].resources[j] == k.1);
        }
    }
    assert forall|h: Generation| #[trigger] post.loans.contains_key(h) implies loan_valid(
        post,
        h,
    ) by {
        assert(loan_valid(m, h));
        if h == g {
            let l2 = post.loans[g];
            assert forall|i: int| 0 <= i < l2.resources.len() implies post.fragments.contains_key(
                (g, #[trigger] l2.resources[i]),
            ) by {
                assert(l2.resources[i] == l.resources[i]);
                assert(m.fragments.contains_key((g, l.resources[i])));
            }
            assert forall|i: int|
                0 <= i < l2.resources.len() && post.resources[#[trigger] l2.resources[i]].kind
                    == Kind::MountPoint implies l2.mount == Some(l2.resources[i]) by {
                assert(l2.resources[i] == l.resources[i]);
            }
            if l2.mount is Some {
                let j = choose|j: int| 0 <= j < l.resources.len() && l.resources[j] == l.mount->Some_0;
                assert(j != l.resources.len() - 1);
                assert(l2.resources[j] == l.mount->Some_0);
            }
        }
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
        lemma_draws_same(m.resources, post.resources, q);
    }
}

/// Every fragment of loan `g` returns, one at a time.
pub proof fn lemma_end_all(m: Model, g: Generation, fault: bool, picks: Map<ResourceId, ResourceId>)
    requires
        inv(m),
        m.loans.contains_key(g),
    ensures
        inv(end_all(m, g, fault, picks)),
        end_all(m, g, fault, picks).loans.contains_key(g),
        end_all(m, g, fault, picks).loans[g].resources.len() == 0,
        end_all(m, g, fault, picks).resources.dom() == m.resources.dom(),
        forall|x: ResourceId| #[trigger]
            m.resources.contains_key(x) ==> end_all(m, g, fault, picks).resources[x].kind
                == m.resources[x].kind,
    decreases m.loans[g].resources.len(),
{
    if m.loans[g].resources.len() != 0 {
        lemma_end_one(m, g, fault, picks);
        lemma_end_all(end_one(m, g, fault, picks), g, fault, picks);
    }
}

/// A loan that holds nothing any more is forgotten without breaking validity.
pub proof fn lemma_close(m: Model, g: Generation)
    requires
        inv(m),
        m.loans.contains_key(g),
        m.loans[g].resources.len() == 0,
    ensures
        inv(close(m, g)),
{
    let post = close(m, g);
    assert forall|r: ResourceId| #[trigger] post.resources.contains_key(r) implies record_valid(
        post,
        r,
    ) by {
        assert(record_valid(m, r));
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        post.fragments.contains_key(k) implies fragment_valid(post, k) by {
        assert(fragment_valid(m, k));
    }
    assert forall|h: Generation| #[trigger] post.loans.contains_key(h) implies loan_valid(
        post,
        h,
    ) by {
        assert(loan_valid(m, h));
    }
    assert forall|q: QuotaId| #[trigger] post.quotas.contains_key(q) implies quota_valid(
        post,
        q,
    ) by {
        assert(quota_valid(m, q));
    }
}

/// Settling a mount point after a loan ends keeps validity.
pub proof fn lemma_settle(m: Model, mount: Option<ResourceId>, expire: bool)
    requires
        inv(m),
        mount is Some ==> m.resources.contains_key(mount->Some_0) && m.resources[mount->Some_0].kind
            == Kind::MountPoint,
    ensures
        inv(settle(m, mount, expire)),
{
    if let Some(p) = mount {
        let rec = m.resources[p];
        if (rec.faulty || expire) && rec.lent == Element::<Content>::Unit {
            lemma_unmount(m, p);
        } else {
            let post = settle(m, mount, expire);
            assert(record_valid(m, p));
            lemma_mount_point(m, p, post);
        }
    }
}

/// Ending a loan keeps validity.
pub proof fn lemma_ended(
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
        inv(ended(m, g, fault, picks, expire)),
{
    assert(loan_valid(m, g));
    lemma_end_all(m, g, fault, picks);
    let e = end_all(m, g, fault, picks);
    lemma_close(e, g);
    lemma_settle(close(e, g), m.loans[g].mount, expire);
}

// ---------------------------------------------------------------------------
// What a transition changes
// ---------------------------------------------------------------------------

/// Returning every fragment of loan `g` changes exactly the records of the resources it held
/// (each by [`end_record`]) and removes exactly its fragments; nothing else.
pub proof fn lemma_end_all_effect(
    m: Model,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
)
    requires
        inv(m),
        m.loans.contains_key(g),
    ensures
        ({
            let e = end_all(m, g, fault, picks);
            &&& e.resources.dom() == m.resources.dom()
            &&& forall|r: ResourceId| #[trigger]
                m.resources.contains_key(r) ==> e.resources[r] == if m.fragments.contains_key(
                    (g, r),
                ) {
                    end_record(m.resources[r], m.fragments[(g, r)], fault, picks)
                } else {
                    m.resources[r]
                }
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                e.fragments.contains_key(k) <==> (m.fragments.contains_key(k) && k.0 != g)
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                e.fragments.contains_key(k) ==> e.fragments[k] == m.fragments[k]
            &&& e.loans.dom() == m.loans.dom()
            &&& forall|h: Generation| #[trigger]
                m.loans.contains_key(h) && h != g ==> e.loans[h] == m.loans[h]
            &&& e.loans[g].resources.len() == 0
            &&& e.quotas == m.quotas
            &&& e.covered == m.covered
            &&& e.next == m.next
        }),
    decreases m.loans[g].resources.len(),
{
    if m.loans[g].resources.len() != 0 {
        let m2 = end_one(m, g, fault, picks);
        let l = m.loans[g];
        let last = l.resources.last();
        assert(loan_valid(m, g));
        assert(m.fragments.contains_key((g, last)));
        lemma_end_one(m, g, fault, picks);
        lemma_end_all_effect(m2, g, fault, picks);
        assert(m2.resources.dom() =~= m.resources.dom());
        assert(m2.loans.dom() =~= m.loans.dom());
    }
}

/// Lending changes no resource's content, assignment, kind or quota, keeps every fragment and every
/// other loan, and adds only fragments of loan `g`.
pub proof fn lemma_lend_items_frame(
    m: Model,
    g: Generation,
    share: u64,
    items: Seq<(ResourceId, Access)>,
)
    requires
        m.loans.contains_key(g),
        forall|i: int| 0 <= i < items.len() ==> m.resources.contains_key((#[trigger] items[i]).0),
    ensures
        ({
            let e = lend_items(m, g, share, items);
            &&& e.resources.dom() == m.resources.dom()
            &&& forall|r: ResourceId| #[trigger]
                m.resources.contains_key(r) ==> e.resources[r].content == m.resources[r].content
                    && e.resources[r].assignment == m.resources[r].assignment
                    && e.resources[r].kind == m.resources[r].kind
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                m.fragments.contains_key(k) ==> e.fragments.contains_key(k)
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                e.fragments.contains_key(k) ==> m.fragments.contains_key(k) || k.0 == g
            &&& e.loans.dom() == m.loans.dom()
            &&& forall|h: Generation| #[trigger]
                m.loans.contains_key(h) && h != g ==> e.loans[h] == m.loans[h]
            &&& e.quotas == m.quotas
            &&& e.covered == m.covered
            &&& e.next == m.next
        }),
    decreases items.len(),
{
    if items.len() > 0 {
        let prefix = items.drop_last();
        assert forall|i: int| 0 <= i < prefix.len() implies m.resources.contains_key(
            (#[trigger] prefix[i]).0,
        ) by {
            assert(prefix[i] == items[i]);
        }
        lemma_lend_items_frame(m, g, share, prefix);
        let mid = lend_items(m, g, share, prefix);
        assert(items.last() == items[items.len() - 1]);
        let e = lend_items(m, g, share, items);
        assert(e.resources.dom() =~= m.resources.dom());
        assert(e.loans.dom() =~= m.loans.dom());
    }
}

/// Lending an accepted loan keeps validity: each fragment is lent from the state its predecessors
/// left, in which its resource is still lendable.
pub proof fn lemma_lend_prefix(
    pre: Model,
    holder: Holder,
    term: Term,
    share: u64,
    items: Seq<(ResourceId, Access)>,
    i: int,
)
    requires
        inv(pre),
        can_lend(pre, share, items),
        0 <= i <= items.len(),
    ensures
        ({
            let g = pre.next;
            let cur = lend_items(open(pre, holder, term), g, share, items.take(i));
            &&& inv(cur)
            &&& cur.resources.dom() == pre.resources.dom()
            &&& cur.loans.contains_key(g)
            &&& cur.loans[g].resources == item_resources(items.take(i))
            &&& (cur.loans[g].mount is None <==> mount_items(pre, items.take(i)) == 0)
            &&& forall|j: int|
                i <= j < items.len() ==> cur.resources[(#[trigger] items[j]).0]
                    == pre.resources[items[j].0]
        }),
    decreases i,
{
    let g = pre.next;
    let m1 = open(pre, holder, term);
    if i == 0 {
        lemma_open(pre, holder, term);
        assert(items.take(0) =~= Seq::<(ResourceId, Access)>::empty());
        assert(item_resources(items.take(0)) =~= Seq::<ResourceId>::empty());
    } else {
        lemma_lend_prefix(pre, holder, term, share, items, i - 1);
        let prev = lend_items(m1, g, share, items.take(i - 1));
        let r = items[i - 1].0;
        let a = items[i - 1].1;
        let before = item_resources(items.take(i - 1));
        assert(items.take(i).drop_last() =~= items.take(i - 1));
        assert(items.take(i).last() == items[i - 1]);
        assert(item_resources(items.take(i)) =~= before.push(r));
        assert(lendable(pre, r, a, share));
        assert(lendable(prev, r, a, share));
        assert(item_resources(items)[i - 1] == r);
        if prev.loans[g].resources.contains(r) {
            let k = choose|k: int| 0 <= k < before.len() && before[k] == r;
            assert(item_resources(items)[k] == r);
        }
        if prev.resources[r].kind == Kind::MountPoint {
            lemma_mount_items_prefix(pre, items, i);
        }
        lemma_lend_one(prev, g, share, r, a);
        let cur = lend_items(m1, g, share, items.take(i));
        assert(cur == lend_one(prev, g, share, r, a));
        assert(cur.resources.dom() =~= pre.resources.dom());
        assert forall|j: int| i <= j < items.len() implies cur.resources[(#[trigger] items[j]).0]
            == pre.resources[items[j].0] by {
            assert(item_resources(items)[j] == items[j].0);
        }
    }
}

/// Lending an accepted loan keeps validity.
pub proof fn lemma_lend(
    pre: Model,
    holder: Holder,
    term: Term,
    share: u64,
    items: Seq<(ResourceId, Access)>,
)
    requires
        inv(pre),
        can_lend(pre, share, items),
    ensures
        inv(lend(pre, holder, term, share, items)),
{
    lemma_lend_prefix(pre, holder, term, share, items, items.len() as int);
    assert(items.take(items.len() as int) =~= items);
}

} // verus!
