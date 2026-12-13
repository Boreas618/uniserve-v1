//! The ledger's specification: its state, its invariant, and every transition as a closed form
//! over the state.
//!
//! The state follows Atmosphere's flat permission layout: one map from resource to its
//! authoritative record (the core's `●a`, Definition 2) and one map of fragments (`◯b`), each
//! fragment named by the generation of the loan that lent it and the resource it is of. The
//! invariant ([`inv`]) is validity: for every resource, the combination of every fragment lent out
//! of it ([`content_parts`], [`crate::ledger::algebra::big_op`]) is included in its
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

/// The name of a resource on the ledger.
pub type ResourceId = u64;

/// The name of a quota on the ledger.
pub type QuotaId = u64;

/// The generation of a loan: a number the ledger gives each loan once and never again, so an
/// ended loan's name is recognisable as such forever.
pub type Generation = u64;

/// What a fragment lets its holder do with its resource (§4.3): read it, write it, or decide who
/// holds it next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionMode {
    /// A share: reading.
    Share,
    /// The whole: writing, freeing and reusing.
    Whole,
    /// The right to rearrange the resource's assignment, lent to a decision.
    Assign,
}

/// How long a loan lasts, and so how it may end (Definition 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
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

/// What a resource is (Definition 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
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

/// The value of a resource's authoritative element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// Nothing readable: fresh, or written by a borrower that ended without returning. Only a
    /// rewrite (a new loan of the whole), a recompute (the same) or a free is accepted.
    Undefined,
    /// Written by a borrower that returned normally, not yet committed.
    Written,
    /// Readable content, named by what determines it (for a mount point, the implementation).
    Named(u64),
}

/// The authoritative record of one resource (the core's `●a` and what is lent out of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceEntry {
    pub kind: ResourceKind,
    /// The quota the resource was drawn from.
    pub quota: QuotaId,
    /// The units drawn from the quota for it.
    pub amount: u64,
    /// The authoritative element: `Excl(c)` while whole, `Frac(WHOLE, Named(n))` while published.
    pub content: Carrier<Value>,
    /// The combination of every share or whole lent out of `content`.
    pub lent: Carrier<Value>,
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
pub struct Permission {
    pub resource: ResourceId,
    pub access: PermissionMode,
    /// `Excl(c)` for the whole, `Frac(q, Named(n))` for a share, the unit for the right to
    /// rearrange (whose exclusivity is recorded in [`ResourceEntry::deciding`]).
    pub element: Carrier<Value>,
    pub term: Lifetime,
    pub holder: Holder,
    pub generation: Generation,
}

/// A quota: the units its resources may draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quota {
    pub limit: u64,
    pub drawn: u64,
}

/// A loan in the specification: its holder and term, and the resources of its fragments in the
/// order they were lent.
pub ghost struct LeaseView {
    pub holder: Holder,
    pub term: Lifetime,
    pub resources: Seq<ResourceId>,
    /// The mount point the loan holds a share of: it is a decision (or the mount) at it.
    pub mount: Option<ResourceId>,
}

/// The state of the ledger.
#[verifier::ext_equal]
pub ghost struct View {
    pub resources: Map<ResourceId, ResourceEntry>,
    pub fragments: Map<(Generation, ResourceId), Permission>,
    pub loans: Map<Generation, LeaseView>,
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
pub open spec fn value_of<V>(e: Carrier<V>) -> V {
    match e {
        Carrier::Excl(v) => v,
        Carrier::Frac(_, v) => v,
        Carrier::Ag(v) => v,
        _ => arbitrary(),
    }
}

/// `held` lets its holder do what `needed` asks: the whole includes a share.
pub open spec fn permits(held: PermissionMode, needed: PermissionMode) -> bool {
    held == needed || (held == PermissionMode::Whole && needed == PermissionMode::Share)
}

/// The elements of every share or whole lent out of resource `r`.
pub open spec fn content_parts(
    fragments: Map<(Generation, ResourceId), Permission>,
    r: ResourceId,
) -> Map<(Generation, ResourceId), Carrier<Value>> {
    Map::new(
        fragments.dom().filter(
            |k: (Generation, ResourceId)|
                fragments[k].resource == r && fragments[k].access != PermissionMode::Assign,
        ),
        |k: (Generation, ResourceId)| fragments[k].element,
    )
}

/// What every resource drawn from quota `q` holds of it: the share `amount` of its units.
pub open spec fn draws(resources: Map<ResourceId, ResourceEntry>, q: QuotaId) -> Map<ResourceId, Carrier<()>> {
    Map::new(
        resources.dom().filter(|r: ResourceId| resources[r].quota == q),
        |r: ResourceId| Carrier::Frac(resources[r].amount, ()),
    )
}

/// The combination of draws totalling `drawn` units.
pub open spec fn drawn_element(drawn: u64) -> Carrier<()> {
    if drawn == 0 {
        Carrier::Unit
    } else {
        Carrier::Frac(drawn, ())
    }
}

/// Resource `r`'s record is valid against the fragments lent out of it.
pub open spec fn record_valid(m: View, r: ResourceId) -> bool {
    let rec = m.resources[r];
    &&& authoritative(rec.content)
    &&& (rec.content is Frac ==> value_of(rec.content) is Named)
    &&& included(rec.lent, rec.content)
    &&& rec.lent == big_op(content_parts(m.fragments, r))
    &&& (rec.deciding is Some ==> m.fragments.contains_key((rec.deciding->Some_0, r))
        && m.fragments[(rec.deciding->Some_0, r)].access == PermissionMode::Assign)
    &&& forall|g: Generation| #[trigger]
        m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access == PermissionMode::Assign
            ==> rec.deciding == Some(g)
    &&& m.quotas.contains_key(rec.quota)
    &&& rec.amount > 0
    &&& (rec.kind == ResourceKind::MountPoint ==> forall|i: u64|
        i < rec.depth ==> #[trigger] m.covered.contains_key((r, i)))
    &&& (rec.kind != ResourceKind::MountPoint ==> rec.depth == 0 && !rec.faulty)
}

/// The fragment named `k` is a fragment of a live loan and of a live resource, with the element
/// its access requires.
pub open spec fn fragment_valid(m: View, k: (Generation, ResourceId)) -> bool {
    let f = m.fragments[k];
    &&& f.generation == k.0
    &&& f.resource == k.1
    &&& m.resources.contains_key(k.1)
    &&& m.loans.contains_key(k.0)
    &&& m.loans[k.0].resources.contains(k.1)
    &&& f.holder == m.loans[k.0].holder
    &&& f.term == m.loans[k.0].term
    &&& match f.access {
        PermissionMode::Whole => f.element is Excl,
        PermissionMode::Share => f.element is Frac && f.element->Frac_0 > 0,
        PermissionMode::Assign => f.element == Carrier::<Value>::Unit,
    }
    &&& (m.resources[k.1].kind == ResourceKind::MountPoint ==> f.access == PermissionMode::Share)
}

/// Loan `g` names exactly its fragments, and its mount point when it holds a share of one.
pub open spec fn loan_valid(m: View, g: Generation) -> bool {
    let l = m.loans[g];
    &&& g < m.next
    &&& l.resources.no_duplicates()
    &&& forall|i: int|
        0 <= i < l.resources.len() ==> m.fragments.contains_key((g, #[trigger] l.resources[i]))
    &&& (l.mount is Some ==> l.resources.contains(l.mount->Some_0) && m.resources.contains_key(
        l.mount->Some_0,
    ) && m.resources[l.mount->Some_0].kind == ResourceKind::MountPoint)
    &&& forall|i: int|
        0 <= i < l.resources.len() && m.resources[#[trigger] l.resources[i]].kind
            == ResourceKind::MountPoint ==> l.mount == Some(l.resources[i])
}

/// The resources drawn from quota `q` combine to its drawn units, within its limit (Rule 1).
pub open spec fn quota_valid(m: View, q: QuotaId) -> bool {
    &&& big_op(draws(m.resources, q)) == drawn_element(m.quotas[q].drawn)
    &&& m.quotas[q].drawn <= m.quotas[q].limit
}

/// The ledger's invariant: validity of every resource, fragment, loan and quota.
pub open spec fn inv(m: View) -> bool {
    &&& forall|r: ResourceId| #[trigger] m.resources.contains_key(r) ==> record_valid(m, r)
    &&& forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) ==> fragment_valid(m, k)
    &&& forall|g: Generation| #[trigger] m.loans.contains_key(g) ==> loan_valid(m, g)
    &&& forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) ==> quota_valid(m, q)
    &&& forall|k: (ResourceId, u64)| #[trigger]
        m.covered.contains_key(k) ==> m.resources.contains_key(k.0) && m.resources[k.0].kind
            == ResourceKind::MountPoint && k.1 < m.resources[k.0].depth
}

/// The ledger before anything is drawn: the given quotas, nothing drawn from them.
pub open spec fn initial(quotas: Map<QuotaId, Quota>) -> View {
    View {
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
    fragments: Map<(Generation, ResourceId), Permission>,
    k: (Generation, ResourceId),
    f: Permission,
    r: ResourceId,
)
    requires
        !fragments.contains_key(k),
    ensures
        content_parts(fragments.insert(k, f), r) == if f.resource == r && f.access
            != PermissionMode::Assign {
            content_parts(fragments, r).insert(k, f.element)
        } else {
            content_parts(fragments, r)
        },
{
    if f.resource == r && f.access != PermissionMode::Assign {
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
    fragments: Map<(Generation, ResourceId), Permission>,
    k: (Generation, ResourceId),
    r: ResourceId,
)
    ensures
        content_parts(fragments.remove(k), r) == content_parts(fragments, r).remove(k),
{
    assert(content_parts(fragments.remove(k), r) =~= content_parts(fragments, r).remove(k));
}

/// No fragment is lent out of a resource whose record lends nothing and decides nothing.
pub proof fn lemma_nothing_lent(m: View, r: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(r),
        m.resources[r].lent == Carrier::<Value>::Unit,
        m.resources[r].deciding is None,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger]
            m.fragments.contains_key(k) ==> m.fragments[k].resource != r,
{
    assert(record_valid(m, r));
    let parts = content_parts(m.fragments, r);
    assert forall|k: (Generation, ResourceId)| parts.contains_key(k) implies parts[k]
        != Carrier::<Value>::Unit by {
        assert(fragment_valid(m, k));
    }
    lemma_combine_nothing(parts);
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) implies m.fragments[k].resource != r by {
        assert(fragment_valid(m, k));
        if m.fragments[k].resource == r {
            if m.fragments[k].access == PermissionMode::Assign {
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
    a: Map<ResourceId, ResourceEntry>,
    b: Map<ResourceId, ResourceEntry>,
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
pub open spec fn fresh(kind: ResourceKind, quota: QuotaId, amount: u64) -> ResourceEntry {
    ResourceEntry {
        kind,
        quota,
        amount,
        content: Carrier::Excl(Value::Undefined),
        lent: Carrier::Unit,
        assignment: None,
        deciding: None,
        depth: 0,
        faulty: false,
    }
}

pub open spec fn can_draw(m: View, quota: QuotaId, resource: ResourceId, amount: u64) -> bool {
    &&& m.quotas.contains_key(quota)
    &&& !m.resources.contains_key(resource)
    &&& amount > 0
    &&& m.quotas[quota].drawn + amount <= m.quotas[quota].limit
}

/// Creates `resource` by drawing `amount` units from `quota`.
pub open spec fn draw(
    m: View,
    quota: QuotaId,
    resource: ResourceId,
    kind: ResourceKind,
    amount: u64,
) -> View {
    View {
        resources: m.resources.insert(resource, fresh(kind, quota, amount)),
        quotas: m.quotas.insert(
            quota,
            Quota { drawn: (m.quotas[quota].drawn + amount) as u64, ..m.quotas[quota] },
        ),
        ..m
    }
}

pub proof fn lemma_draw(m: View, quota: QuotaId, resource: ResourceId, kind: ResourceKind, amount: u64)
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
            lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
            assert forall|g: Generation| #[trigger]
                post.fragments.contains_key((g, r)) implies post.fragments[(g, r)].access
                != PermissionMode::Assign by {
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
                Carrier::Frac(amount, ()),
            ));
            lemma_combine_insert(draws(m.resources, q), resource, Carrier::Frac(amount, ()));
        } else {
            assert(draws(post.resources, q) =~= draws(m.resources, q));
        }
    }
}

/// A resource is freed only from the whole at the core: nothing lent, no decision over it, not
/// published, nothing covered.
pub open spec fn can_free(m: View, resource: ResourceId) -> bool {
    &&& m.resources.contains_key(resource)
    &&& m.resources[resource].lent == Carrier::<Value>::Unit
    &&& m.resources[resource].deciding is None
    &&& m.resources[resource].content is Excl
    &&& m.resources[resource].depth == 0
}

/// Destroys `resource`, returning its units to its quota.
pub open spec fn free(m: View, resource: ResourceId) -> View {
    let rec = m.resources[resource];
    View {
        resources: m.resources.remove(resource),
        quotas: m.quotas.insert(
            rec.quota,
            Quota { drawn: (m.quotas[rec.quota].drawn - rec.amount) as u64, ..m.quotas[rec.quota] },
        ),
        ..m
    }
}

pub proof fn lemma_free(m: View, resource: ResourceId)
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
    lemma_without(Carrier::Frac(rec.amount, ()), big_op(d.remove(resource)));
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
pub open spec fn set_content(m: View, r: ResourceId, content: Carrier<Value>) -> View {
    View {
        resources: m.resources.insert(r, ResourceEntry { content, ..m.resources[r] }),
        ..m
    }
}

/// Commit: private writes become readable content named `name`. The core holds the whole, and the
/// content was written by a borrower that returned normally.
pub open spec fn can_commit(m: View, r: ResourceId) -> bool {
    &&& m.resources.contains_key(r)
    &&& m.resources[r].kind != ResourceKind::MountPoint
    &&& m.resources[r].lent == Carrier::<Value>::Unit
    &&& m.resources[r].content == Carrier::Excl(Value::Written)
}

/// Publish: the whole becomes every share of its named content.
pub open spec fn can_publish(m: View, r: ResourceId) -> bool {
    &&& m.resources.contains_key(r)
    &&& m.resources[r].kind != ResourceKind::MountPoint
    &&& m.resources[r].lent == Carrier::<Value>::Unit
    &&& m.resources[r].content is Excl
    &&& value_of(m.resources[r].content) is Named
}

/// Reclaim: every share has returned, so the core recovers the whole.
pub open spec fn can_reclaim(m: View, r: ResourceId) -> bool {
    &&& m.resources.contains_key(r)
    &&& m.resources[r].kind != ResourceKind::MountPoint
    &&& m.resources[r].content is Frac
    &&& m.resources[r].lent == Carrier::<Value>::Unit
}

/// The content of a whole the core holds changes: commit, publish, reclaim, mount, unmount.
pub proof fn lemma_set_content(m: View, r: ResourceId, content: Carrier<Value>)
    requires
        inv(m),
        m.resources.contains_key(r),
        m.resources[r].lent == Carrier::<Value>::Unit,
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
pub open spec fn can_mount(m: View, p: ResourceId) -> bool {
    &&& m.resources.contains_key(p)
    &&& m.resources[p].kind == ResourceKind::MountPoint
    &&& m.resources[p].lent == Carrier::<Value>::Unit
    &&& m.resources[p].depth < u64::MAX
}

/// Mounts `implementation` at `p`, covering the implementation mounted there, if any.
pub open spec fn mount(m: View, p: ResourceId, implementation: u64) -> View {
    let rec = m.resources[p];
    let covers = rec.content is Frac;
    View {
        resources: m.resources.insert(
            p,
            ResourceEntry {
                content: Carrier::Frac(WHOLE, Value::Named(implementation)),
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
pub open spec fn can_unmount(m: View, p: ResourceId) -> bool {
    &&& m.resources.contains_key(p)
    &&& m.resources[p].kind == ResourceKind::MountPoint
    &&& m.resources[p].lent == Carrier::<Value>::Unit
    &&& m.resources[p].content is Frac
}

/// Unmounts the implementation at `p`, revealing the one it covered (or leaving `p` empty).
pub open spec fn unmount(m: View, p: ResourceId) -> View {
    let rec = m.resources[p];
    if rec.depth > 0 {
        let below = (rec.depth - 1) as u64;
        View {
            resources: m.resources.insert(
                p,
                ResourceEntry {
                    content: Carrier::Frac(WHOLE, Value::Named(m.covered[(p, below)])),
                    depth: below,
                    faulty: false,
                    ..rec
                },
            ),
            covered: m.covered.remove((p, below)),
            ..m
        }
    } else {
        View {
            resources: m.resources.insert(
                p,
                ResourceEntry { content: Carrier::Excl(Value::Undefined), faulty: false, ..rec },
            ),
            ..m
        }
    }
}

/// Mounting and unmounting change only the mount point's own record and covered stack.
pub proof fn lemma_mount_point(m: View, p: ResourceId, post: View)
    requires
        inv(m),
        m.resources.contains_key(p),
        m.resources[p].kind == ResourceKind::MountPoint,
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
            &&& included(b.lent, b.content)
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
        if x != p && m.resources[x].kind == ResourceKind::MountPoint {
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
    assert forall|k: (ResourceId, u64)| #[trigger] post.covered.contains_key(k) implies post.resources.contains_key(k.0) && post.resources[k.0].kind == ResourceKind::MountPoint && k.1 < post.resources[k.0].depth by {
        if k.0 != p {
            assert(m.covered.contains_key(k));
        }
    }
}

pub proof fn lemma_mount(m: View, p: ResourceId, implementation: u64)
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

pub proof fn lemma_unmount(m: View, p: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(p),
        m.resources[p].kind == ResourceKind::MountPoint,
        m.resources[p].lent == Carrier::<Value>::Unit,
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
pub open spec fn lendable(m: View, r: ResourceId, access: PermissionMode, share: u64) -> bool {
    m.resources.contains_key(r) && record_lendable(m.resources[r], access, share)
}

/// [`lendable`] for the record of the resource.
pub open spec fn record_lendable(rec: ResourceEntry, access: PermissionMode, share: u64) -> bool {
    match access {
        PermissionMode::Whole => {
            &&& rec.kind != ResourceKind::MountPoint
            &&& rec.lent == Carrier::<Value>::Unit
            &&& rec.content is Excl
        },
        PermissionMode::Share => {
            &&& share > 0
            &&& rec.content is Frac
            &&& !rec.faulty
            &&& match rec.lent {
                Carrier::Unit => true,
                Carrier::Frac(s, _) => s + share <= WHOLE,
                _ => false,
            }
        },
        PermissionMode::Assign => {
            &&& rec.kind != ResourceKind::MountPoint
            &&& rec.deciding is None
        },
    }
}

/// The element a fragment lent with `access` holds out of the authoritative `content`.
pub open spec fn lent_element(content: Carrier<Value>, access: PermissionMode, share: u64) -> Carrier<
    Value,
> {
    match access {
        PermissionMode::Whole => content,
        PermissionMode::Share => Carrier::Frac(share, value_of(content)),
        PermissionMode::Assign => Carrier::Unit,
    }
}

/// The record of a resource after lending a fragment of it to loan `g`.
pub open spec fn lend_record(rec: ResourceEntry, access: PermissionMode, share: u64, g: Generation) -> ResourceEntry {
    match access {
        PermissionMode::Assign => ResourceEntry { deciding: Some(g), ..rec },
        _ => ResourceEntry {
            lent: Carrier::op(lent_element(rec.content, access, share), rec.lent),
            ..rec
        },
    }
}

/// Opens loan `next` with no fragment yet.
pub open spec fn open(m: View, holder: Holder, term: Lifetime) -> View {
    View {
        loans: m.loans.insert(
            m.next,
            LeaseView { holder, term, resources: Seq::empty(), mount: None },
        ),
        next: (m.next + 1) as Generation,
        ..m
    }
}

/// Lends one fragment of `r` to the open loan `g`.
pub open spec fn lend_one(m: View, g: Generation, share: u64, r: ResourceId, access: PermissionMode) -> View {
    let rec = m.resources[r];
    let l = m.loans[g];
    View {
        resources: m.resources.insert(r, lend_record(rec, access, share, g)),
        fragments: m.fragments.insert(
            (g, r),
            Permission {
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
            LeaseView {
                resources: l.resources.push(r),
                mount: if rec.kind == ResourceKind::MountPoint {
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
    m: View,
    g: Generation,
    share: u64,
    items: Seq<(ResourceId, PermissionMode)>,
) -> View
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
pub open spec fn item_resources(items: Seq<(ResourceId, PermissionMode)>) -> Seq<ResourceId> {
    items.map_values(|x: (ResourceId, PermissionMode)| x.0)
}

/// The number of items of mount points.
pub open spec fn mount_items(m: View, items: Seq<(ResourceId, PermissionMode)>) -> nat
    decreases items.len(),
{
    if items.len() == 0 {
        0
    } else {
        mount_items(m, items.drop_last()) + if m.resources[items.last().0].kind
            == ResourceKind::MountPoint {
            1nat
        } else {
            0nat
        }
    }
}

/// The ledger lends `items` as one loan: at least one, of distinct resources, at most one of a
/// mount point, each lendable, and a generation is left to name it.
pub open spec fn can_lend(m: View, share: u64, items: Seq<(ResourceId, PermissionMode)>) -> bool {
    &&& m.next < u64::MAX
    &&& items.len() > 0
    &&& item_resources(items).no_duplicates()
    &&& mount_items(m, items) <= 1
    &&& forall|i: int| 0 <= i < items.len() ==> lendable(m, (#[trigger] items[i]).0, items[i].1, share)
}

/// A prefix of a loan's items has no more mount points than all of them.
pub proof fn lemma_mount_items_prefix(m: View, items: Seq<(ResourceId, PermissionMode)>, i: int)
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
    m: View,
    holder: Holder,
    term: Lifetime,
    share: u64,
    items: Seq<(ResourceId, PermissionMode)>,
) -> View {
    lend_items(open(m, holder, term), m.next, share, items)
}

pub proof fn lemma_open(m: View, holder: Holder, term: Lifetime)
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
pub proof fn lemma_lend_one(m: View, g: Generation, share: u64, r: ResourceId, access: PermissionMode)
    requires
        inv(m),
        m.loans.contains_key(g),
        lendable(m, r, access, share),
        !m.loans[g].resources.contains(r),
        m.resources[r].kind == ResourceKind::MountPoint ==> m.loans[g].mount is None,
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
            if access != PermissionMode::Assign {
                lemma_combine_insert(content_parts(m.fragments, r), (g, r), elem);
                if access == PermissionMode::Share {
                    match rec.lent {
                        Carrier::Frac(s, v) => {
                            assert(v == value_of(rec.content));
                        },
                        _ => {},
                    }
                }
            } else {
                assert forall|h: Generation| #[trigger]
                    post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                        == PermissionMode::Assign implies post.resources[x].deciding == Some(h) by {
                    if h != g {
                        assert(m.fragments.contains_key((h, x)));
                    }
                }
            }
        } else {
            assert forall|h: Generation| #[trigger]
                post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                    == PermissionMode::Assign implies post.resources[x].deciding == Some(h) by {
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
                    == ResourceKind::MountPoint implies l2.mount == Some(l2.resources[i]) by {
                if i < l.resources.len() {
                    assert(l2.resources[i] == l.resources[i]);
                }
            }
            if l2.mount is Some {
                if rec.kind != ResourceKind::MountPoint {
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
pub open spec fn valid_picks(m: View, g: Generation, picks: Seq<(ResourceId, ResourceId)>) -> bool {
    &&& picks.map_values(|p: (ResourceId, ResourceId)| p.0).no_duplicates()
    &&& forall|i: int|
        0 <= i < picks.len() ==> {
            &&& m.fragments.contains_key((g, (#[trigger] picks[i]).0))
            &&& m.fragments[(g, picks[i].0)].access == PermissionMode::Assign
            &&& m.fragments.contains_key((g, picks[i].1))
        }
}

/// The record of a resource after its fragment `f` of an ending loan returns: a whole returned
/// normally leaves its content written, one whose borrower ended without returning leaves it
/// undefined; a share returns its units; the right to rearrange returns with the picked
/// assignment, if any.
pub open spec fn end_record(
    rec: ResourceEntry,
    f: Permission,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
) -> ResourceEntry {
    match f.access {
        PermissionMode::Whole => ResourceEntry {
            lent: frame(rec.lent, f.element),
            content: Carrier::Excl(
                if fault {
                    Value::Undefined
                } else {
                    Value::Written
                },
            ),
            ..rec
        },
        PermissionMode::Share => ResourceEntry { lent: frame(rec.lent, f.element), ..rec },
        PermissionMode::Assign => ResourceEntry {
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
    m: View,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
) -> View {
    let l = m.loans[g];
    let r = l.resources.last();
    let f = m.fragments[(g, r)];
    View {
        resources: m.resources.insert(r, end_record(m.resources[r], f, fault, picks)),
        fragments: m.fragments.remove((g, r)),
        loans: m.loans.insert(
            g,
            LeaseView {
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
    m: View,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
) -> View
    decreases m.loans[g].resources.len(),
{
    if m.loans[g].resources.len() == 0 {
        m
    } else {
        end_all(end_one(m, g, fault, picks), g, fault, picks)
    }
}

/// Forgets loan `g` once it holds nothing: its generation never names a loan again.
pub open spec fn close(m: View, g: Generation) -> View {
    View { loans: m.loans.remove(g), ..m }
}

/// After a loan that held a share of mount point `mount` ends: if a decision at it expired the
/// mount point is faulty, and a faulty mount point falls back to the implementation it covered as
/// soon as it is whole (the second new transition).
pub open spec fn revert(m: View, mount: Option<ResourceId>, expire: bool) -> View {
    match mount {
        None => m,
        Some(p) => {
            let rec = m.resources[p];
            let faulty = rec.faulty || expire;
            if faulty && rec.lent == Carrier::<Value>::Unit {
                unmount(m, p)
            } else {
                View { resources: m.resources.insert(p, ResourceEntry { faulty, ..rec }), ..m }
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
    m: View,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
) -> View {
    revert(close(end_all(m, g, fault, picks), g), m.loans[g].mount, expire)
}

/// Returning one fragment is a frame-preserving update: the fragment's element rejoins the core's
/// part, and a whole may come back rewritten (written, or undefined after a fault).
pub proof fn lemma_end_one(m: View, g: Generation, fault: bool, picks: Map<ResourceId, ResourceId>)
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
            if f.access != PermissionMode::Assign {
                let parts = content_parts(m.fragments, r);
                assert(parts.contains_key((g, r)));
                lemma_combine_remove(parts, (g, r));
                lemma_without(f.element, big_op(parts.remove((g, r))));
                match rec.lent {
                    Carrier::Frac(s, v) => {
                        assert(f.element is Frac);
                    },
                    _ => {},
                }
                assert forall|h: Generation| #[trigger]
                    post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                        == PermissionMode::Assign implies post.resources[x].deciding == Some(h) by {
                    assert(m.fragments.contains_key((h, x)));
                }
            } else {
                assert(content_parts(m.fragments, r).remove((g, r)) =~= content_parts(
                    m.fragments,
                    r,
                ));
                assert forall|h: Generation| #[trigger]
                    post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                        == PermissionMode::Assign implies post.resources[x].deciding == Some(h) by {
                    assert(m.fragments.contains_key((h, x)));
                }
            }
        } else {
            assert(content_parts(m.fragments, x).remove((g, r)) =~= content_parts(m.fragments, x));
            assert forall|h: Generation| #[trigger]
                post.fragments.contains_key((h, x)) && post.fragments[(h, x)].access
                    == PermissionMode::Assign implies post.resources[x].deciding == Some(h) by {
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
                    == ResourceKind::MountPoint implies l2.mount == Some(l2.resources[i]) by {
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
pub proof fn lemma_end_all(m: View, g: Generation, fault: bool, picks: Map<ResourceId, ResourceId>)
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
pub proof fn lemma_close(m: View, g: Generation)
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
pub proof fn lemma_settle(m: View, mount: Option<ResourceId>, expire: bool)
    requires
        inv(m),
        mount is Some ==> m.resources.contains_key(mount->Some_0) && m.resources[mount->Some_0].kind
            == ResourceKind::MountPoint,
    ensures
        inv(revert(m, mount, expire)),
{
    if let Some(p) = mount {
        let rec = m.resources[p];
        if (rec.faulty || expire) && rec.lent == Carrier::<Value>::Unit {
            lemma_unmount(m, p);
        } else {
            let post = revert(m, mount, expire);
            assert(record_valid(m, p));
            lemma_mount_point(m, p, post);
        }
    }
}

/// Ending a loan keeps validity.
pub proof fn lemma_ended(
    m: View,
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
    m: View,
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
    m: View,
    g: Generation,
    share: u64,
    items: Seq<(ResourceId, PermissionMode)>,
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
    pre: View,
    holder: Holder,
    term: Lifetime,
    share: u64,
    items: Seq<(ResourceId, PermissionMode)>,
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
        assert(items.take(0) =~= Seq::<(ResourceId, PermissionMode)>::empty());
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
        if prev.resources[r].kind == ResourceKind::MountPoint {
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
    pre: View,
    holder: Holder,
    term: Lifetime,
    share: u64,
    items: Seq<(ResourceId, PermissionMode)>,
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

// ---------------------------------------------------------------------------
// Predicates and step relation over the model (TLA+'s `Next`)
// ---------------------------------------------------------------------------

/// The implementation a mount point's record names, if one is mounted.
pub open spec fn implementation_of(rec: ResourceEntry) -> Option<u64> {
    if rec.content is Frac && value_of(rec.content) is Named {
        Some(value_of(rec.content)->Named_0)
    } else {
        None
    }
}

/// Ending loan `g` makes its mount point fall back.
pub open spec fn falls_back(
    m: View,
    g: Generation,
    fault: bool,
    picks: Map<ResourceId, ResourceId>,
    expire: bool,
) -> bool {
    let mid = close(end_all(m, g, fault, picks), g);
    match m.loans[g].mount {
        None => false,
        Some(p) => (mid.resources[p].faulty || expire) && mid.resources[p].lent
            == Carrier::<Value>::Unit,
    }
}

/// The holder may act with `access` on `resource` through loan `g`.
pub open spec fn allowed(
    m: View,
    holder: Holder,
    g: Generation,
    resource: ResourceId,
    access: PermissionMode,
) -> bool {
    &&& m.fragments.contains_key((g, resource))
    &&& m.fragments[(g, resource)].holder == holder
    &&& permits(m.fragments[(g, resource)].access, access)
}

/// Evidence fits the term it ends: an exit status ends a loan to a local backend process; a
/// completed revocation ends a loan to a backend or to a remote host.
pub open spec fn evidence_fits(status: Option<i32>, term: Lifetime) -> bool {
    match status {
        Some(_) => term == Lifetime::Completion,
        None => term == Lifetime::Completion || term == Lifetime::CrossHost,
    }
}

/// A specification-level transition label of the permission ledger.
pub ghost enum Step {
    Draw { quota: QuotaId, resource: ResourceId, kind: ResourceKind, amount: u64 },
    Free { resource: ResourceId },
    Lend { holder: Holder, term: Lifetime, share: u64, items: Seq<(ResourceId, PermissionMode)> },
    Commit { resource: ResourceId, name: u64 },
    Publish { resource: ResourceId },
    Reclaim { resource: ResourceId },
    Mount { point: ResourceId, implementation: u64 },
    Unmount { point: ResourceId },
    Act { holder: Holder, generation: Generation, resource: ResourceId, access: PermissionMode },
    Return { generation: Generation },
    Assign { generation: Generation, picks: Seq<(ResourceId, ResourceId)> },
    End { generation: Generation, status: Option<i32> },
    Expire { generation: Generation },
    TimedOut { generation: Generation },
}

/// Whether the ledger accepts `s` in state `m`.
pub open spec fn accepted(m: View, s: Step) -> bool {
    match s {
        Step::Draw { quota, resource, amount, .. } => can_draw(m, quota, resource, amount),
        Step::Free { resource } => can_free(m, resource),
        Step::Lend { share, items, .. } => can_lend(m, share, items),
        Step::Commit { resource, .. } => can_commit(m, resource),
        Step::Publish { resource } => can_publish(m, resource),
        Step::Reclaim { resource } => can_reclaim(m, resource),
        Step::Mount { point, .. } => can_mount(m, point),
        Step::Unmount { point } => can_unmount(m, point),
        Step::Act { holder, generation, resource, access } => {
            allowed(m, holder, generation, resource, access)
        },
        Step::Return { generation } => m.loans.contains_key(generation),
        Step::Assign { generation, picks } => {
            m.loans.contains_key(generation) && m.loans[generation].term == Lifetime::Call
                && valid_picks(m, generation, picks)
        },
        Step::End { generation, status } => {
            m.loans.contains_key(generation) && evidence_fits(status, m.loans[generation].term)
        },
        Step::Expire { generation } => {
            m.loans.contains_key(generation) && m.loans[generation].term == Lifetime::Call
        },
        Step::TimedOut { generation } => {
            m.loans.contains_key(generation) && (m.loans[generation].term == Lifetime::Completion
                || m.loans[generation].term == Lifetime::CrossHost)
        },
    }
}

/// The labelled step relation on the model: an accepted step performs its transition; a refused
/// step leaves the state unchanged.
pub open spec fn step(m: View, n: View, s: Step) -> bool {
    if !accepted(m, s) {
        n == m
    } else {
        match s {
            Step::Draw { quota, resource, kind, amount } => {
                n == draw(m, quota, resource, kind, amount)
            },
            Step::Free { resource } => n == free(m, resource),
            Step::Lend { holder, term, share, items } => {
                n == lend(m, holder, term, share, items)
            },
            Step::Commit { resource, name } => {
                n == set_content(m, resource, Carrier::Excl(Value::Named(name)))
            },
            Step::Publish { resource } => {
                n == set_content(
                    m,
                    resource,
                    Carrier::Frac(WHOLE, value_of(m.resources[resource].content)),
                )
            },
            Step::Reclaim { resource } => {
                n == set_content(
                    m,
                    resource,
                    Carrier::Excl(value_of(m.resources[resource].content)),
                )
            },
            Step::Mount { point, implementation } => n == mount(m, point, implementation),
            Step::Unmount { point } => n == unmount(m, point),
            Step::Act { .. } => n == m,
            Step::Return { generation } => {
                n == ended(m, generation, false, Map::empty(), false)
            },
            Step::Assign { generation, picks } => {
                n == ended(m, generation, false, pick_map(picks), false)
            },
            Step::End { generation, .. } => {
                n == ended(m, generation, true, Map::empty(), false)
            },
            Step::Expire { generation } => {
                n == ended(m, generation, true, Map::empty(), true)
            },
            Step::TimedOut { .. } => n == m,
        }
    }
}

/// The ledger's next-state relation on its model (TLA+'s `Next`): the transition of an accepted
/// step (draw, free, lend, commit, publish, reclaim, mount, unmount, return, rearrange, end,
/// expire), or a stuttering step (an action, a timeout, or a refusal).
pub open spec fn next(m: View, n: View) -> bool {
    ||| n == m
    ||| exists|q: QuotaId, r: ResourceId, k: ResourceKind, a: u64|
        can_draw(m, q, r, a) && n == draw(m, q, r, k, a)
    ||| exists|r: ResourceId| can_free(m, r) && n == free(m, r)
    ||| exists|h: Holder, t: Lifetime, s: u64, items: Seq<(ResourceId, PermissionMode)>|
        can_lend(m, s, items) && n == lend(m, h, t, s, items)
    ||| exists|r: ResourceId, name: u64|
        can_commit(m, r) && n == set_content(m, r, Carrier::Excl(Value::Named(name)))
    ||| exists|r: ResourceId|
        can_publish(m, r) && n == set_content(
            m,
            r,
            Carrier::Frac(WHOLE, value_of(m.resources[r].content)),
        )
    ||| exists|r: ResourceId|
        can_reclaim(m, r) && n == set_content(
            m,
            r,
            Carrier::Excl(value_of(m.resources[r].content)),
        )
    ||| exists|p: ResourceId, i: u64| can_mount(m, p) && n == mount(m, p, i)
    ||| exists|p: ResourceId| can_unmount(m, p) && n == unmount(m, p)
    ||| exists|g: Generation|
        m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false)
    ||| exists|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
        m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && valid_picks(m, g, picks) && n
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
        m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && n == ended(
            m,
            g,
            true,
            Map::empty(),
            true,
        )
}

/// `n` is reachable from `m` by a finite sequence of the ledger's steps ([`next`]).
pub open spec fn reachable(m: View, n: View) -> bool {
    exists|run: Seq<View>|
        {
            &&& run.len() > 0
            &&& run[0] == m
            &&& run.last() == n
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        }
}

/// No share or whole of `r` is lent out in `m` except shares of the loan `ending` (the core holds
/// the whole of `r`'s content once that loan's fragments have returned).
pub open spec fn is_final(m: View, r: ResourceId, ending: Option<Generation>) -> bool {
    forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) && k.1 == r && m.fragments[k].access != PermissionMode::Assign
            ==> ending == Some(k.0) && m.fragments[k].access == PermissionMode::Share
}

/// Nothing of `r`'s content is lent out when its record lends nothing.
pub proof fn lemma_no_content_lent(m: View, r: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(r),
        m.resources[r].lent == Carrier::<Value>::Unit,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger]
            m.fragments.contains_key(k) && k.1 == r ==> m.fragments[k].access == PermissionMode::Assign,
{
    assert(record_valid(m, r));
    let parts = content_parts(m.fragments, r);
    assert forall|k: (Generation, ResourceId)| parts.contains_key(k) implies parts[k]
        != Carrier::<Value>::Unit by {
        assert(fragment_valid(m, k));
    }
    lemma_combine_nothing(parts);
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) && k.1 == r implies m.fragments[k].access
        == PermissionMode::Assign by {
        assert(fragment_valid(m, k));
        if m.fragments[k].access != PermissionMode::Assign {
            assert(parts.contains_key(k));
        }
    }
}

/// A mount point is lent only as shares, so one whose record lends nothing has no fragment out.
pub proof fn lemma_mount_point_whole(m: View, p: ResourceId)
    requires
        inv(m),
        m.resources.contains_key(p),
        m.resources[p].kind == ResourceKind::MountPoint,
        m.resources[p].lent == Carrier::<Value>::Unit,
    ensures
        forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != p,
{
    lemma_no_content_lent(m, p);
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) implies k.1
        != p by {
        assert(fragment_valid(m, k));
        if k.1 == p {
            assert(m.fragments[k].access == PermissionMode::Assign);
        }
    }
}

/// Ending loan `g` removes exactly its fragments and forgets it; a resource's content changes only
/// if `g` held its whole, or if it is the mount point `g` held a share of and falls back once the
/// core holds it whole; an assignment changes only if `g` held the right to rearrange it and the
/// answer picked it.
pub proof fn lemma_ended_effect(
    m: View,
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
                    == PermissionMode::Whole) || (m.resources[r].kind == ResourceKind::MountPoint && is_final(
                    m,
                    r,
                    Some(g),
                ) && forall|k: (Generation, ResourceId)| #[trigger]
                    n.fragments.contains_key(k) ==> k.1 != r)
            &&& forall|r: ResourceId| #[trigger]
                m.resources.contains_key(r) && n.resources[r].assignment
                    != m.resources[r].assignment ==> m.fragments.contains_key((g, r))
                    && m.fragments[(g, r)].access == PermissionMode::Assign && picks.contains_key(r)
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
        m.resources.contains_key(r) && mid.resources[r].content != m.resources[r].content implies m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access == PermissionMode::Whole by {
        if m.fragments.contains_key((g, r)) {
            assert(fragment_valid(m, (g, r)));
        }
    }
    match mount {
        None => {},
        Some(p) => {
            let rec = mid.resources[p];
            if (rec.faulty || expire) && rec.lent == Carrier::<Value>::Unit {
                lemma_mount_point_whole(mid, p);
                assert forall|k: (Generation, ResourceId)| #[trigger]
                    m.fragments.contains_key(k) && k.1 == p && m.fragments[k].access
                        != PermissionMode::Assign implies Some(g) == Some(k.0) && m.fragments[k].access
                    == PermissionMode::Share by {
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

/// Every labelled step is a step of [`next`].
pub proof fn lemma_step_next(m: View, n: View, s: Step)
    requires
        step(m, n, s),
    ensures
        next(m, n),
{
    if accepted(m, s) {
        match s {
            Step::Draw { quota, resource, kind, amount } => {
                assert(can_draw(m, quota, resource, amount) && n == draw(m, quota, resource, kind, amount));
            },
            Step::Free { resource } => {
                assert(can_free(m, resource) && n == free(m, resource));
            },
            Step::Lend { holder, term, share, items } => {
                assert(can_lend(m, share, items) && n == lend(m, holder, term, share, items));
            },
            Step::Commit { resource, name } => {
                assert(can_commit(m, resource) && n == set_content(
                    m,
                    resource,
                    Carrier::Excl(Value::Named(name)),
                ));
            },
            Step::Publish { resource } => {},
            Step::Reclaim { resource } => {},
            Step::Mount { point, implementation } => {
                assert(can_mount(m, point) && n == mount(m, point, implementation));
            },
            Step::Unmount { point } => {},
            Step::Act { .. } => {},
            Step::Return { generation } => {
                assert(m.loans.contains_key(generation) && n == ended(
                    m,
                    generation,
                    false,
                    Map::empty(),
                    false,
                ));
            },
            Step::Assign { generation, picks } => {
                assert(m.loans.contains_key(generation) && m.loans[generation].term == Lifetime::Call
                    && valid_picks(m, generation, picks) && n == ended(
                    m,
                    generation,
                    false,
                    pick_map(picks),
                    false,
                ));
            },
            Step::End { generation, status } => {
                assert(m.loans.contains_key(generation) && evidence_fits(
                    status,
                    m.loans[generation].term,
                ) && n == ended(m, generation, true, Map::empty(), false));
            },
            Step::Expire { generation } => {
                assert(m.loans.contains_key(generation) && m.loans[generation].term == Lifetime::Call
                    && n == ended(m, generation, true, Map::empty(), true));
            },
            Step::TimedOut { .. } => {},
        }
    }
}

/// Every step of [`next`] corresponds to a labelled [`Step`].
pub proof fn lemma_next_has_step(m: View, n: View)
    requires
        next(m, n),
    ensures
        exists|s: Step| #[trigger] step(m, n, s),
{
    if n == m {
        let s = Step::Act {
            holder: Holder::Core,
            generation: 0,
            resource: 0,
            access: PermissionMode::Share,
        };
        assert(step(m, n, s));
    } else if exists|q: QuotaId, r: ResourceId, k: ResourceKind, a: u64|
        can_draw(m, q, r, a) && n == draw(m, q, r, k, a) {
        let (q, r, k, a) = choose|q: QuotaId, r: ResourceId, k: ResourceKind, a: u64|
            can_draw(m, q, r, a) && n == draw(m, q, r, k, a);
        let s = Step::Draw { quota: q, resource: r, kind: k, amount: a };
        assert(step(m, n, s));
    } else if exists|r: ResourceId| can_free(m, r) && n == free(m, r) {
        let r = choose|r: ResourceId| can_free(m, r) && n == free(m, r);
        let s = Step::Free { resource: r };
        assert(step(m, n, s));
    } else if exists|h: Holder, t: Lifetime, sh: u64, items: Seq<(ResourceId, PermissionMode)>|
        can_lend(m, sh, items) && n == lend(m, h, t, sh, items) {
        let (h, t, sh, items) = choose|
            h: Holder,
            t: Lifetime,
            sh: u64,
            items: Seq<(ResourceId, PermissionMode)>,
        | can_lend(m, sh, items) && n == lend(m, h, t, sh, items);
        let s = Step::Lend { holder: h, term: t, share: sh, items };
        assert(step(m, n, s));
    } else if exists|r: ResourceId, name: u64|
        can_commit(m, r) && n == set_content(m, r, Carrier::Excl(Value::Named(name))) {
        let (r, name) = choose|r: ResourceId, name: u64|
            can_commit(m, r) && n == set_content(m, r, Carrier::Excl(Value::Named(name)));
        let s = Step::Commit { resource: r, name };
        assert(step(m, n, s));
    } else if exists|r: ResourceId|
        can_publish(m, r) && n == set_content(
            m,
            r,
            Carrier::Frac(WHOLE, value_of(m.resources[r].content)),
        ) {
        let r = choose|r: ResourceId|
            can_publish(m, r) && n == set_content(
                m,
                r,
                Carrier::Frac(WHOLE, value_of(m.resources[r].content)),
            );
        let s = Step::Publish { resource: r };
        assert(step(m, n, s));
    } else if exists|r: ResourceId|
        can_reclaim(m, r) && n == set_content(
            m,
            r,
            Carrier::Excl(value_of(m.resources[r].content)),
        ) {
        let r = choose|r: ResourceId|
            can_reclaim(m, r) && n == set_content(
                m,
                r,
                Carrier::Excl(value_of(m.resources[r].content)),
            );
        let s = Step::Reclaim { resource: r };
        assert(step(m, n, s));
    } else if exists|p: ResourceId, i: u64| can_mount(m, p) && n == mount(m, p, i) {
        let (p, i) = choose|p: ResourceId, i: u64| can_mount(m, p) && n == mount(m, p, i);
        let s = Step::Mount { point: p, implementation: i };
        assert(step(m, n, s));
    } else if exists|p: ResourceId| can_unmount(m, p) && n == unmount(m, p) {
        let p = choose|p: ResourceId| can_unmount(m, p) && n == unmount(m, p);
        let s = Step::Unmount { point: p };
        assert(step(m, n, s));
    } else if exists|g: Generation|
        m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false) {
        let g = choose|g: Generation|
            m.loans.contains_key(g) && n == ended(m, g, false, Map::empty(), false);
        let s = Step::Return { generation: g };
        assert(step(m, n, s));
    } else if exists|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
        m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && valid_picks(m, g, picks) && n
            == ended(m, g, false, pick_map(picks), false) {
        let (g, picks) = choose|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
            m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && valid_picks(m, g, picks)
                && n == ended(m, g, false, pick_map(picks), false);
        let s = Step::Assign { generation: g, picks };
        assert(step(m, n, s));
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
        let s = Step::End { generation: g, status };
        assert(step(m, n, s));
    } else {
        let g = choose|g: Generation|
            m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && n == ended(
                m,
                g,
                true,
                Map::empty(),
                true,
            );
        let s = Step::Expire { generation: g };
        assert(step(m, n, s));
    }
}

/// A step the ledger accepts keeps its invariant, creates no loan but the next one, and never
/// gives a generation back.
pub proof fn lemma_next(m: View, n: View)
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
    } else if exists|q: QuotaId, r: ResourceId, k: ResourceKind, a: u64|
        can_draw(m, q, r, a) && n == draw(m, q, r, k, a) {
        let (q, r, k, a) = choose|q: QuotaId, r: ResourceId, k: ResourceKind, a: u64|
            can_draw(m, q, r, a) && n == draw(m, q, r, k, a);
        lemma_draw(m, q, r, k, a);
    } else if exists|r: ResourceId| can_free(m, r) && n == free(m, r) {
        let r = choose|r: ResourceId| can_free(m, r) && n == free(m, r);
        lemma_free(m, r);
    } else if exists|h: Holder, t: Lifetime, s: u64, items: Seq<(ResourceId, PermissionMode)>|
        can_lend(m, s, items) && n == lend(m, h, t, s, items) {
        let (h, t, s, items) = choose|
            h: Holder,
            t: Lifetime,
            s: u64,
            items: Seq<(ResourceId, PermissionMode)>,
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
        can_commit(m, r) && n == set_content(m, r, Carrier::Excl(Value::Named(name))) {
        let (r, name) = choose|r: ResourceId, name: u64|
            can_commit(m, r) && n == set_content(m, r, Carrier::Excl(Value::Named(name)));
        lemma_set_content(m, r, Carrier::Excl(Value::Named(name)));
    } else if exists|r: ResourceId|
        can_publish(m, r) && n == set_content(
            m,
            r,
            Carrier::Frac(WHOLE, value_of(m.resources[r].content)),
        ) {
        let r = choose|r: ResourceId|
            can_publish(m, r) && n == set_content(
                m,
                r,
                Carrier::Frac(WHOLE, value_of(m.resources[r].content)),
            );
        lemma_set_content(m, r, Carrier::Frac(WHOLE, value_of(m.resources[r].content)));
    } else if exists|r: ResourceId|
        can_reclaim(m, r) && n == set_content(
            m,
            r,
            Carrier::Excl(value_of(m.resources[r].content)),
        ) {
        let r = choose|r: ResourceId|
            can_reclaim(m, r) && n == set_content(
                m,
                r,
                Carrier::Excl(value_of(m.resources[r].content)),
            );
        assert(record_valid(m, r));
        lemma_set_content(m, r, Carrier::Excl(value_of(m.resources[r].content)));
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
        lemma_ended_effect(m, g, false, Map::empty(), false);
    } else if exists|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
        m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && valid_picks(m, g, picks) && n
            == ended(m, g, false, pick_map(picks), false) {
        let (g, picks) = choose|g: Generation, picks: Seq<(ResourceId, ResourceId)>|
            m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && valid_picks(m, g, picks)
                && n == ended(m, g, false, pick_map(picks), false);
        lemma_ended(m, g, false, pick_map(picks), false);
        lemma_ended_effect(m, g, false, pick_map(picks), false);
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
        lemma_ended_effect(m, g, true, Map::empty(), false);
    } else {
        let g = choose|g: Generation|
            m.loans.contains_key(g) && m.loans[g].term == Lifetime::Call && n == ended(
                m,
                g,
                true,
                Map::empty(),
                true,
            );
        lemma_ended(m, g, true, Map::empty(), true);
        lemma_ended_effect(m, g, true, Map::empty(), true);
    }
}

/// An accepted Draw is a step.
pub proof fn lemma_next_draw(m: View, q: QuotaId, r: ResourceId, k: ResourceKind, a: u64)
    requires
        can_draw(m, q, r, a),
    ensures
        next(m, draw(m, q, r, k, a)),
{
}

/// An accepted Free is a step.
pub proof fn lemma_next_free(m: View, r: ResourceId)
    requires
        can_free(m, r),
    ensures
        next(m, free(m, r)),
{
}

/// An accepted Lend is a step.
pub proof fn lemma_next_lend(
    m: View,
    h: Holder,
    t: Lifetime,
    s: u64,
    items: Seq<(ResourceId, PermissionMode)>,
)
    requires
        can_lend(m, s, items),
    ensures
        next(m, lend(m, h, t, s, items)),
{
}

/// An accepted Commit is a step.
pub proof fn lemma_next_commit(m: View, r: ResourceId, name: u64)
    requires
        can_commit(m, r),
    ensures
        next(m, set_content(m, r, Carrier::Excl(Value::Named(name)))),
{
}

/// An accepted Publish is a step.
pub proof fn lemma_next_publish(m: View, r: ResourceId)
    requires
        can_publish(m, r),
    ensures
        next(m, set_content(m, r, Carrier::Frac(WHOLE, value_of(m.resources[r].content)))),
{
}

/// An accepted Reclaim is a step.
pub proof fn lemma_next_reclaim(m: View, r: ResourceId)
    requires
        can_reclaim(m, r),
    ensures
        next(m, set_content(m, r, Carrier::Excl(value_of(m.resources[r].content)))),
{
}

/// An accepted Mount is a step.
pub proof fn lemma_next_mount(m: View, p: ResourceId, i: u64)
    requires
        can_mount(m, p),
    ensures
        next(m, mount(m, p, i)),
{
}

/// An accepted Unmount is a step.
pub proof fn lemma_next_unmount(m: View, p: ResourceId)
    requires
        can_unmount(m, p),
    ensures
        next(m, unmount(m, p)),
{
}

/// A Return is a step.
pub proof fn lemma_next_return(m: View, g: Generation)
    requires
        m.loans.contains_key(g),
    ensures
        next(m, ended(m, g, false, Map::empty(), false)),
{
}

/// An Expire of a call loan is a step.
pub proof fn lemma_next_expire(m: View, g: Generation)
    requires
        m.loans.contains_key(g),
        m.loans[g].term == Lifetime::Call,
    ensures
        next(m, ended(m, g, true, Map::empty(), true)),
{
}

/// A model follows itself.
pub proof fn lemma_reachable_refl(m: View)
    ensures
        reachable(m, m),
{
    let run = seq![m];
    assert(run.last() == m);
}

/// One accepted step is a sequence of steps.
pub proof fn lemma_reachable_next(m: View, n: View)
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
pub proof fn lemma_reachable_trans(a: View, b: View, c: View)
    requires
        reachable(a, b),
        reachable(b, c),
    ensures
        reachable(a, c),
{
    let r1 = choose|run: Seq<View>|
        {
            &&& run.len() > 0
            &&& run[0] == a
            &&& run.last() == b
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        };
    let r2 = choose|run: Seq<View>|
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

proof fn lemma_reachable_along(run: Seq<View>, i: int)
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
pub proof fn lemma_reachable(m: View, n: View)
    requires
        inv(m),
        reachable(m, n),
    ensures
        inv(n),
        n.next >= m.next,
        forall|g: Generation| #[trigger] n.loans.contains_key(g) ==> m.loans.contains_key(g) || m.next
            <= g,
{
    let run = choose|run: Seq<View>|
        {
            &&& run.len() > 0
            &&& run[0] == m
            &&& run.last() == n
            &&& forall|i: int| 0 <= i < run.len() - 1 ==> #[trigger] next(run[i], run[i + 1])
        };
    lemma_reachable_along(run, run.len() - 1);
}

} // verus!
