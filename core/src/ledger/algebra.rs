//! The resource algebra of the ledger (`specs/ownership.md` §4.2, Definition 2).
//!
//! Following Iris, ownership is a partial commutative monoid whose elements combine, with a
//! validity predicate on the combinations. [`Element`] has three kinds of element besides the unit
//! and the invalid result:
//!
//! - `Excl(v)` is the whole of a resource with value `v`; two never combine validly.
//! - `Frac(q, v)` is the share `q / WHOLE` of agreed content `v` (`0 < q <= WHOLE`, so the share
//!   lies in `(0, 1]`); shares combine by adding `q`, validly only while the total stays within the
//!   whole and the contents agree. A share is the fraction `q` of `Ag(v)`: it is how published
//!   content is held, and collecting every share recovers the whole.
//! - `Ag(v)` is agreed, immutable content; two combine validly exactly when their values are equal,
//!   and an element combined with itself is itself (it is duplicable).
//!
//! `Element` implements Verus's `ResourceAlgebra` and `PCM` interfaces, so the laws (associativity,
//! commutativity, validity closed under inclusion, the unit) are checked by Verus, and inclusion
//! (`incl`, `a ≼ b`) and frame-preserving update (`frame_preserving_update`, Definition 3) are
//! vstd's own definitions.
//!
//! [`combine`] folds the elements of a finite map with the monoid's operation in any order; the
//! ledger's invariant is stated with it: the combination of every fragment of a resource is
//! included in the authoritative element the core holds for it (Definition 2).

use vstd::prelude::*;
use vstd::resource::algebra::ResourceAlgebra;
use vstd::resource::pcm::PCM;
#[cfg(verus_keep_ghost)]
use vstd::resource::relations::{frame_preserving_update, incl};

verus! {

/// The denominator of every share: `Frac(q, v)` is the share `q / WHOLE` of `v`, and
/// `Frac(WHOLE, v)` is every share of it.
pub const WHOLE: u64 = 0xffff_ffff_ffff_ffff;

// NAME-PENDING: Element
/// An element of the ledger's resource algebra (Definition 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element<V> {
    /// Nothing: the unit of the composition.
    Unit,
    /// The whole of a resource with value `v`.
    Excl(V),
    /// The share `q / WHOLE` of the agreed content `v`.
    Frac(u64, V),
    /// Agreed, immutable content `v`.
    Ag(V),
    /// The result of a composition that is not valid.
    Invalid,
}

impl<V> ResourceAlgebra for Element<V> {
    open spec fn valid(self) -> bool {
        match self {
            Element::Invalid => false,
            Element::Frac(q, _) => q > 0,
            _ => true,
        }
    }

    open spec fn op(a: Self, b: Self) -> Self {
        match (a, b) {
            (Element::Unit, _) => b,
            (_, Element::Unit) => a,
            (Element::Frac(p, v), Element::Frac(q, w)) => {
                if p > 0 && q > 0 && v == w && p + q <= WHOLE {
                    Element::Frac((p + q) as u64, v)
                } else {
                    Element::Invalid
                }
            },
            (Element::Ag(v), Element::Ag(w)) => {
                if v == w {
                    a
                } else {
                    Element::Invalid
                }
            },
            _ => Element::Invalid,
        }
    }

    proof fn associative(a: Self, b: Self, c: Self) {
    }

    proof fn commutative(a: Self, b: Self) {
    }

    proof fn valid_op(a: Self, b: Self) {
    }
}

impl<V> PCM for Element<V> {
    open spec fn unit() -> Self {
        Element::Unit
    }

    proof fn op_unit(self) {
    }

    proof fn unit_valid() {
    }
}

/// The two elements the core holds as a resource's authoritative element: `Excl(v)` while the
/// resource is whole and `Frac(WHOLE, v)` while it is published as shares of agreed content.
pub open spec fn authoritative<V>(a: Element<V>) -> bool {
    match a {
        Element::Excl(_) => true,
        Element::Frac(q, _) => q == WHOLE,
        _ => false,
    }
}

// NAME-PENDING: fits
/// What the fragments lent out of the authoritative element `a` may combine to: nothing, its
/// whole, or shares of its content.
///
/// For an authoritative `a`, this is exactly inclusion in `a` ([`lemma_fits_included`]).
pub open spec fn fits<V>(lent: Element<V>, a: Element<V>) -> bool {
    match lent {
        Element::Unit => true,
        Element::Excl(v) => a == Element::Excl(v),
        Element::Frac(s, v) => s > 0 && a == Element::<V>::Frac(WHOLE, v),
        _ => false,
    }
}

// NAME-PENDING: without
/// The combination `l` of every fragment with the fragment `e` taken out of it.
///
/// It is the frame that remains when a holder of `e` returns it: `rest == without(e · rest, e)`
/// for every valid `e · rest` ([`lemma_without`]).
pub open spec fn without<V>(l: Element<V>, e: Element<V>) -> Element<V> {
    match (l, e) {
        (_, Element::Unit) => l,
        (Element::Frac(s, v), Element::Frac(q, _)) => {
            if s <= q {
                Element::Unit
            } else {
                Element::Frac((s - q) as u64, v)
            }
        },
        _ => Element::Unit,
    }
}

/// For an authoritative element, [`fits`] is inclusion (`a ≼ b` of Definition 2), and an
/// authoritative element is valid.
pub proof fn lemma_fits_included<V>(lent: Element<V>, a: Element<V>)
    requires
        authoritative(a),
    ensures
        a.valid(),
        fits(lent, a) <==> incl(lent, a),
{
    if fits(lent, a) {
        match lent {
            Element::Unit => {
                assert(Element::op(lent, a) == a);
            },
            Element::Excl(v) => {
                assert(Element::op(lent, Element::Unit) == a);
            },
            Element::Frac(s, v) => {
                if s == WHOLE {
                    assert(Element::op(lent, Element::Unit) == a);
                } else {
                    let rest = Element::Frac((WHOLE - s) as u64, v);
                    assert(Element::op(lent, rest) == a);
                }
            },
            _ => {},
        }
    }
    if incl(lent, a) {
        let c = choose|c: Element<V>| Element::op(lent, c) == a;
        assert(Element::op(lent, c) == a);
    }
}

/// Removing a returned fragment `e` from the valid combination `e · rest` leaves `rest`.
pub proof fn lemma_without<V>(e: Element<V>, rest: Element<V>)
    requires
        Element::op(e, rest).valid(),
        e is Excl || e is Frac,
    ensures
        rest == without(Element::op(e, rest), e),
{
}

/// The combination of a valid element with something else is the unit only when both are.
pub proof fn lemma_op_unit_parts<V>(a: Element<V>, b: Element<V>)
    requires
        Element::op(a, b) == Element::<V>::Unit,
    ensures
        a == Element::<V>::Unit,
        b == Element::<V>::Unit,
{
}

// ---------------------------------------------------------------------------
// Frame-preserving updates (Definition 3)
// ---------------------------------------------------------------------------

/// A holder of `Excl` may rewrite the value: `Excl(v) ⇝ Excl(w)`.
pub proof fn lemma_rewrite<V>(v: V, w: V)
    ensures
        frame_preserving_update(Element::Excl(v), Element::Excl(w)),
{
}

/// Publishing replaces the whole by every share of its content: `Excl(v) ⇝ Frac(WHOLE, v)`.
pub proof fn lemma_publish<V>(v: V)
    ensures
        frame_preserving_update(Element::Excl(v), Element::<V>::Frac(WHOLE, v)),
{
}

/// Collecting every share recovers the whole: `Frac(WHOLE, v) ⇝ Excl(v)`.
pub proof fn lemma_reclaim<V>(v: V)
    ensures
        frame_preserving_update(Element::<V>::Frac(WHOLE, v), Element::Excl(v)),
{
}

/// Every share can become agreed content that no one recovers: `Frac(WHOLE, v) ⇝ Ag(v)`.
pub proof fn lemma_agree<V>(v: V)
    ensures
        frame_preserving_update(Element::<V>::Frac(WHOLE, v), Element::Ag(v)),
        Element::op(Element::Ag(v), Element::Ag(v)) == Element::Ag(v),
{
}

/// A holder of less than every share may not rewrite the content (Rule 2): some frame that
/// composes with `Frac(q, v)` does not compose with `Frac(q, w)`.
pub proof fn lemma_share_is_read_only<V>(q: u64, v: V, w: V)
    requires
        0 < q < WHOLE,
        v != w,
    ensures
        !frame_preserving_update(Element::Frac(q, v), Element::Frac(q, w)),
{
    let frame = Element::Frac((WHOLE - q) as u64, v);
    assert(Element::op(Element::Frac(q, v), frame).valid());
    assert(!Element::op(Element::Frac(q, w), frame).valid());
}

/// A holder of the whole excludes every other holder: `Excl(v)` composes validly only with the
/// unit.
pub proof fn lemma_whole_is_exclusive<V>(v: V, b: Element<V>)
    requires
        b != Element::<V>::Unit,
    ensures
        !Element::op(Element::Excl(v), b).valid(),
{
}

/// Shares of the same content split and join by their numerators.
pub proof fn lemma_shares_add<V>(p: u64, q: u64, v: V)
    requires
        p > 0,
        q > 0,
        p + q <= WHOLE,
    ensures
        Element::op(Element::Frac(p, v), Element::Frac(q, v)) == Element::<V>::Frac(
            (p + q) as u64,
            v,
        ),
{
}

/// The frame rule of the algebra: two frame-preserving updates of the parts of a composition
/// are a frame-preserving update of the composition.
pub proof fn lemma_frame<P: PCM>(a: P, a2: P, b: P, b2: P)
    requires
        frame_preserving_update(a, a2),
        frame_preserving_update(b, b2),
    ensures
        frame_preserving_update(P::op(a, b), P::op(a2, b2)),
{
    assert forall|c: P| #![trigger P::op(P::op(a, b), c), P::op(P::op(a2, b2), c)]
        P::op(P::op(a, b), c).valid() implies P::op(P::op(a2, b2), c).valid() by {
        P::associative(a, b, c);
        assert(P::op(a, P::op(b, c)).valid());
        assert(P::op(a2, P::op(b, c)).valid());
        P::associative(a2, b, c);
        P::commutative(a2, b);
        P::associative(b, a2, c);
        assert(P::op(b, P::op(a2, c)).valid());
        assert(P::op(b2, P::op(a2, c)).valid());
        P::associative(b2, a2, c);
        P::commutative(b2, a2);
        P::associative(a2, b2, c);
    }
}

// ---------------------------------------------------------------------------
// Combining every element of a finite map
// ---------------------------------------------------------------------------

// NAME-PENDING: combine
/// The combination of every element of `parts`, folded with the monoid's operation.
///
/// The fold picks its next key with `choose`; because the operation is associative and
/// commutative the result does not depend on the order ([`lemma_combine_remove`]).
pub open spec fn combine<K, P: PCM>(parts: Map<K, P>) -> P
    decreases parts.len(),
{
    if parts.len() == 0 {
        P::unit()
    } else {
        let k = parts.dom().choose();
        P::op(parts[k], combine(parts.remove(k)))
    }
}

/// Any element of `parts` can be taken out of the combination first.
pub proof fn lemma_combine_remove<K, P: PCM>(parts: Map<K, P>, k: K)
    requires
        parts.contains_key(k),
    ensures
        combine(parts) == P::op(parts[k], combine(parts.remove(k))),
    decreases parts.len(),
{
    let c = parts.dom().choose();
    if c != k {
        lemma_combine_remove(parts.remove(c), k);
        lemma_combine_remove(parts.remove(k), c);
        assert(parts.remove(c).remove(k) =~= parts.remove(k).remove(c));
        let rest = combine(parts.remove(c).remove(k));
        P::associative(parts[c], parts[k], rest);
        P::commutative(parts[c], parts[k]);
        P::associative(parts[k], parts[c], rest);
    }
}

/// Adding a fresh element composes it with the combination.
pub proof fn lemma_combine_insert<K, P: PCM>(parts: Map<K, P>, k: K, p: P)
    requires
        !parts.contains_key(k),
    ensures
        combine(parts.insert(k, p)) == P::op(p, combine(parts)),
{
    lemma_combine_remove(parts.insert(k, p), k);
    assert(parts.insert(k, p).remove(k) =~= parts);
}

/// Nothing combines to the unit.
pub proof fn lemma_combine_empty<K, P: PCM>()
    ensures
        combine(Map::<K, P>::empty()) == P::unit(),
{
}

/// The combination of two disjoint maps is the composition of their combinations: holders of
/// disjoint fragments compose (the frame rule over fragments).
pub proof fn lemma_combine_union<K, P: PCM>(a: Map<K, P>, b: Map<K, P>)
    requires
        forall|k: K| a.contains_key(k) ==> !b.contains_key(k),
    ensures
        combine(a.union_prefer_right(b)) == P::op(combine(a), combine(b)),
    decreases a.len(),
{
    if a.len() == 0 {
        assert(a.union_prefer_right(b) =~= b);
        combine(b).op_unit();
        P::commutative(combine(b), P::unit());
    } else {
        let k = a.dom().choose();
        lemma_combine_union(a.remove(k), b);
        assert(a.union_prefer_right(b).remove(k) =~= a.remove(k).union_prefer_right(b));
        lemma_combine_remove(a.union_prefer_right(b), k);
        lemma_combine_remove(a, k);
        P::associative(a[k], combine(a.remove(k)), combine(b));
    }
}

/// A combination of elements that are not the unit is the unit only when there are none.
pub proof fn lemma_combine_nothing<K, V>(parts: Map<K, Element<V>>)
    requires
        combine(parts) == Element::<V>::Unit,
        forall|k: K| parts.contains_key(k) ==> parts[k] != Element::<V>::Unit,
    ensures
        parts =~= Map::<K, Element<V>>::empty(),
{
    if parts.len() != 0 {
        let k = parts.dom().choose();
        lemma_combine_remove(parts, k);
        lemma_op_unit_parts(parts[k], combine(parts.remove(k)));
    }
}

} // verus!
