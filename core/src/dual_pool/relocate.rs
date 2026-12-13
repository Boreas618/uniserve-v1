//! The plan of a relocation of one dual-arena subregion ([`super::DualPoolInput::Relocate`]).
//!
//! A subregion's mapped slots are a stack, and some of them may hold handles its peer owns (its
//! borrowed handles). A relocation gives every borrowed handle back without unmapping any handle
//! the subregion owns: with `n` slots of which `b` are borrowed, the subregion keeps `l = n - b`
//! slots. A borrowed slot below `l` is a hole; an own handle at or above `l` is a mover. Holes
//! and movers are equally many, and each mover, taken in ascending slot order, fills the next
//! hole in ascending slot order. The mover stays mapped at its old slot as well (an alias) until
//! every launch that may read its pages there returned, so its pages keep their bytes and change
//! only their address. Every borrowed handle is parked in ascending slot order.
//!
//! [`plan`] computes the plan from the slots alone and states, for the pool's invariant, that the
//! kept slots are exactly the own handles (each once), that the parked handles are exactly the
//! borrowed ones (each once), and where each mover came from.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::{
    DualPool, lemma_count_owned_concat, lemma_count_owned_push, seq_contains_id, seq_slots_wf,
    seq_unique_ids, seqs_disjoint_ids, spec_aliases_wf, spec_count_owned,
};
use super::{SlotHandle, Subregion, subregion_eq};

verus! {

/// Every handle is owned by exactly one of the two subregions, so the two counts add up to the
/// length of the sequence.
pub(super) proof fn lemma_count_owned_split(s: Seq<SlotHandle>)
    ensures
        spec_count_owned(s, Subregion::Immutable) + spec_count_owned(s, Subregion::Mutable)
            == s.len(),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_count_owned_split(s.drop_last());
    }
}

/// A sequence whose every handle `owner` owns counts all its handles for `owner` and none for the
/// peer.
pub(super) proof fn lemma_count_owned_all(s: Seq<SlotHandle>, owner: Subregion)
    requires
        forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).owner == owner,
    ensures
        spec_count_owned(s, owner) == s.len(),
        spec_count_owned(s, DualPool::spec_peer(owner)) == 0,
    decreases s.len(),
{
    if s.len() > 0 {
        let init = s.drop_last();
        assert forall|i: int| 0 <= i < init.len() implies (#[trigger] init[i]).owner == owner by {
            assert(init[i] == s[i]);
        };
        lemma_count_owned_all(init, owner);
    }
}

/// Handles whose ids all occur in `s` share no id with a sequence `s` shares none with.
pub(super) proof fn lemma_disjoint_from_subset(
    a: Seq<SlotHandle>,
    s: Seq<SlotHandle>,
    c: Seq<SlotHandle>,
)
    requires
        forall|i: int| 0 <= i < a.len() ==> seq_contains_id(s, (#[trigger] a[i]).handle_id),
        seqs_disjoint_ids(s, c),
    ensures
        seqs_disjoint_ids(a, c),
        seqs_disjoint_ids(c, a),
{
    assert forall|i: int, j: int| 0 <= i < a.len() && 0 <= j < c.len() implies (
    #[trigger] a[i]).handle_id != (#[trigger] c[j]).handle_id by {
        assert(seq_contains_id(s, a[i].handle_id));
        let k = choose|k: int| 0 <= k < s.len() && (#[trigger] s[k]).handle_id == a[i].handle_id;
        assert(s[k].handle_id != c[j].handle_id);
    };
    assert forall|j: int, i: int| 0 <= j < c.len() && 0 <= i < a.len() implies (
    #[trigger] c[j]).handle_id != (#[trigger] a[i]).handle_id by {
        assert(seq_contains_id(s, a[i].handle_id));
        let k = choose|k: int| 0 <= k < s.len() && (#[trigger] s[k]).handle_id == a[i].handle_id;
        assert(s[k].handle_id != c[j].handle_id);
    };
}

/// Sharing no id is symmetric.
pub(super) proof fn lemma_disjoint_sym(a: Seq<SlotHandle>, b: Seq<SlotHandle>)
    requires
        seqs_disjoint_ids(a, b),
    ensures
        seqs_disjoint_ids(b, a),
{
    assert forall|j: int, i: int| 0 <= j < b.len() && 0 <= i < a.len() implies (
    #[trigger] b[j]).handle_id != (#[trigger] a[i]).handle_id by {
        assert(a[i].handle_id != b[j].handle_id);
    };
}

/// The handles of `a` followed by those of `b`.
pub(super) fn concat(a: &Vec<SlotHandle>, b: &Vec<SlotHandle>) -> (c: Vec<SlotHandle>)
    ensures
        c@ == a@ + b@,
{
    let mut c: Vec<SlotHandle> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            c@ == a@.subrange(0, i as int),
        decreases a@.len() - i,
    {
        c.push(a[i]);
        proof {
            assert(a@.subrange(0, i as int + 1) =~= a@.subrange(0, i as int).push(a@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(a@.subrange(0, a@.len() as int) =~= a@);
        assert(b@.subrange(0, 0) =~= Seq::<SlotHandle>::empty());
        assert(a@ + b@.subrange(0, 0) =~= a@);
    }
    let mut j: usize = 0;
    while j < b.len()
        invariant
            0 <= j <= b@.len(),
            c@ == a@ + b@.subrange(0, j as int),
        decreases b@.len() - j,
    {
        c.push(b[j]);
        proof {
            assert(b@.subrange(0, j as int + 1) =~= b@.subrange(0, j as int).push(b@[j as int]));
            assert(a@ + b@.subrange(0, j as int + 1) =~= (a@ + b@.subrange(0, j as int)).push(
                b@[j as int],
            ));
        }
        j = j + 1;
    }
    proof {
        assert(b@.subrange(0, b@.len() as int) =~= b@);
    }
    c
}

/// A sequence shares no id with the concatenation of two sequences it shares none with.
pub(super) proof fn lemma_disjoint_concat(x: Seq<SlotHandle>, a: Seq<SlotHandle>, b: Seq<SlotHandle>)
    requires
        seqs_disjoint_ids(x, a),
        seqs_disjoint_ids(x, b),
    ensures
        seqs_disjoint_ids(x, a + b),
{
    assert forall|i: int, j: int| 0 <= i < x.len() && 0 <= j < (a + b).len() implies (
    #[trigger] x[i]).handle_id != (#[trigger] (a + b)[j]).handle_id by {
        if j < a.len() {
            assert((a + b)[j] == a[j]);
        } else {
            assert((a + b)[j] == b[j - a.len()]);
        }
    };
}

/// Two well-formed sequences of unique, mutually distinct handles concatenate into one.
pub(super) proof fn lemma_concat_unique(a: Seq<SlotHandle>, b: Seq<SlotHandle>)
    requires
        seq_slots_wf(a),
        seq_slots_wf(b),
        seq_unique_ids(a),
        seq_unique_ids(b),
        seqs_disjoint_ids(a, b),
    ensures
        seq_slots_wf(a + b),
        seq_unique_ids(a + b),
{
    assert forall|i: int| 0 <= i < (a + b).len() implies (#[trigger] (a + b)[i]).wf() by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    };
    assert forall|i: int, j: int|
        0 <= i < (a + b).len() && 0 <= j < (a + b).len() && i != j implies (#[trigger] (a
        + b)[i]).handle_id != (#[trigger] (a + b)[j]).handle_id by {
        if i < a.len() && j < a.len() {
            assert((a + b)[i] == a[i]);
            assert((a + b)[j] == a[j]);
        } else if i < a.len() {
            assert((a + b)[i] == a[i]);
            assert((a + b)[j] == b[j - a.len()]);
        } else if j < a.len() {
            assert((a + b)[i] == b[i - a.len()]);
            assert((a + b)[j] == a[j]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
            assert((a + b)[j] == b[j - a.len()]);
        }
    };
}

/// The relocation plan of the slots `slots` of subregion `sub`, whose first slot is the VA part
/// `base`: the kept slots `kept`, the parked handles `parked` at the VA parts `parked_at`, the
/// aliases `aliases` as `(src, dst)` slot indices and `aliases_at` as VA parts.
pub(super) open spec fn spec_plan(
    slots: Seq<SlotHandle>,
    sub: Subregion,
    base: int,
    kept: Seq<SlotHandle>,
    parked: Seq<SlotHandle>,
    parked_at: Seq<usize>,
    aliases: Seq<(usize, usize)>,
    aliases_at: Seq<(usize, usize)>,
) -> bool {
    let peer = DualPool::spec_peer(sub);
    let n = slots.len() as int;
    let b = spec_count_owned(slots, peer) as int;
    let l = n - b;
    // The kept slots: every own handle once, an own handle below `l` where it was.
    &&& spec_count_owned(slots, sub) == l
    &&& kept.len() == l
    &&& forall|i: int| 0 <= i < l ==> (#[trigger] kept[i]).owner == sub
    &&& forall|i: int| 0 <= i < l && slots[i].owner == sub ==> (#[trigger] kept[i]) == slots[i]
    &&& seq_slots_wf(kept)
    &&& seq_unique_ids(kept)
    &&& forall|i: int| 0 <= i < kept.len() ==> seq_contains_id(slots, (#[trigger] kept[i]).handle_id)
    // The parked handles: every borrowed handle once, in ascending slot order.
    &&& parked.len() == b
    &&& forall|j: int| 0 <= j < parked.len() ==> (#[trigger] parked[j]).owner == peer
    &&& seq_slots_wf(parked)
    &&& seq_unique_ids(parked)
    &&& forall|j: int| 0 <= j < parked.len() ==> seq_contains_id(slots, (#[trigger] parked[j]).handle_id)
    &&& seqs_disjoint_ids(kept, parked)
    &&& parked_at.len() == b
    &&& forall|j: int|
        0 <= j < b ==> {
            &&& base <= #[trigger] parked_at[j]
            &&& parked_at[j] < base + n
            &&& slots[parked_at[j] - base] == parked[j]
        }
    &&& forall|j: int, k: int| 0 <= j < k < b ==> parked_at[j] < parked_at[k]
    // The aliases: each mover, above `l`, fills a hole, below `l`, in ascending order in both.
    &&& spec_aliases_wf(aliases, l, n)
    &&& forall|a: int|
        0 <= a < aliases.len() ==> {
            &&& slots[(#[trigger] aliases[a]).0 as int].owner == sub
            &&& slots[aliases[a].1 as int].owner == peer
            &&& kept[aliases[a].1 as int] == slots[aliases[a].0 as int]
        }
    &&& forall|i: int|
        0 <= i < l && slots[i].owner != sub ==> exists|a: int|
            0 <= a < aliases.len() && (#[trigger] aliases[a]).1 == i
    &&& aliases_at.len() == aliases.len()
    &&& forall|a: int|
        0 <= a < aliases.len() ==> {
            &&& (#[trigger] aliases_at[a]).0 == base + aliases[a].0
            &&& aliases_at[a].1 == base + aliases[a].1
        }
}

/// The borrowed handles of `slots` (those `peer` owns), in ascending slot order, each with the VA
/// part `base + slot` it lies at.
#[verifier::opaque]
pub(super) open spec fn spec_borrowed(
    slots: Seq<SlotHandle>,
    peer: Subregion,
    base: int,
    parked: Seq<SlotHandle>,
    parked_at: Seq<usize>,
) -> bool {
    &&& parked_at.len() == parked.len()
    &&& forall|j: int|
        0 <= j < parked.len() ==> {
            &&& base <= #[trigger] parked_at[j]
            &&& parked_at[j] < base + slots.len()
            &&& slots[parked_at[j] - base] == parked[j]
            &&& parked[j].owner == peer
        }
    &&& forall|j: int, k: int| 0 <= j < k < parked.len() ==> parked_at[j] < parked_at[k]
}

/// The borrowed handles of `slots` (those `peer` owns), in ascending slot order, each with the VA
/// part `base + slot` it lies at ([`spec_borrowed`]).
fn borrowed(slots: &Vec<SlotHandle>, peer: Subregion, base: usize) -> (res: (
    Vec<SlotHandle>,
    Vec<usize>,
))
    requires
        base + slots@.len() <= usize::MAX,
    ensures
        res.0@.len() == spec_count_owned(slots@, peer),
        spec_borrowed(slots@, peer, base as int, res.0@, res.1@),
{
    let ghost s = slots@;
    let n = slots.len();
    let mut parked: Vec<SlotHandle> = Vec::new();
    let mut parked_at: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    proof {
        assert(s.subrange(0, 0) =~= Seq::<SlotHandle>::empty());
    }
    while k < n
        invariant
            s == slots@,
            n == s.len(),
            base + n <= usize::MAX,
            0 <= k <= n,
            parked_at@.len() == parked@.len(),
            parked@.len() == spec_count_owned(s.subrange(0, k as int), peer),
            forall|j: int|
                0 <= j < parked@.len() ==> {
                    &&& base <= #[trigger] parked_at@[j]
                    &&& parked_at@[j] < base + k
                    &&& s[parked_at@[j] - base] == parked@[j]
                    &&& parked@[j].owner == peer
                },
            forall|j: int, m: int| 0 <= j < m < parked@.len() ==> parked_at@[j] < parked_at@[m],
        decreases n - k,
    {
        let h = slots[k];
        proof {
            let before = s.subrange(0, k as int);
            assert(s.subrange(0, k as int + 1) =~= before.push(h));
            lemma_count_owned_push(before, h, peer);
        }
        if subregion_eq(h.owner, peer) {
            parked.push(h);
            parked_at.push(base + k);
        }
        k = k + 1;
    }
    proof {
        assert(s.subrange(0, n as int) =~= s);
    }
    let res = (parked, parked_at);
    proof {
        reveal(spec_borrowed);
    reveal(spec_aliases_wf);
        assert forall|j: int| 0 <= j < res.0@.len() implies {
            &&& base <= #[trigger] res.1@[j]
            &&& res.1@[j] < base + slots@.len()
            &&& slots@[res.1@[j] - base] == res.0@[j]
            &&& res.0@[j].owner == peer
        } by {
            assert(res.1@[j] < base + k);
        };
        assert forall|j: int, m: int| 0 <= j < m < res.0@.len() implies res.1@[j]
            < res.1@[m] by {
            assert(res.1@[j] < res.1@[m]);
        };
    }
    res
}

/// The own handles of `slots` at or above slot `l` (those `sub` owns), in ascending slot order.
#[verifier::opaque]
pub(super) open spec fn spec_movers(slots: Seq<SlotHandle>, sub: Subregion, l: int, movers: Seq<usize>) -> bool {
    &&& forall|a: int|
        0 <= a < movers.len() ==> {
            &&& l <= #[trigger] movers[a] < slots.len()
            &&& slots[movers[a] as int].owner == sub
        }
    &&& forall|a: int, c: int| 0 <= a < c < movers.len() ==> movers[a] < movers[c]
}

/// The movers of `slots` above slot `l` ([`spec_movers`]).
fn movers(slots: &Vec<SlotHandle>, sub: Subregion, l: usize) -> (movers: Vec<usize>)
    requires
        l <= slots@.len(),
    ensures
        movers@.len() == spec_count_owned(slots@.subrange(l as int, slots@.len() as int), sub),
        spec_movers(slots@, sub, l as int, movers@),
{
    let ghost s = slots@;
    let n = slots.len();
    let mut movers: Vec<usize> = Vec::new();
    let mut m: usize = l;
    proof {
        assert(s.subrange(l as int, l as int) =~= Seq::<SlotHandle>::empty());
    }
    while m < n
        invariant
            s == slots@,
            n == s.len(),
            l <= m <= n,
            movers@.len() == spec_count_owned(s.subrange(l as int, m as int), sub),
            forall|a: int|
                0 <= a < movers@.len() ==> {
                    &&& l <= #[trigger] movers@[a] < m
                    &&& s[movers@[a] as int].owner == sub
                },
            forall|a: int, c: int| 0 <= a < c < movers@.len() ==> movers@[a] < movers@[c],
        decreases n - m,
    {
        let h = slots[m];
        proof {
            let before = s.subrange(l as int, m as int);
            assert(s.subrange(l as int, m as int + 1) =~= before.push(h));
            lemma_count_owned_push(before, h, sub);
        }
        if subregion_eq(h.owner, sub) {
            movers.push(m);
        }
        m = m + 1;
    }
    proof {
        reveal(spec_movers);
    }
    movers
}

/// What filling the holes below slot `l` with the movers leaves: the kept slots `kept`, each the
/// handle of slot `sigma[q]` of `slots` (an own handle, its own slot when it was own already,
/// no slot twice), and the aliases, each `(mover, hole)`, both ascending, covering every hole.
#[verifier::opaque]
pub(super) open spec fn spec_filled_by(
    slots: Seq<SlotHandle>,
    sub: Subregion,
    l: int,
    base: int,
    kept: Seq<SlotHandle>,
    sigma: Seq<int>,
    aliases: Seq<(usize, usize)>,
    aliases_at: Seq<(usize, usize)>,
) -> bool {
    let peer = DualPool::spec_peer(sub);
    &&& kept.len() == l
    &&& sigma.len() == l
    &&& forall|q: int|
        0 <= q < l ==> {
            &&& 0 <= #[trigger] sigma[q] < slots.len()
            &&& kept[q] == slots[sigma[q]]
            &&& slots[sigma[q]].owner == sub
            &&& (slots[q].owner == sub ==> sigma[q] == q)
        }
    &&& forall|q1: int, q2: int| 0 <= q1 < q2 < l ==> sigma[q1] != sigma[q2]
    &&& aliases_at.len() == aliases.len()
    &&& forall|a: int|
        0 <= a < aliases.len() ==> {
            &&& l <= (#[trigger] aliases[a]).0 < slots.len()
            &&& aliases[a].1 < l
            &&& slots[aliases[a].0 as int].owner == sub
            &&& slots[aliases[a].1 as int].owner == peer
            &&& kept[aliases[a].1 as int] == slots[aliases[a].0 as int]
            &&& aliases_at[a].0 == base + aliases[a].0
            &&& aliases_at[a].1 == base + aliases[a].1
        }
    &&& forall|a: int, c: int|
        0 <= a < c < aliases.len() ==> aliases[a].0 < aliases[c].0 && aliases[a].1 < aliases[c].1
    &&& forall|i: int|
        0 <= i < l && slots[i].owner != sub ==> exists|a: int|
            0 <= a < aliases.len() && (#[trigger] aliases[a]).1 == i
}

/// What filling the holes below slot `l` with the movers leaves, for some choice of the slots the
/// kept handles came from ([`spec_filled_by`]).
pub(super) open spec fn spec_filled(
    slots: Seq<SlotHandle>,
    sub: Subregion,
    l: int,
    base: int,
    kept: Seq<SlotHandle>,
    aliases: Seq<(usize, usize)>,
    aliases_at: Seq<(usize, usize)>,
) -> bool {
    exists|sigma: Seq<int>| #[trigger]
        spec_filled_by(slots, sub, l, base, kept, sigma, aliases, aliases_at)
}

/// Result of [`fill`]: `(kept, aliases, aliases_at)`.
type Filled = (Vec<SlotHandle>, Vec<(usize, usize)>, Vec<(usize, usize)>);

/// Fills each hole below slot `l` (a slot `sub` does not own) with the next mover, keeping every
/// own slot below `l` where it is ([`spec_filled`]).
fn fill(slots: &Vec<SlotHandle>, sub: Subregion, l: usize, movers: &Vec<usize>, base: usize) -> (res: Filled)
    requires
        l <= slots@.len(),
        base + slots@.len() <= usize::MAX,
        spec_movers(slots@, sub, l as int, movers@),
        movers@.len() == spec_count_owned(
            slots@.subrange(0, l as int),
            DualPool::spec_peer(sub),
        ),
    ensures
        spec_filled(slots@, sub, l as int, base as int, res.0@, res.1@, res.2@),
{
    let ghost s = slots@;
    let ghost peer = DualPool::spec_peer(sub);
    let ghost n = slots@.len();
    proof {
        reveal(spec_movers);
    }
    let mut kept: Vec<SlotHandle> = Vec::new();
    let mut aliases: Vec<(usize, usize)> = Vec::new();
    let mut aliases_at: Vec<(usize, usize)> = Vec::new();
    let ghost mut sigma: Seq<int> = Seq::empty();
    let ghost mut rank: Seq<int> = Seq::empty();
    let mut j: usize = 0;
    let mut i: usize = 0;
    proof {
        assert(s.subrange(0, 0) =~= Seq::<SlotHandle>::empty());
    }
    while i < l
        invariant
            s == slots@,
            n == s.len(),
            base + n <= usize::MAX,
            peer == DualPool::spec_peer(sub),
            l <= n,
            0 <= i <= l,
            forall|a: int|
                0 <= a < movers@.len() ==> {
                    &&& l <= #[trigger] movers@[a] < n
                    &&& s[movers@[a] as int].owner == sub
                },
            forall|a: int, c: int| 0 <= a < c < movers@.len() ==> movers@[a] < movers@[c],
            movers@.len() == spec_count_owned(s.subrange(0, l as int), peer),
            j == spec_count_owned(s.subrange(0, i as int), peer),
            j <= movers@.len(),
            j <= i,
            j == aliases@.len(),
            j == aliases_at@.len(),
            kept@.len() == i,
            sigma.len() == i,
            rank.len() == i,
            forall|q: int|
                0 <= q < i ==> {
                    &&& 0 <= #[trigger] sigma[q] < n
                    &&& kept@[q] == s[sigma[q]]
                    &&& s[sigma[q]].owner == sub
                    &&& (s[q].owner == sub ==> sigma[q] == q)
                    &&& (s[q].owner != sub ==> 0 <= rank[q] < j && sigma[q]
                        == movers@[rank[q]] as int)
                },
            forall|q1: int, q2: int| 0 <= q1 < q2 < i ==> sigma[q1] != sigma[q2],
            forall|a: int|
                0 <= a < j ==> {
                    &&& (#[trigger] aliases@[a]).0 == movers@[a]
                    &&& aliases@[a].1 < i
                    &&& s[aliases@[a].1 as int].owner == peer
                    &&& kept@[aliases@[a].1 as int] == s[movers@[a] as int]
                    &&& aliases_at@[a].0 == base + aliases@[a].0
                    &&& aliases_at@[a].1 == base + aliases@[a].1
                },
            forall|a: int, c: int| 0 <= a < c < j ==> aliases@[a].1 < aliases@[c].1,
            forall|q: int|
                0 <= q < i && s[q].owner != sub ==> exists|a: int|
                    0 <= a < j && (#[trigger] aliases@[a]).1 == q,
        decreases l - i,
    {
        let h = slots[i];
        let ghost old_sigma = sigma;
        let ghost old_rank = rank;
        let ghost old_kept = kept@;
        let ghost old_aliases = aliases@;
        let ghost old_aliases_at = aliases_at@;
        proof {
            let before = s.subrange(0, i as int);
            assert(s.subrange(0, i as int + 1) =~= before.push(h));
            lemma_count_owned_push(before, h, peer);
        }
        if subregion_eq(h.owner, sub) {
            kept.push(h);
            proof {
                sigma = sigma.push(i as int);
                rank = rank.push(0);
                assert forall|q: int| 0 <= q < i + 1 implies {
                    &&& 0 <= #[trigger] sigma[q] < n
                    &&& kept@[q] == s[sigma[q]]
                    &&& s[sigma[q]].owner == sub
                    &&& (s[q].owner == sub ==> sigma[q] == q)
                    &&& (s[q].owner != sub ==> 0 <= rank[q] < j && sigma[q]
                        == movers@[rank[q]] as int)
                } by {
                    if q < i {
                        assert(sigma[q] == old_sigma[q]);
                        assert(rank[q] == old_rank[q]);
                        assert(kept@[q] == old_kept[q]);
                    }
                };
                assert forall|q1: int, q2: int| 0 <= q1 < q2 < i + 1 implies sigma[q1]
                    != sigma[q2] by {
                    assert(sigma[q1] == old_sigma[q1]);
                    if q2 < i {
                        assert(sigma[q2] == old_sigma[q2]);
                    } else if s[q1].owner != sub {
                        // A mover lies at or above `l`, past the own slot `i` below it.
                        assert(old_sigma[q1] == movers@[old_rank[q1]] as int);
                        assert(l <= movers@[old_rank[q1]]);
                    }
                };
                assert forall|a: int| 0 <= a < j implies kept@[(#[trigger] aliases@[a]).1 as int]
                    == s[movers@[a] as int] by {
                    assert(kept@[aliases@[a].1 as int] == old_kept[aliases@[a].1 as int]);
                };
            }
        } else {
            // The hole at `i` is the `j`-th: a `j`-th mover exists, since the holes below `l`
            // number as many as the movers.
            proof {
                let upto = s.subrange(0, i as int + 1);
                let rest = s.subrange(i as int + 1, l as int);
                assert(s.subrange(0, l as int) =~= upto + rest);
                lemma_count_owned_concat(upto, rest, peer);
                assert(h.owner == peer);
                assert(j < movers@.len());
            }
            let mover = movers[j];
            let moved = slots[mover];
            kept.push(moved);
            aliases.push((mover, i));
            aliases_at.push((base + mover, base + i));
            proof {
                sigma = sigma.push(mover as int);
                rank = rank.push(j as int);
                assert forall|q: int| 0 <= q < i + 1 implies {
                    &&& 0 <= #[trigger] sigma[q] < n
                    &&& kept@[q] == s[sigma[q]]
                    &&& s[sigma[q]].owner == sub
                    &&& (s[q].owner == sub ==> sigma[q] == q)
                    &&& (s[q].owner != sub ==> 0 <= rank[q] < j + 1 && sigma[q]
                        == movers@[rank[q]] as int)
                } by {
                    if q < i {
                        assert(sigma[q] == old_sigma[q]);
                        assert(rank[q] == old_rank[q]);
                        assert(kept@[q] == old_kept[q]);
                    }
                };
                assert forall|q1: int, q2: int| 0 <= q1 < q2 < i + 1 implies sigma[q1]
                    != sigma[q2] by {
                    assert(sigma[q1] == old_sigma[q1]);
                    if q2 < i {
                        assert(sigma[q2] == old_sigma[q2]);
                    } else if s[q1].owner == sub {
                        // An own slot below `l` lies below every mover.
                        assert(old_sigma[q1] == q1);
                    } else {
                        // Earlier holes took earlier movers, which lie lower.
                        assert(old_sigma[q1] == movers@[old_rank[q1]] as int);
                        assert(old_rank[q1] < j);
                        assert(movers@[old_rank[q1]] < movers@[j as int]);
                    }
                };
                assert forall|a: int| 0 <= a < j + 1 implies {
                    &&& (#[trigger] aliases@[a]).0 == movers@[a]
                    &&& aliases@[a].1 < i + 1
                    &&& s[aliases@[a].1 as int].owner == peer
                    &&& kept@[aliases@[a].1 as int] == s[movers@[a] as int]
                    &&& aliases_at@[a].0 == base + aliases@[a].0
                    &&& aliases_at@[a].1 == base + aliases@[a].1
                } by {
                    if a < j {
                        assert(aliases@[a] == old_aliases[a]);
                        assert(aliases_at@[a] == old_aliases_at[a]);
                        assert(kept@[aliases@[a].1 as int] == old_kept[aliases@[a].1 as int]);
                    }
                };
                assert forall|a: int, c: int| 0 <= a < c < j + 1 implies aliases@[a].1
                    < aliases@[c].1 by {
                    assert(aliases@[a] == old_aliases[a]);
                    if c < j {
                        assert(aliases@[c] == old_aliases[c]);
                    }
                };
                assert(aliases@[j as int].1 == i);
                assert forall|q: int| 0 <= q < i + 1 && s[q].owner != sub implies exists|a: int|
                    0 <= a < j + 1 && (#[trigger] aliases@[a]).1 == q by {
                    if q < i {
                        let a = choose|a: int| 0 <= a < j && (#[trigger] old_aliases[a]).1 == q;
                        assert(aliases@[a] == old_aliases[a]);
                    } else {
                        assert(aliases@[j as int].1 == q);
                    }
                };
            }
            j = j + 1;
        }
        i = i + 1;
    }
    proof {
        assert forall|a: int, c: int| 0 <= a < c < aliases@.len() implies aliases@[a].0
            < aliases@[c].0 by {
            assert(aliases@[a].0 == movers@[a]);
            assert(aliases@[c].0 == movers@[c]);
        };
        assert forall|a: int| 0 <= a < aliases@.len() implies {
            &&& l <= (#[trigger] aliases@[a]).0 < n
            &&& s[aliases@[a].0 as int].owner == sub
        } by {
            assert(aliases@[a].0 == movers@[a]);
        };
        reveal(spec_filled_by);
        assert(spec_filled_by(s, sub, l as int, base as int, kept@, sigma, aliases@, aliases_at@));
    }
    (kept, aliases, aliases_at)
}

/// The plan of [`spec_plan`] follows from the borrowed handles, the movers and the fill.
proof fn lemma_plan(
    slots: Seq<SlotHandle>,
    sub: Subregion,
    base: int,
    l: int,
    kept: Seq<SlotHandle>,
    parked: Seq<SlotHandle>,
    parked_at: Seq<usize>,
    aliases: Seq<(usize, usize)>,
    aliases_at: Seq<(usize, usize)>,
)
    requires
        seq_slots_wf(slots),
        seq_unique_ids(slots),
        parked.len() == spec_count_owned(slots, DualPool::spec_peer(sub)),
        spec_borrowed(slots, DualPool::spec_peer(sub), base, parked, parked_at),
        l == slots.len() - parked.len(),
        spec_count_owned(slots, sub) == l,
        spec_filled(slots, sub, l, base, kept, aliases, aliases_at),
    ensures
        spec_plan(slots, sub, base, kept, parked, parked_at, aliases, aliases_at),
{
    reveal(spec_borrowed);
    reveal(spec_aliases_wf);
    let sigma = choose|sigma: Seq<int>|
        spec_filled_by(slots, sub, l, base, kept, sigma, aliases, aliases_at);
    reveal(spec_filled_by);
    let peer = DualPool::spec_peer(sub);
    assert(peer != sub);
    assert forall|q: int| 0 <= q < kept.len() implies seq_contains_id(
        slots,
        (#[trigger] kept[q]).handle_id,
    ) by {
        assert(slots[sigma[q]] == kept[q]);
    };
    assert forall|q: int| 0 <= q < parked.len() implies seq_contains_id(
        slots,
        (#[trigger] parked[q]).handle_id,
    ) by {
        assert(slots[parked_at[q] - base] == parked[q]);
    };
    assert forall|q: int| 0 <= q < kept.len() implies (#[trigger] kept[q]).wf() by {
        assert(slots[sigma[q]] == kept[q]);
    };
    assert forall|q: int| 0 <= q < parked.len() implies (#[trigger] parked[q]).wf() by {
        assert(slots[parked_at[q] - base] == parked[q]);
    };
    assert forall|q1: int, q2: int|
        0 <= q1 < kept.len() && 0 <= q2 < kept.len() && q1 != q2 implies (
        #[trigger] kept[q1]).handle_id != (#[trigger] kept[q2]).handle_id by {
        if q1 < q2 {
            assert(sigma[q1] != sigma[q2]);
        } else {
            assert(sigma[q2] != sigma[q1]);
        }
    };
    assert forall|q1: int, q2: int|
        0 <= q1 < parked.len() && 0 <= q2 < parked.len() && q1 != q2 implies (
        #[trigger] parked[q1]).handle_id != (#[trigger] parked[q2]).handle_id by {
        if q1 < q2 {
            assert(parked_at[q1] < parked_at[q2]);
        } else {
            assert(parked_at[q2] < parked_at[q1]);
        }
    };
    assert forall|q1: int, q2: int| 0 <= q1 < kept.len() && 0 <= q2 < parked.len() implies (
    #[trigger] kept[q1]).handle_id != (#[trigger] parked[q2]).handle_id by {
        // An own handle's slot is no borrowed handle's slot.
        assert(slots[sigma[q1]].owner == sub);
        assert(slots[parked_at[q2] - base].owner == peer);
        assert(sigma[q1] != parked_at[q2] - base);
    };
    assert forall|i: int| 0 <= i < l implies (#[trigger] kept[i]).owner == sub by {
        assert(slots[sigma[i]] == kept[i]);
    };
    assert forall|i: int| 0 <= i < l && slots[i].owner == sub implies (#[trigger] kept[i])
        == slots[i] by {
        assert(0 <= sigma[i] < slots.len());
    };
    assert forall|j: int| 0 <= j < parked.len() implies (#[trigger] parked[j]).owner == peer by {
        assert(base <= parked_at[j]);
    };
}

/// Result of [`plan`]: `(kept, parked, parked_at, aliases, aliases_at)`.
pub(super) type Plan = (
    Vec<SlotHandle>,
    Vec<SlotHandle>,
    Vec<usize>,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
);

/// The relocation plan of `slots`, the mapped slots of subregion `sub` whose first slot is the VA
/// part `base` (see the module's documentation): `(kept, parked, parked_at, aliases,
/// aliases_at)` as [`spec_plan`] states them.
pub(super) fn plan(slots: &Vec<SlotHandle>, sub: Subregion, base: usize) -> (res: Plan)
    requires
        seq_slots_wf(slots@),
        seq_unique_ids(slots@),
        base + slots@.len() <= usize::MAX,
    ensures
        spec_plan(slots@, sub, base as int, res.0@, res.1@, res.2@, res.3@, res.4@),
{
    let ghost s = slots@;
    let n = slots.len();
    let peer = match sub {
        Subregion::Immutable => Subregion::Mutable,
        Subregion::Mutable => Subregion::Immutable,
    };
    assert(peer == DualPool::spec_peer(sub));
    let (parked, parked_at) = borrowed(slots, peer, base);
    proof {
        lemma_count_owned_split(s);
    }
    let l = n - parked.len();
    let movers = movers(slots, sub, l);

    // As many movers as holes: the borrowed handles below `l` and the own handles above it are
    // what is left of the borrowed ones once those above `l` are taken away.
    proof {
        let low = s.subrange(0, l as int);
        let high = s.subrange(l as int, n as int);
        assert(s =~= low + high);
        lemma_count_owned_concat(low, high, peer);
        lemma_count_owned_split(high);
    }
    let (kept, aliases, aliases_at) = fill(slots, sub, l, &movers, base);
    proof {
        lemma_plan(s, sub, base as int, l as int, kept@, parked@, parked_at@, aliases@, aliases_at@);
    }
    (kept, parked, parked_at, aliases, aliases_at)
}

} // verus!
