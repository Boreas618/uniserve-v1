//! Generic sequence summation (`seq_sum`) for multiset and reference-count proofs, and the
//! opaque value-sequence postconditions of `DenseMap`'s insert and remove.

use super::*;

verus! {

// ============================================================================
// Generic sequence summation (`seq_sum`) for multiset / reference-count proofs
// ============================================================================

/// Opaque structural value-sequence postcondition for [`DenseMap::insert`].
#[verifier::opaque]
pub open spec fn dense_insert_vals_spec<K, V>(
    old_keys: Seq<K>,
    old_vals: Seq<V>,
    new_keys: Seq<K>,
    new_vals: Seq<V>,
    key: K,
    val: V,
    prev: Option<V>,
) -> bool {
    match prev {
        Some(old_v) => exists|idx: int|
            0 <= idx < old_vals.len()
            && old_keys[idx] == key
            && old_vals[idx] == old_v
            && new_keys == old_keys
            && new_vals =~= old_vals.update(idx, val),
        None => new_keys =~= old_keys.push(key) && new_vals =~= old_vals.push(val),
    }
}

/// Opaque structural value-sequence postcondition for [`DenseMap::remove`].
#[verifier::opaque]
pub open spec fn dense_remove_vals_spec<K, V>(
    old_keys: Seq<K>,
    old_vals: Seq<V>,
    new_keys: Seq<K>,
    new_vals: Seq<V>,
    key: K,
    prev: Option<V>,
) -> bool {
    match prev {
        Some(old_v) => exists|idx: int|
            0 <= idx < old_vals.len()
            && old_keys[idx] == key
            && old_vals[idx] == old_v
            && new_vals =~= if idx == old_vals.len() - 1 {
                old_vals.drop_last()
            } else {
                old_vals.update(idx, old_vals.last()).drop_last()
            },
        None => new_keys == old_keys && new_vals == old_vals,
    }
}

/// Sum of `f(s[i])` over all elements `0 <= i < s.len()`.
pub open spec fn seq_sum<V>(s: Seq<V>, f: spec_fn(V) -> nat) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        seq_sum(s.drop_last(), f) + f(s.last())
    }
}

/// Pushing `v` keeps every element `s` contains and adds `v`.
pub proof fn lemma_seq_push_contains<V>(s: Seq<V>, v: V)
    ensures
        s.push(v).contains(v),
        forall|x: V| s.contains(x) ==> #[trigger] s.push(v).contains(x),
{
    assert(s.push(v)[s.len() as int] == v);
    assert forall|x: V| s.contains(x) implies #[trigger] s.push(v).contains(x) by {
        let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
        assert(s.push(v)[i] == x);
    };
}

/// Appending `v` adds `f(v)` to `seq_sum`.
pub proof fn lemma_seq_sum_push<V>(s: Seq<V>, v: V, f: spec_fn(V) -> nat)
    ensures
        seq_sum(s.push(v), f) == seq_sum(s, f) + f(v),
{
    let p = s.push(v);
    assert(p.drop_last() =~= s);
    assert(p.last() == v);
}

/// Updating index `idx` to `v` replaces `f(s[idx])` with `f(v)` in `seq_sum`.
pub proof fn lemma_seq_sum_update<V>(s: Seq<V>, idx: int, v: V, f: spec_fn(V) -> nat)
    requires
        0 <= idx < s.len(),
    ensures
        seq_sum(s.update(idx, v), f) + f(s[idx]) == seq_sum(s, f) + f(v),
    decreases s.len(),
{
    let upd = s.update(idx, v);
    if idx == s.len() - 1 {
        assert(upd.drop_last() =~= s.drop_last());
        assert(upd.last() == v);
        assert(s.last() == s[idx]);
    } else {
        assert(upd.last() == s.last());
        assert(upd.drop_last() =~= s.drop_last().update(idx, v));
        lemma_seq_sum_update(s.drop_last(), idx, v, f);
    }
}

/// Inserting `v` at `idx` adds `f(v)` to `seq_sum`.
pub proof fn lemma_seq_sum_insert<V>(s: Seq<V>, idx: int, v: V, f: spec_fn(V) -> nat)
    requires
        0 <= idx <= s.len(),
    ensures
        seq_sum(s.insert(idx, v), f) == seq_sum(s, f) + f(v),
    decreases s.len(),
{
    let ins = s.insert(idx, v);
    if idx == s.len() {
        assert(ins.drop_last() =~= s);
        assert(ins.last() == v);
    } else {
        assert(ins.last() == s.last());
        assert(ins.drop_last() =~= s.drop_last().insert(idx, v));
        lemma_seq_sum_insert(s.drop_last(), idx, v, f);
    }
}

/// Removing index `idx` subtracts `f(s[idx])` from `seq_sum`.
pub proof fn lemma_seq_sum_remove<V>(s: Seq<V>, idx: int, f: spec_fn(V) -> nat)
    requires
        0 <= idx < s.len(),
    ensures
        seq_sum(s, f) == seq_sum(s.remove(idx), f) + f(s[idx]),
    decreases s.len(),
{
    let rem = s.remove(idx);
    if idx == s.len() - 1 {
        assert(rem =~= s.drop_last());
        assert(s.last() == s[idx]);
    } else {
        assert(rem.last() == s.last());
        assert(rem.drop_last() =~= s.drop_last().remove(idx));
        lemma_seq_sum_remove(s.drop_last(), idx, f);
    }
}

/// Swap-removing index `idx` subtracts `f(s[idx])` from `seq_sum`.
pub proof fn lemma_seq_sum_swap_remove<V>(s: Seq<V>, idx: int, f: spec_fn(V) -> nat)
    requires
        0 <= idx < s.len(),
    ensures
        ({
            let res = if idx == s.len() - 1 {
                s.drop_last()
            } else {
                s.update(idx, s.last()).drop_last()
            };
            seq_sum(s, f) == seq_sum(res, f) + f(s[idx])
        }),
{
    if idx == s.len() - 1 {
        assert(s.last() == s[idx]);
    } else {
        let upd = s.update(idx, s.last());
        lemma_seq_sum_update(s, idx, s.last(), f);
        assert(upd.last() == s.last());
        assert(seq_sum(upd, f) == seq_sum(upd.drop_last(), f) + f(s.last()));
    }
}

/// Every element's contribution is bounded above by `seq_sum`.
pub proof fn lemma_seq_sum_at<V>(s: Seq<V>, idx: int, f: spec_fn(V) -> nat)
    requires
        0 <= idx < s.len(),
    ensures
        f(s[idx]) <= seq_sum(s, f),
    decreases s.len(),
{
    if idx < s.len() - 1 {
        lemma_seq_sum_at(s.drop_last(), idx, f);
    }
}

/// Two distinct indices' contributions sum to at most `seq_sum`.
pub proof fn lemma_seq_sum_two_at<V>(s: Seq<V>, i: int, j: int, f: spec_fn(V) -> nat)
    requires
        0 <= i < j < s.len(),
    ensures
        f(s[i]) + f(s[j]) <= seq_sum(s, f),
    decreases s.len(),
{
    if j == s.len() - 1 {
        lemma_seq_sum_at(s.drop_last(), i, f);
    } else {
        lemma_seq_sum_two_at(s.drop_last(), i, j, f);
    }
}

/// Pointwise-equal weight functions produce equal `seq_sum`s.
pub proof fn lemma_seq_sum_ext<V>(s: Seq<V>, f1: spec_fn(V) -> nat, f2: spec_fn(V) -> nat)
    requires
        forall|i: int| 0 <= i < s.len() ==> f1(#[trigger] s[i]) == f2(s[i]),
    ensures
        seq_sum(s, f1) == seq_sum(s, f2),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_seq_sum_ext(s.drop_last(), f1, f2);
        assert(s[s.len() - 1] == s.last());
    }
}

/// Equal-length sequences whose elements have equal weights produce equal `seq_sum`s.
pub proof fn lemma_seq_sum_eq<V>(s1: Seq<V>, s2: Seq<V>, f: spec_fn(V) -> nat)
    requires
        s1.len() == s2.len(),
        forall|i: int| 0 <= i < s1.len() ==> f(#[trigger] s1[i]) == f(#[trigger] s2[i]),
    ensures
        seq_sum(s1, f) == seq_sum(s2, f),
    decreases s1.len(),
{
    if s1.len() > 0 {
        assert forall|i: int| 0 <= i < s1.drop_last().len() implies
            f(#[trigger] s1.drop_last()[i]) == f(#[trigger] s2.drop_last()[i])
        by {
            assert(s1.drop_last()[i] == s1[i]);
            assert(s2.drop_last()[i] == s2[i]);
        };
        lemma_seq_sum_eq(s1.drop_last(), s2.drop_last(), f);
        assert(s1[s1.len() - 1] == s1.last());
        assert(s2[s2.len() - 1] == s2.last());
    }
}

/// A sequence of zero-weight elements sums to zero.
pub proof fn lemma_seq_sum_zero<V>(s: Seq<V>, f: spec_fn(V) -> nat)
    requires
        forall|i: int| 0 <= i < s.len() ==> f(#[trigger] s[i]) == 0,
    ensures
        seq_sum(s, f) == 0,
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_seq_sum_zero(s.drop_last(), f);
        assert(s[s.len() - 1] == s.last());
    }
}

/// Concatenation distributes over `seq_sum`.
pub proof fn lemma_seq_sum_concat<V>(a: Seq<V>, b: Seq<V>, f: spec_fn(V) -> nat)
    ensures
        seq_sum(a + b, f) == seq_sum(a, f) + seq_sum(b, f),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        lemma_seq_sum_concat(a, b.drop_last(), f);
    }
}

/// Reversing a sequence preserves `seq_sum`.
pub proof fn lemma_seq_sum_reverse<V>(s: Seq<V>, r: Seq<V>, f: spec_fn(V) -> nat)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        seq_sum(r, f) == seq_sum(s, f),
    decreases s.len(),
{
    if s.len() > 0 {
        let s_tail = s.subrange(1, s.len() as int);
        let r_init = r.drop_last();
        assert forall|i: int| 0 <= i < s_tail.len() implies r_init[i] == s_tail[s_tail.len() - 1 - i] by {
            assert(r_init[i] == r[i]);
            assert(s_tail[s_tail.len() - 1 - i] == s[s.len() - 1 - i]);
        };
        lemma_seq_sum_reverse(s_tail, r_init, f);
        assert(s =~= Seq::empty().push(s[0]) + s_tail);
        lemma_seq_sum_concat(Seq::empty().push(s[0]), s_tail, f);
        assert(seq_sum(Seq::empty().push(s[0]), f) == f(s[0])) by {
            lemma_seq_sum_push(Seq::empty(), s[0], f);
        };
        assert(r.last() == s[0]);
    }
}

/// Pointwise addition of weight functions distributes over `seq_sum`.
pub proof fn lemma_seq_sum_add<V>(
    s: Seq<V>,
    f1: spec_fn(V) -> nat,
    f2: spec_fn(V) -> nat,
    f12: spec_fn(V) -> nat,
)
    requires
        forall|i: int| 0 <= i < s.len() ==> f12(#[trigger] s[i]) == f1(s[i]) + f2(s[i]),
    ensures
        seq_sum(s, f12) == seq_sum(s, f1) + seq_sum(s, f2),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_seq_sum_add(s.drop_last(), f1, f2, f12);
        assert(s[s.len() - 1] == s.last());
    }
}

/// Pointwise upper bound on weights bounds `seq_sum`.
pub proof fn lemma_seq_sum_le<V>(s: Seq<V>, f1: spec_fn(V) -> nat, f2: spec_fn(V) -> nat)
    requires
        forall|i: int| 0 <= i < s.len() ==> f1(#[trigger] s[i]) <= f2(s[i]),
    ensures
        seq_sum(s, f1) <= seq_sum(s, f2),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_seq_sum_le(s.drop_last(), f1, f2);
        assert(s[s.len() - 1] == s.last());
    }
}

/// Positive `seq_sum` witnesses an element with positive weight.
pub proof fn lemma_seq_sum_pos<V>(s: Seq<V>, f: spec_fn(V) -> nat)
    requires
        seq_sum(s, f) > 0,
    ensures
        exists|i: int| 0 <= i < s.len() && f(#[trigger] s[i]) > 0,
    decreases s.len(),
{
    if s.len() > 0 {
        if f(s.last()) > 0 {
            assert(s[s.len() - 1] == s.last());
        } else {
            lemma_seq_sum_pos(s.drop_last(), f);
            let i = choose|i: int| 0 <= i < s.drop_last().len() && f(s.drop_last()[i]) > 0;
            assert(s[i] == s.drop_last()[i]);
        }
    }
}

} // verus!
