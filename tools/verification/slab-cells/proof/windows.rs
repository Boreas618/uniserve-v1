// The windows of free cells a run of `span` cells can take (`placeable` and `first_free` of
// `lib.rs`): the count `placeable` makes of them, and what taking the lowest one does to it.

use vstd::prelude::*;

verus! {

/// The windows of `span` free cells side by side apart from one another in `s` from cell `i`
/// on, where `carried` free cells end just before `i`: each stretch of free cells holds its
/// length over `span` of them. As `placeable` counts them.
pub open spec fn wins(s: Seq<bool>, i: int, carried: int, span: int) -> int
    decreases s.len() - i,
{
    if i >= s.len() {
        carried / span
    } else if s[i] {
        wins(s, i + 1, carried + 1, span)
    } else {
        carried / span + wins(s, i + 1, 0, span)
    }
}

/// Cells `i..i + span` are all free.
pub open spec fn window(s: Seq<bool>, i: int, span: int) -> bool {
    &&& 0 <= i
    &&& i + span <= s.len()
    &&& forall|j: int| i <= j < i + span ==> #[trigger] s[j]
}

/// The free cells side by side from `i`.
pub open spec fn stretch(s: Seq<bool>, i: int) -> int
    decreases s.len() - i,
{
    if 0 <= i < s.len() && s[i] {
        1 + stretch(s, i + 1)
    } else {
        0
    }
}

pub proof fn lemma_stretch(s: Seq<bool>, i: int)
    requires
        0 <= i <= s.len(),
    ensures
        0 <= stretch(s, i),
        i + stretch(s, i) <= s.len(),
        forall|j: int| i <= j < i + stretch(s, i) ==> #[trigger] s[j],
        i + stretch(s, i) == s.len() || !s[i + stretch(s, i)],
    decreases s.len() - i,
{
    if i < s.len() && s[i] {
        lemma_stretch(s, i + 1);
    }
}

/// The count lies within `0..=carried + cells left`.
pub proof fn lemma_wins_bound(s: Seq<bool>, i: int, carried: int, span: int)
    requires
        1 <= span,
        0 <= carried,
        0 <= i <= s.len(),
    ensures
        0 <= wins(s, i, carried, span) <= carried + (s.len() - i),
    decreases s.len() - i,
{
    vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(carried, 1, span);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(carried, span);
    if i < s.len() {
        if s[i] {
            lemma_wins_bound(s, i + 1, carried + 1, span);
        } else {
            lemma_wins_bound(s, i + 1, 0, span);
        }
    }
}

/// No window anywhere counts none.
pub proof fn lemma_wins_none(s: Seq<bool>, i: int, carried: int, span: int)
    requires
        1 <= span,
        0 <= carried <= i <= s.len(),
        forall|j: int| i - carried <= j < i ==> #[trigger] s[j],
        forall|j: int| !(#[trigger] window(s, j, span)),
    ensures
        wins(s, i, carried, span) == 0,
    decreases s.len() - i,
{
    if carried >= span {
        assert(window(s, i - carried, span));
    }
    vstd::arithmetic::div_mod::lemma_basic_div(carried, span);
    if i < s.len() {
        if s[i] {
            lemma_wins_none(s, i + 1, carried + 1, span);
        } else {
            lemma_wins_none(s, i + 1, 0, span);
        }
    }
}

/// The count reads only the cells from `k` on.
pub proof fn lemma_wins_agree(s: Seq<bool>, t: Seq<bool>, k: int, carried: int, span: int)
    requires
        s.len() == t.len(),
        forall|j: int| k <= j < s.len() ==> s[j] == t[j],
    ensures
        wins(s, k, carried, span) == wins(t, k, carried, span),
    decreases s.len() - k,
{
    if k < s.len() {
        lemma_wins_agree(s, t, k + 1, if s[k] { carried + 1 } else { 0 }, span);
    }
}

/// Free cells carry their count forward.
pub proof fn lemma_wins_free(s: Seq<bool>, k: int, m: int, carried: int, span: int)
    requires
        0 <= k,
        0 <= m,
        k + m <= s.len(),
        forall|j: int| k <= j < k + m ==> #[trigger] s[j],
    ensures
        wins(s, k, carried, span) == wins(s, k + m, carried + m, span),
    decreases m,
{
    if m > 0 {
        lemma_wins_free(s, k + 1, m - 1, carried + 1, span);
    }
}

/// Taken cells after none carried count none.
pub proof fn lemma_wins_taken(s: Seq<bool>, k: int, m: int, span: int)
    requires
        1 <= span,
        0 <= k,
        0 <= m,
        k + m <= s.len(),
        forall|j: int| k <= j < k + m ==> !#[trigger] s[j],
    ensures
        wins(s, k, 0, span) == wins(s, k + m, 0, span),
    decreases m,
{
    if m > 0 {
        vstd::arithmetic::div_mod::lemma_basic_div(0, span);
        lemma_wins_taken(s, k + 1, m - 1, span);
    }
}

/// Before the window taken, the two counts move alike.
proof fn lemma_wins_prefix(s: Seq<bool>, t: Seq<bool>, k: int, carried: int, i: int, span: int)
    requires
        1 <= span,
        0 <= k <= i <= s.len(),
        s.len() == t.len(),
        forall|j: int| 0 <= j < i ==> s[j] == t[j],
        wins(s, i, 0, span) == wins(t, i, 0, span) + 1,
        k == i ==> carried == 0,
        k < i ==> !s[i - 1],
    ensures
        wins(s, k, carried, span) == wins(t, k, carried, span) + 1,
    decreases i - k,
{
    if k < i {
        if s[k] {
            lemma_wins_prefix(s, t, k + 1, carried + 1, i, span);
        } else {
            lemma_wins_prefix(s, t, k + 1, 0, i, span);
        }
    }
}

/// Taking the lowest window takes one window from the count.
pub proof fn lemma_wins_take(s: Seq<bool>, t: Seq<bool>, i: int, span: int)
    requires
        1 <= span,
        window(s, i, span),
        forall|j: int| 0 <= j < i ==> !#[trigger] window(s, j, span),
        t.len() == s.len(),
        forall|j: int| 0 <= j < s.len() ==> #[trigger] t[j] == (s[j] && !(i <= j < i + span)),
    ensures
        wins(t, 0, 0, span) == wins(s, 0, 0, span) - 1,
{
    lemma_stretch(s, i);
    let l = stretch(s, i);
    if l < span {
        assert(!s[i + l]);
    }
    // The window starts a stretch: the cell before it is taken, else a lower window starts there.
    if i > 0 && s[i - 1] {
        assert(window(s, i - 1, span));
    }
    lemma_wins_free(s, i, l, 0, span);
    lemma_wins_taken(t, i, span, span);
    lemma_wins_free(t, i + span, l - span, 0, span);
    let e = i + l;
    let rest = if e < s.len() { wins(s, e + 1, 0, span) } else { 0 };
    if e < s.len() {
        lemma_wins_agree(s, t, e + 1, 0, span);
        assert(!t[e]);
    }
    assert(wins(s, e, l, span) == l / span + rest);
    assert(wins(t, e, l - span, span) == (l - span) / span + rest);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(l - span, span);
    vstd::arithmetic::div_mod::lemma_mod_bound(l - span, span);
    let q = (l - span) / span;
    let r = (l - span) % span;
    assert(l == (q + 1) * span + r) by (nonlinear_arith)
        requires l - span == span * q + r;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(l, span, (l - span) / span + 1, (l - span) % span);
    lemma_wins_prefix(s, t, 0, 0, i, span);
}

} // verus!
