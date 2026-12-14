//! Specification of the context layer: contents and keys, steps in flight, the inductive
//! invariant, the safety properties C1–C16, and one `spec fn` per `Contexts.tla` action.
//!
//! The layer speaks positions only. A request's cell of a block is `Empty`, `Own` (positions
//! private to the request, whose pages the buffer pool places) or `Shared(digest)` (the shared
//! block of the request's group under that digest). Contents are ghost: `Request::pval` holds
//! what the device wrote to a request's private positions, `Shared::val` what a shared block
//! holds. Keys are compared by digest (`keys.rs`, H1).

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::key::Key;

#[cfg(verus_keep_ghost)]
use super::keys::*;
use super::types::Contexts;
#[cfg(verus_keep_ghost)]
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Positions, contents and keys (0-based positions; block k holds k*B .. (k+1)*B)
// ---------------------------------------------------------------------------

pub open(crate) spec fn block_of(i: int, b: int) -> int {
    i / b
}

pub open(crate) spec fn slot_of(i: int, b: int) -> int {
    i % b
}

/// Whether a context with `window` still reads position `i` of a request holding `n`.
pub open(crate) spec fn reads_pos(window: nat, n: nat, i: nat) -> bool {
    window == 0 || i + window >= n
}

/// The content of position `i` of an appended context over the tokens `s`: the prefix through
/// it and the `after` tokens past it, or with `content` its own token (`PosContent`).
pub open(crate) spec fn pos_content(
    computation: Key,
    c: nat,
    by_content: bool,
    after: nat,
    s: Seq<Token>,
    i: int,
) -> SpecContent {
    if by_content {
        SpecContent { computation, ctx: c, tokens: seq![s[i]] }
    } else {
        SpecContent { computation, ctx: c, tokens: s.subrange(0, i + 1 + after) }
    }
}

/// What a drafter's chain leaves past a step's bound (`Draft`): no position's content.
pub open(crate) spec fn draft_content(computation: Key, c: nat) -> SpecContent {
    SpecContent { computation, ctx: c, tokens: Seq::empty() }
}

/// The value of an overwritten context after the first `d` tokens of `s` (`StateAt`).
pub open(crate) spec fn state_at(computation: Key, c: nat, s: Seq<Token>, d: int) -> SpecContent {
    SpecContent { computation, ctx: c, tokens: s.subrange(0, d) }
}

/// The preimage of block `k`'s key (`BlockKey`): with `content` its own tokens, else the
/// prefix through it and the `after` tokens past it.
pub open(crate) spec fn block_key_spec(
    computation: Key,
    c: nat,
    by_content: bool,
    after: nat,
    s: Seq<Token>,
    k: int,
    b: int,
) -> SpecKey {
    if by_content {
        SpecKey { computation, ctx: c, form: KeyForm::Content, tokens: s.subrange(k * b, (k + 1) * b) }
    } else {
        SpecKey { computation, ctx: c, form: KeyForm::Prefix, tokens: s.subrange(0, (k + 1) * b + after) }
    }
}

/// The preimage of the key of a snapshot at depth `d` (`SnapKey`).
pub open(crate) spec fn snap_key_spec(computation: Key, c: nat, s: Seq<Token>, d: int) -> SpecKey {
    SpecKey { computation, ctx: c, form: KeyForm::Snapshot, tokens: s.subrange(0, d) }
}

/// The preimage of the key of the tail at depth `e`, inside a block (`TailKey`): the prefix
/// through `e`. Only a context with neither `content` nor `after` keeps a tail
/// (`spec_tail_capable`), so the prefix names every position the tail holds.
pub open(crate) spec fn tail_key_spec(computation: Key, c: nat, s: Seq<Token>, e: int) -> SpecKey {
    SpecKey { computation, ctx: c, form: KeyForm::Tail, tokens: s.subrange(0, e) }
}

/// The positions a tail over `len` tokens holds in its block: `((len - 1) % b) + 1`.
pub open(crate) spec fn tail_slots(len: int, b: int) -> int {
    (len - 1) % b + 1
}

/// What a tail at depth `e` of the record `s` holds, its block starting at `d`: the content of
/// each position of `[d, e)`, nothing past them.
pub open(crate) spec fn tail_val(computation: Key, c: nat, s: Seq<Token>, d: int, e: int, b: nat) -> Seq<Option<SpecContent>> {
    Seq::new(b, |j: int| if j < e - d { Some(pos_content(computation, c, false, 0, s, d + j)) } else { None })
}

/// What a key names: the content every block under it holds (`KeyContent`). A prefix key's
/// tokens reach `after` past its block, so slot `j` holds the prefix ending `b - j - 1` tokens
/// before the key's last. A tail holds the positions past its last full block, the slots past
/// them nothing.
pub open(crate) spec fn key_content(key: SpecKey, b: nat) -> Seq<Option<SpecContent>> {
    Seq::new(
        b,
        |j: int| match key.form {
            KeyForm::Content => Some(SpecContent { computation: key.computation, ctx: key.ctx, tokens: seq![key.tokens[j]] }),
            KeyForm::Prefix => Some(
                SpecContent {
                    computation: key.computation,
                    ctx: key.ctx,
                    tokens: key.tokens.subrange(0, key.tokens.len() - b + j + 1),
                }
            ),
            KeyForm::Snapshot => if j == 0 {
                Some(SpecContent { computation: key.computation, ctx: key.ctx, tokens: key.tokens })
            } else {
                None
            },
            KeyForm::Tail => if j < tail_slots(key.tokens.len() as int, b as int) {
                Some(
                    SpecContent {
                        computation: key.computation,
                        ctx: key.ctx,
                        tokens: key.tokens.subrange(
                            0,
                            key.tokens.len() - tail_slots(key.tokens.len() as int, b as int) + j + 1,
                        ),
                    }
                )
            } else {
                None
            },
        },
    )
}

pub open(crate) spec fn blank_val(b: nat) -> Seq<Option<SpecContent>> {
    Seq::new(b, |_j: int| None)
}

pub open(crate) spec fn live_val_seq(b: nat, v: SpecContent) -> Seq<Option<SpecContent>> {
    Seq::new(b, |j: int| if j == 0 { Some(v) } else { None })
}

/// Whether block `k` holds some position of `base .. top` (`StepIndices`).
pub open(crate) spec fn step_index(k: int, base: int, top: int, b: int) -> bool {
    k * b < top && (k + 1) * b > base
}

/// The form of an appended context's block keys.
pub open(crate) spec fn append_form(by_content: bool) -> KeyForm {
    if by_content { KeyForm::Content } else { KeyForm::Prefix }
}

pub(crate) proof fn lemma_block_key_content_match(
    computation: Key,
    c: nat,
    by_content: bool,
    after: nat,
    s: Seq<Token>,
    k: int,
    b: int,
)
    requires
        b >= 1,
        k >= 0,
        (k + 1) * b + after <= s.len(),
        by_content ==> after == 0,
    ensures
        forall|j: int| 0 <= j < b ==>
            (#[trigger] key_content(block_key_spec(computation, c, by_content, after, s, k, b), b as nat)[j])
                == Some(pos_content(computation, c, by_content, after, s, k * b + j)),
{
    let key = block_key_spec(computation, c, by_content, after, s, k, b);
    let kc = key_content(key, b as nat);
    assert(k * b >= 0) by (nonlinear_arith) requires k >= 0, b >= 1;
    assert(k * b + b == (k + 1) * b) by (nonlinear_arith) requires k >= 0, b >= 1;
    assert forall|j: int| 0 <= j < b implies
        kc[j] == Some(pos_content(computation, c, by_content, after, s, k * b + j))
    by {
        if by_content {
            assert(key.tokens[j] == s[k * b + j]);
        } else {
            assert(key.tokens.len() == (k + 1) * b + after);
            assert(key.tokens.len() - b + j + 1 == k * b + j + 1 + after);
            assert(key.tokens.subrange(0, k * b + j + 1 + after) =~= s.subrange(0, k * b + j + 1 + after));
        }
    };
}

// ---------------------------------------------------------------------------
// Steps in flight
// ---------------------------------------------------------------------------

/// Sum of reserved `bound` across a sequence of in-flight steps (`Contexts.tla` `SumBounds`).
pub open(crate) spec fn spec_sum_bounds(steps: Seq<Step>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        spec_sum_bounds(steps.drop_last()) + steps.last().bound as nat
    }
}

/// Length of the leading forwarded prefix of `steps` (`Contexts.tla` `LastRan`).
pub open(crate) spec fn spec_ran_count(steps: Seq<Step>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else if steps.last().forwarded {
        steps.len()
    } else {
        spec_ran_count(steps.drop_last())
    }
}

/// Length of the leading placed prefix of `steps`: the index of the oldest unplaced step
/// (`Contexts.tla` `Least(Placing(r))`).
pub open(crate) spec fn spec_placed_count(steps: Seq<Step>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else if steps.last().placed {
        steps.len()
    } else {
        spec_placed_count(steps.drop_last())
    }
}

/// Highest position reserved by `req`'s steps (`Contexts.tla` `Upper`).
pub open(crate) spec fn spec_upper(req: Request) -> int {
    req.n as int + spec_sum_bounds(req.steps@) as int
}

/// Highest position reserved by `req`'s steps in an appended context of `ahead`
/// (`Contexts.tla` `UpperC`).
pub open(crate) spec fn spec_upper_c(req: Request, ahead: nat) -> int {
    spec_upper(req) + if req.steps@.len() > 0 { ahead as int } else { 0 }
}

/// Device committed position for `req` (`Contexts.tla` `DevN`).
pub open(crate) spec fn spec_dev_n(req: Request) -> int {
    let rc = spec_ran_count(req.steps@);
    if rc == 0 {
        req.n as int
    } else {
        req.steps@[(rc - 1) as int].committed_pos as int
    }
}

/// Device token record for `req` (`Contexts.tla` `DevRec`).
pub open(crate) spec fn spec_dev_rec(req: Request) -> Seq<Token> {
    let rc = spec_ran_count(req.steps@);
    if rc == 0 {
        req.rec@
    } else {
        req.steps@[(rc - 1) as int].record@
    }
}

/// The record the step before step `j` leaves (`req.rec` for the oldest).
pub open(crate) spec fn spec_prev_record(req: Request, j: int) -> Seq<Token> {
    if j == 0 { req.rec@ } else { req.steps@[j - 1].record@ }
}

/// The committed position the step before step `j` leaves (`req.n` for the oldest).
pub open(crate) spec fn spec_prev_n(req: Request, j: int) -> int {
    if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int }
}

/// Highest position written in an appended context of `ahead` by `kept` or any forwarded
/// step in `rest` (`Contexts.tla` `written`).
pub open(crate) spec fn spec_written_max(kept: int, rest: Seq<Step>, ahead: nat) -> int
    decreases rest.len(),
{
    if rest.len() == 0 {
        kept
    } else {
        let prev = spec_written_max(kept, rest.drop_last(), ahead);
        if rest.last().forwarded && (rest.last().top as int) + (ahead as int) > prev {
            rest.last().top as int + ahead as int
        } else {
            prev
        }
    }
}

/// The index of the lowest `Free` slot at or past `i`, or `reqs.len()` when none.
pub open(crate) spec fn spec_first_free(reqs: Seq<Request>, i: int) -> int
    decreases reqs.len() - i,
{
    if i >= reqs.len() || i < 0 {
        reqs.len() as int
    } else if reqs[i].state == RequestState::Free {
        i
    } else {
        spec_first_free(reqs, i + 1)
    }
}

pub(crate) proof fn lemma_written_max_props(kept: int, rest: Seq<Step>, ahead: nat)
    ensures
        spec_written_max(kept, rest, ahead) >= kept,
        forall|j: int| 0 <= j < rest.len() && rest[j].forwarded ==>
            (rest[j].top as int) + (ahead as int) <= spec_written_max(kept, rest, ahead),
    decreases rest.len(),
{
    if rest.len() > 0 {
        let p = rest.drop_last();
        lemma_written_max_props(kept, p, ahead);
        assert forall|j: int| 0 <= j < rest.len() && rest[j].forwarded implies
            (rest[j].top as int) + (ahead as int) <= spec_written_max(kept, rest, ahead)
        by {
            if j < rest.len() - 1 {
                assert(rest[j] == p[j]);
            } else {
                assert(rest[j] == rest.last());
            }
        };
    }
}

pub(crate) proof fn lemma_placed_count_props(steps: Seq<Step>)
    requires
        forall|i: int, j: int| 0 <= j < i < steps.len() && steps[i].placed ==> steps[j].placed,
    ensures
        spec_placed_count(steps) <= steps.len(),
        forall|j: int| 0 <= j < spec_placed_count(steps) as int ==> steps[j].placed,
        forall|j: int| spec_placed_count(steps) as int <= j < steps.len() ==> !steps[j].placed,
    decreases steps.len(),
{
    if steps.len() > 0 {
        if steps.last().placed {
            assert forall|j: int| 0 <= j < steps.len() implies steps[j].placed by {
                if j < steps.len() - 1 {
                    assert(steps[steps.len() - 1].placed);
                }
            };
        } else {
            let p = steps.drop_last();
            assert forall|i: int, j: int| 0 <= j < i < p.len() && p[i].placed implies p[j].placed by {
                assert(p[i] == steps[i] && p[j] == steps[j]);
            };
            lemma_placed_count_props(p);
            assert forall|j: int| 0 <= j < spec_placed_count(steps) as int implies steps[j].placed by {
                assert(steps[j] == p[j]);
            };
            assert forall|j: int| spec_placed_count(steps) as int <= j < steps.len() implies !steps[j].placed by {
                if j < steps.len() - 1 {
                    assert(steps[j] == p[j]);
                } else {
                    assert(steps[j] == steps.last());
                }
            };
        }
    }
}

pub(crate) proof fn lemma_sum_bounds_push(steps: Seq<Step>, s: Step)
    ensures
        spec_sum_bounds(steps.push(s)) == spec_sum_bounds(steps) + s.bound as nat,
{
    assert(steps.push(s).drop_last() =~= steps);
}

pub(crate) proof fn lemma_sum_bounds_tail(steps: Seq<Step>)
    requires
        steps.len() > 0,
    ensures
        spec_sum_bounds(steps)
            == steps[0].bound as nat + spec_sum_bounds(steps.subrange(1, steps.len() as int)),
    decreases steps.len(),
{
    let n = steps.len() as int;
    if n == 1 {
        assert(steps.drop_last() =~= Seq::empty());
        assert(steps.subrange(1, 1) =~= Seq::empty());
    } else {
        let p = steps.drop_last();
        lemma_sum_bounds_tail(p);
        let tail = steps.subrange(1, n);
        assert(tail.drop_last() =~= p.subrange(1, n - 1));
        assert(tail.last() == steps.last());
        assert(p[0] == steps[0]);
    }
}

pub(crate) proof fn lemma_sum_bounds_update(steps: Seq<Step>, idx: int, s: Step)
    requires
        0 <= idx < steps.len(),
        s.bound == steps[idx].bound,
    ensures
        spec_sum_bounds(steps.update(idx, s)) == spec_sum_bounds(steps),
    decreases steps.len(),
{
    let u = steps.update(idx, s);
    let n = steps.len() as int;
    if idx == n - 1 {
        assert(u.drop_last() =~= steps.drop_last());
        assert(u.last().bound == steps.last().bound);
    } else {
        assert(u.drop_last() =~= steps.drop_last().update(idx, s));
        assert(u.last() == steps.last());
        lemma_sum_bounds_update(steps.drop_last(), idx, s);
    }
}

pub(crate) proof fn lemma_sum_bounds_subrange_mono(steps: Seq<Step>, i: int, j: int)
    requires
        0 <= i <= j <= steps.len(),
    ensures
        spec_sum_bounds(steps.subrange(0, i)) <= spec_sum_bounds(steps.subrange(0, j)),
    decreases j - i,
{
    if i < j {
        lemma_sum_bounds_subrange_mono(steps, i, j - 1);
        assert(steps.subrange(0, j).drop_last() =~= steps.subrange(0, j - 1));
    }
}

pub(crate) proof fn lemma_ran_count_props(steps: Seq<Step>)
    requires
        forall|i: int, j: int| 0 <= j < i < steps.len() && steps[i].forwarded ==> steps[j].forwarded,
    ensures
        spec_ran_count(steps) <= steps.len(),
        forall|j: int| 0 <= j < spec_ran_count(steps) as int ==> steps[j].forwarded,
        forall|j: int| spec_ran_count(steps) as int <= j < steps.len() ==> !steps[j].forwarded,
        (spec_ran_count(steps) == 0) <==> (steps.len() == 0 || !steps[0].forwarded),
    decreases steps.len(),
{
    if steps.len() > 0 {
        if steps.last().forwarded {
            assert(spec_ran_count(steps) == steps.len());
            assert forall|j: int| 0 <= j < steps.len() implies steps[j].forwarded by {
                if j < steps.len() - 1 {
                    assert(steps[steps.len() - 1].forwarded);
                }
            };
        } else {
            let p = steps.drop_last();
            assert forall|i: int, j: int| 0 <= j < i < p.len() && p[i].forwarded implies p[j].forwarded by {
                assert(p[i] == steps[i] && p[j] == steps[j]);
            };
            lemma_ran_count_props(p);
            assert forall|j: int| 0 <= j < spec_ran_count(steps) as int implies steps[j].forwarded by {
                assert(steps[j] == p[j]);
            };
            assert forall|j: int| spec_ran_count(steps) as int <= j < steps.len() implies !steps[j].forwarded by {
                if j < steps.len() - 1 {
                    assert(steps[j] == p[j]);
                } else {
                    assert(steps[j] == steps.last());
                }
            };
        }
    }
}

pub(crate) proof fn lemma_ran_count_push_unfwd(steps: Seq<Step>, s: Step)
    requires
        !s.forwarded,
    ensures
        spec_ran_count(steps.push(s)) == spec_ran_count(steps),
{
    assert(steps.push(s).drop_last() =~= steps);
}

pub(crate) proof fn lemma_ran_count_update_fwd(steps: Seq<Step>, idx: int, s: Step)
    requires
        forall|i: int, j: int| 0 <= j < i < steps.len() && steps[i].forwarded ==> steps[j].forwarded,
        idx == spec_ran_count(steps) as int,
        0 <= idx < steps.len(),
        s.forwarded,
    ensures
        spec_ran_count(steps.update(idx, s)) == (idx + 1) as nat,
        forall|i: int, j: int|
            0 <= j < i < steps.update(idx, s).len() && steps.update(idx, s)[i].forwarded
                ==> steps.update(idx, s)[j].forwarded,
    decreases steps.len() - idx,
{
    lemma_ran_count_props(steps);
    let u = steps.update(idx, s);
    let n = steps.len() as int;
    assert forall|i: int, j: int| 0 <= j < i < n && u[i].forwarded implies u[j].forwarded by {
        if i == idx {
            assert(0 <= j < idx);
            assert(steps[j].forwarded);
        } else if i < idx {
            assert(steps[j].forwarded);
        } else {
            assert(!steps[i].forwarded);
        }
    };
    if idx == n - 1 {
        assert(u.last().forwarded);
    } else {
        assert(!u.last().forwarded);
        assert(u.drop_last() =~= steps.drop_last().update(idx, s));
        lemma_ran_count_props(steps.drop_last());
        assert(spec_ran_count(steps.drop_last()) == idx as nat);
        lemma_ran_count_update_fwd(steps.drop_last(), idx, s);
    }
}

pub(crate) proof fn lemma_ran_count_tail_fwd(steps: Seq<Step>)
    requires
        steps.len() > 0,
        steps[0].forwarded,
        forall|i: int, j: int| 0 <= j < i < steps.len() && steps[i].forwarded ==> steps[j].forwarded,
    ensures
        spec_ran_count(steps) >= 1,
        spec_ran_count(steps.subrange(1, steps.len() as int)) == (spec_ran_count(steps) - 1) as nat,
    decreases steps.len(),
{
    lemma_ran_count_props(steps);
    let n = steps.len() as int;
    let tail = steps.subrange(1, n);
    if n == 1 {
        assert(tail =~= Seq::empty());
    } else if steps.last().forwarded {
        assert(tail.last().forwarded);
    } else {
        assert(!tail.last().forwarded);
        assert(tail.drop_last() =~= steps.drop_last().subrange(1, n - 1));
        lemma_ran_count_tail_fwd(steps.drop_last());
    }
}

pub open(crate) spec fn add_prefixes(ever: Set<Seq<Token>>, s: Seq<Token>, m: nat) -> Set<Seq<Token>>
    decreases m,
{
    if m == 0 {
        ever
    } else {
        add_prefixes(ever, s, (m - 1) as nat).insert(s.subrange(0, m as int))
    }
}

pub(crate) proof fn lemma_add_prefixes_props(ever: Set<Seq<Token>>, s: Seq<Token>, m: nat)
    ensures
        forall|p: Seq<Token>| ever.contains(p) ==> add_prefixes(ever, s, m).contains(p),
        forall|d: int| 1 <= d <= m as int ==> add_prefixes(ever, s, m).contains(s.subrange(0, d)),
    decreases m,
{
    if m > 0 {
        lemma_add_prefixes_props(ever, s, (m - 1) as nat);
    }
}

pub open(crate) spec fn idx_seq(n: nat) -> Seq<int> {
    Seq::new(n, |i: int| i)
}

pub open(crate) spec fn idx_range(n: nat) -> Set<int> {
    idx_seq(n).to_set()
}

pub(crate) proof fn lemma_idx_range_finite(n: nat)
    ensures
        forall|i: int| #[trigger] idx_range(n).contains(i) <==> 0 <= i < n as int,
        idx_range(n).len() == n,
    decreases n,
{
    if n == 0 {
        assert(idx_range(0) =~= Set::<int>::empty());
    } else {
        let prev = (n - 1) as nat;
        lemma_idx_range_finite(prev);
        let s = idx_seq(n);
        assert(!idx_range(prev).contains(prev as int));
        assert(idx_range(n) =~= idx_range(prev).insert(prev as int)) by {
            assert forall|x: int| idx_range(n).contains(x) <==> idx_range(prev).insert(prev as int).contains(x) by {
                if idx_range(n).contains(x) {
                    let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
                    assert(x == k);
                    if k < prev as int {
                        assert(idx_seq(prev)[k] == x);
                    }
                }
                if idx_range(prev).insert(prev as int).contains(x) {
                    if x == prev as int {
                        assert(s[prev as int] == x);
                    } else {
                        assert(s[x] == x);
                    }
                }
            };
        };
    }
}

pub(crate) proof fn lemma_div_mod_bounds(i: int, b: int, max_len: int, num_indices: int)
    requires
        b >= 1,
        max_len >= 1,
        num_indices == (max_len + b - 1) / b,
        0 <= i < max_len,
    ensures
        0 <= block_of(i, b) < num_indices,
        0 <= slot_of(i, b) < b,
        block_of(i, b) * b + slot_of(i, b) == i,
        block_of(i, b) * b <= i < (block_of(i, b) + 1) * b,
{
    assert(i == (i / b) * b + (i % b)) by (nonlinear_arith)
        requires b >= 1, i >= 0;
    assert(0 <= i % b < b) by (nonlinear_arith)
        requires b >= 1, i >= 0;
    assert(0 <= i / b) by (nonlinear_arith)
        requires b >= 1, i >= 0;
    assert((i / b) * b <= i && i < (i / b + 1) * b) by (nonlinear_arith)
        requires b >= 1, i >= 0, i == (i / b) * b + (i % b), 0 <= i % b < b;
    assert(i / b < num_indices) by (nonlinear_arith)
        requires b >= 1, max_len >= 1, 0 <= i < max_len, num_indices == (max_len + b - 1) / b;
}

pub(crate) proof fn lemma_block_slot_roundtrip(k: int, j: int, b: int)
    requires
        b >= 1,
        k >= 0,
        0 <= j < b,
    ensures
        block_of(k * b + j, b) == k,
        slot_of(k * b + j, b) == j,
        k * b <= k * b + j < (k + 1) * b,
{
    assert((k * b + j) / b == k && (k * b + j) % b == j) by (nonlinear_arith)
        requires b >= 1, k >= 0, 0 <= j < b;
    assert(k * b <= k * b + j && k * b + j < (k + 1) * b) by (nonlinear_arith)
        requires b >= 1, k >= 0, 0 <= j < b;
}

// ---------------------------------------------------------------------------
// The state's invariant and the safety properties C1–C16
// ---------------------------------------------------------------------------

/// Every private position, value and shared reference of `req` is gone (`Empty`, `NoLive`).
pub open(crate) spec fn spec_cells_released(req: Request, b: nat) -> bool {
    &&& forall|c: int, k: int| 0 <= c < req.tab@.len() && 0 <= k < req.tab@[c]@.len() ==>
        (#[trigger] req.tab@[c]@[k]) == Cell::Empty
    &&& forall|c: int, k: int| 0 <= c < req.pval@.len() && 0 <= k < req.pval@[c].len() ==>
        (#[trigger] req.pval@[c][k]) =~= blank_val(b)
    &&& forall|c: int| 0 <= c < req.live@.len() ==> !(#[trigger] req.live@[c])
    &&& forall|c: int| 0 <= c < req.lval@.len() ==> (#[trigger] req.lval@[c]).is_none()
}

/// The cells of `req` have the layer's shape: `nc` contexts of `ni` blocks of `b` slots.
pub open(crate) spec fn spec_req_shape(req: Request, nc: int, ni: int, b: nat) -> bool {
    &&& req.tab@.len() == nc
    &&& forall|c: int| 0 <= c < nc ==> (#[trigger] req.tab@[c])@.len() == ni
    &&& req.live@.len() == nc
    &&& req.pval@.len() == nc
    &&& forall|c: int| 0 <= c < nc ==> (#[trigger] req.pval@[c]).len() == ni
    &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> (#[trigger] req.pval@[c][k]).len() == b
    &&& req.lval@.len() == nc
}

/// `req.chain` holds the chain values of every block prefix of its record.
pub open(crate) spec fn spec_chain_ok(req: Request, b: nat) -> bool {
    &&& req.chain@.len() == (req.rec@.len() as int) / (b as int) + 1
    &&& forall|k: int| 0 <= k < req.chain@.len() ==>
        (#[trigger] req.chain@[k]).0@ == spec_chain(req.salt@, req.rec@, req.inputs@, k as nat, b)
}

impl Contexts {
    pub open(crate) spec fn spec_block_size(&self) -> usize {
        self.block_size
    }

    pub open(crate) spec fn spec_max_len(&self) -> usize {
        self.max_len
    }

    pub open(crate) spec fn spec_max_bound(&self) -> usize {
        self.max_bound
    }

    pub open(crate) spec fn spec_max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    pub open(crate) spec fn spec_max_ahead(&self) -> usize {
        self.max_ahead
    }

    pub open(crate) spec fn spec_num_indices(&self) -> usize {
        self.num_indices
    }

    pub open(crate) spec fn spec_decls(&self) -> Seq<ContextDecl> {
        self.decls@
    }

    pub open(crate) spec fn spec_groups(&self) -> nat {
        self.shared@.len()
    }

    pub open(crate) spec fn spec_reqs(&self) -> Seq<Request> {
        self.reqs@
    }

    pub open(crate) spec fn spec_computation(&self) -> Key {
        self.computation
    }

    pub open(crate) spec fn spec_ever(&self) -> Set<Seq<Token>> {
        self.ever@
    }

    /// Whether group `g` knows a shared block under digest `d`.
    pub open(crate) spec fn has(&self, g: int, d: Key) -> bool {
        0 <= g < self.shared@.len() && self.shared@[g].map_view().contains_key(d)
    }

    /// The shared block of group `g` under digest `d`.
    pub open(crate) spec fn entry(&self, g: int, d: Key) -> Shared {
        self.shared@[g].map_view()[d]
    }

    /// Whether group `g` knows a shared block under the digest `bytes` (`Found`).
    pub open(crate) spec fn found(&self, g: int, bytes: Seq<u8>) -> bool {
        exists|d: Key| d.0@ == bytes && #[trigger] self.has(g, d)
    }

    /// Whether group `g` knows a readable (unfenced) shared block under digest `d`.
    pub open(crate) spec fn readable(&self, g: int, d: Key) -> bool {
        self.has(g, d) && !self.entry(g, d).fenced
    }

    /// Whether group `g` knows a readable (unfenced) shared block under digest `bytes`.
    pub open(crate) spec fn found_readable(&self, g: int, bytes: Seq<u8>) -> bool {
        exists|d: Key| d.0@ == bytes && #[trigger] self.readable(g, d)
    }

    /// Whether group `g` knows a tail shared block (`KeyForm::Tail`) under the digest `bytes`.
    pub open(crate) spec fn found_tail(&self, g: int, bytes: Seq<u8>) -> bool {
        exists|d: Key| d.0@ == bytes && #[trigger] self.has(g, d) && self.entry(g, d).form == KeyForm::Tail
    }

    /// Whether group `g` knows a readable (unfenced) tail block (`KeyForm::Tail`) under `bytes`.
    pub open(crate) spec fn found_readable_tail(&self, g: int, bytes: Seq<u8>) -> bool {
        exists|d: Key| d.0@ == bytes && #[trigger] self.readable(g, d) && self.entry(g, d).form == KeyForm::Tail
    }

    /// Whether request `r` holds the shared block under digest `d` (`Holds`).
    pub open(crate) spec fn holds(&self, r: int, d: Key) -> bool {
        exists|c: int, k: int|
            0 <= c < self.decls@.len()
            && 0 <= k < self.num_indices as int
            && #[trigger] self.reqs@[r].tab@[c]@[k] == Cell::Shared(d)
    }

    pub open(crate) spec fn has_overwritten_spec(&self) -> bool {
        exists|c: int| 0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite
    }

    /// A declaration the layer can run: an overwritten context declares neither `ahead`, nor
    /// `after`, nor `content`; a `content` context no `after`; `after` is `0` or `1` (a step
    /// chooses one token past its last position); `ahead` is within the layer's indices.
    pub open(crate) spec fn decl_ok(&self, d: ContextDecl) -> bool {
        &&& d.after <= 1
        &&& d.ahead <= self.max_ahead
        &&& d.kind == Kind::Overwrite ==> (d.ahead == 0 && d.after == 0 && !d.by_content)
        &&& d.by_content ==> d.after == 0
    }

    pub open(crate) spec fn config_wf(&self) -> bool {
        let b = self.block_size as int;
        &&& self.block_size >= 1
        &&& self.max_len >= 1
        &&& self.max_bound >= 1
        &&& self.max_in_flight >= 1
        &&& (self.max_len as int) + (self.max_ahead as int) + b <= usize::MAX as int
        &&& self.num_indices as int == ((self.max_len as int) + (self.max_ahead as int) + b - 1) / b
        &&& (self.num_indices as int) * b <= usize::MAX as int
        &&& (self.num_indices as int) * b >= (self.max_len as int) + (self.max_ahead as int)
        &&& tier_wf(self.tier)
        &&& self.shared@.len() >= 1
        &&& forall|g: int| 0 <= g < self.shared@.len() ==> (#[trigger] self.shared@[g]).wf()
        &&& forall|c: int| 0 <= c < self.decls@.len() ==> self.decl_ok(#[trigger] self.decls@[c])
        &&& forall|r: int| 0 <= r < self.reqs@.len() ==> {
            let req = #[trigger] self.reqs@[r];
            &&& (req.group as int) < self.shared@.len()
            &&& spec_req_shape(req, self.decls@.len() as int, self.num_indices as int, self.block_size as nat)
            &&& req.state != RequestState::Free ==> {
                &&& req.rec@.len() >= 1
                &&& spec_chain_ok(req, self.block_size as nat)
            }
        }
    }

    /// C3 (Keyed), C4 (Snapshotted), C10 (Published) over the shared blocks the layer knows,
    /// and the uniqueness of the identities the buffer pool named.
    pub open(crate) spec fn shared_inv(&self) -> bool {
        &&& forall|g: int, d: Key| #[trigger] self.has(g, d) ==> {
            let e = self.entry(g, d);
            &&& e.val@.len() == self.block_size as int
            &&& e.val@ =~= key_content(e.spec_key(), self.block_size as nat)
            &&& e.form != KeyForm::Content ==> self.ever@.contains(e.tokens@)
        }
        &&& forall|g1: int, d1: Key, g2: int, d2: Key|
            #[trigger] self.has(g1, d1) && #[trigger] self.has(g2, d2)
            && self.entry(g1, d1).id.is_some()
            && self.entry(g1, d1).id == self.entry(g2, d2).id ==> g1 == g2 && d1 == d2
    }

    pub open(crate) spec fn req_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() ==> {
            let req = #[trigger] self.reqs@[r];
            let b = self.block_size as int;
            &&& (req.state == RequestState::Waiting || req.state == RequestState::Running)
                ==> req.rec@.len() < self.max_len as int
            &&& req.state != RequestState::Running ==> {
                &&& req.n == 0
                &&& req.steps@.len() == 0
                &&& spec_cells_released(req, self.block_size as nat)
            }
            &&& req.state == RequestState::Running ==> {
                &&& (req.n as int) < req.rec@.len()
                &&& (req.n as int) < self.max_len as int
                &&& req.steps@.len() <= self.max_in_flight as nat
                &&& spec_upper(req) <= self.max_len as int
                &&& forall|c: int| 0 <= c < self.decls@.len() ==> {
                    let d = #[trigger] self.decls@[c];
                    &&& d.kind == Kind::Append ==> !req.live@[c] && req.lval@[c].is_none()
                    &&& d.kind == Kind::Overwrite ==> req.live@[c] && req.lval@[c].is_some()
                }
                &&& forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                    match #[trigger] req.tab@[c]@[k] {
                        Cell::Empty => true,
                        // C12 Released: a private position lies in the reservation. C13 Filled:
                        // a private block of a request that writes lies within the committed
                        // positions only as a duplicate a commit handed the pool under its
                        // published key (a commit publishes the other blocks it fills); a
                        // request that writes nothing keeps the blocks it fills as its own.
                        Cell::Own => self.decls@[c].kind == Kind::Append
                            && k * b < spec_upper_c(req, self.decls@[c].ahead as nat)
                            && spec_filled_cell(*self, req, c, k),
                        // C5 Isolated: a held shared block is one of the request's group; an
                        // appended one holds committed positions only. Windowed: no appended
                        // block the window passed is held (a commit drops what its window
                        // passes), so the cells a commit changes start at `n - window`.
                        Cell::Shared(d) => self.has(req.group as int, d)
                            && (self.decls@[c].kind == Kind::Append ==> {
                                &&& (k + 1) * b <= req.n as int
                                &&& self.decls@[c].window == 0
                                    || (k + 1) * b + (self.decls@[c].window as int) > req.n as int
                            }),
                    }
                // C5 Isolated: a step writes only private positions of its own request.
                &&& forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
                    && #[trigger] req.tab@[c]@[k] != Cell::Own ==> req.pval@[c][k] =~= blank_val(self.block_size as nat)
            }
        }
    }

    #[verifier::opaque]
    pub open(crate) spec fn step_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            let b = self.block_size as int;
            // C9 Reserved: every position past the committed ones through the steps' bounds
            // and each context's `ahead` lies in a private block of the request.
            &&& forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, spec_upper_c(req, self.decls@[c].ahead as nat), b) ==>
                #[trigger] req.tab@[c]@[k] == Cell::Own
            &&& forall|i: int, j: int|
                0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
            &&& forall|i: int, j: int|
                0 <= j < i < req.steps@.len() && req.steps@[i].placed ==> req.steps@[j].placed
            &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
                let s = #[trigger] req.steps@[j];
                let prev_rec = spec_prev_record(req, j);
                &&& 1 <= s.bound <= self.max_len
                // A reservation the pool has not placed asked for positions through `asked`,
                // past the `bound` it reserved, within the length limit.
                &&& !s.placed ==> s.bound <= s.asked && s.asked <= self.max_len
                // C6 Placement: a step runs only over positions the pool placed.
                &&& s.forwarded ==> s.placed
                &&& !s.forwarded ==> s.out@.len() == 0
                &&& s.forwarded ==> {
                    &&& s.base as int == spec_prev_n(req, j)
                    &&& s.top as int == s.base as int + s.bound as int
                    &&& s.base < s.committed_pos
                    &&& s.committed_pos <= s.top
                    &&& s.inputs@.len() == s.top as int + 1
                    &&& s.record@ =~= prev_rec + s.out@
                    &&& (s.committed_pos as int) < s.record@.len()
                    &&& s.record@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
                }
            }
        }
    }

    #[verifier::opaque]
    pub open(crate) spec fn content_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            let b = self.block_size as int;
            // A private position through the device's progress holds the content of the
            // device's record.
            &&& forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && #[trigger] req.tab@[c]@[block_of(i, b)] == Cell::Own ==>
                req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                    self.computation,
                    c as nat,
                    self.decls@[c].by_content,
                    self.decls@[c].after as nat,
                    drec,
                    i,
                ))
            // A shared block the request maps is the one whose digest is the digest of the
            // request's own key for it (H1: of the request's own prefix).
            &&& forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == spec_block_digest(
                        self.computation,
                        c as nat,
                        self.decls@[c].by_content,
                        self.decls@[c].after as nat,
                        req.salt@,
                        req.rec@, req.inputs@,
                        k,
                        self.block_size as nat,
                    ),
                    _ => true,
                }
            &&& forall|c: int|
                0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite ==>
                #[trigger] req.lval@[c] == Some(state_at(self.computation, c as nat, drec, dn))
        }
    }

    /// The snapshots a running request holds: a snapshot cell of an overwritten context at
    /// index `k` lies at a committed block boundary, `(k + 1) * B <= n`, and is the shared block
    /// under the digest of the request's own snapshot key at that depth, chained from its
    /// isolation key (what `spec_admit` maps and `spec_commit` publishes).
    #[verifier::opaque]
    pub open(crate) spec fn snap_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Overwrite
                && 0 <= k < self.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(d) => {
                        &&& (k + 1) * (self.block_size as int) <= req.n as int
                        &&& d.0@ == spec_snap_digest(
                            self.computation,
                            c as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            (k + 1) * (self.block_size as int),
                            self.block_size as nat,
                        )
                    },
                    _ => true,
                }
        }
    }

    #[verifier::opaque]
    pub open(crate) spec fn retained_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] != Cell::Empty
        }
    }

    pub open(crate) spec fn state_wf(&self) -> bool {
        &&& self.config_wf()
        &&& self.shared_inv()
        &&& tier_inv(self.tier.map_view(), self.ever@, self.block_size as nat)
        &&& self.req_inv()
        &&& self.step_inv()
        &&& self.content_inv()
        &&& self.snap_inv()
        &&& self.retained_inv()
    }

    /// Reverse index invariant: `by_id` maps each named shared block's buffer-pool identity to
    /// its unique `(group, digest)` entry in `shared`.
    #[verifier::opaque]
    pub open(crate) spec fn id_index_inv(&self) -> bool {
        &&& self.by_id.wf()
        &&& forall|id: usize| #[trigger] self.by_id.map_view().contains_key(id) ==> {
            let pair = self.by_id.map_view()[id];
            let g = pair.0 as int;
            let d = pair.1;
            &&& 0 <= g < self.shared@.len()
            &&& self.has(g, d)
            &&& self.entry(g, d).id == Some(id)
        }
        &&& forall|g: int, d: Key| #[trigger] self.has(g, d) && self.entry(g, d).id.is_some() ==> {
            let id = self.entry(g, d).id.unwrap();
            &&& self.by_id.map_view().contains_key(id)
            &&& self.by_id.map_view()[id] == (g as usize, d)
        }
    }

    /// Whether cell `(r, c, k)` of a running request in group `g` holds shared block `d`.
    pub open(crate) spec fn cell_holds_shared(&self, g: int, d: Key, r: int, c: int, k: int) -> bool {
        &&& 0 <= r < self.reqs@.len()
        &&& self.reqs@[r].state == RequestState::Running
        &&& self.reqs@[r].group as int == g
        &&& 0 <= c < self.decls@.len()
        &&& 0 <= k < self.num_indices as int
        &&& self.reqs@[r].tab@[c]@[k] == Cell::Shared(d)
    }

    /// Per-group holder refcount invariant tying `held` (exec counts) to `holders` (ghost sets).
    /// Every recorded cell lies inside `0..reqs × 0..decls × 0..indices`, whose product stays
    /// below `u128::MAX` under `cells_fit(reqs, decls)` and `indices <= usize::MAX`, so a holder
    /// count never saturates.
    #[verifier::opaque]
    pub open(crate) spec fn group_held_ok(
        held: DenseMap<Key, u128>,
        holders: Map<Key, Set<(int, int, int)>>,
        reqs: int,
        decls: int,
        indices: int,
    ) -> bool {
        &&& held.wf()
        &&& 0 <= indices <= usize::MAX as int
        &&& Self::cells_fit(reqs, decls)
        &&& forall|d: Key| #[trigger] holders.dom().contains(d) ==> {
            let s = holders[d];
            &&& s.finite()
            &&& held.map_view().contains_key(d)
            &&& held.map_view()[d] >= 1
            &&& held.map_view()[d] as nat == s.len()
            &&& forall|cell: (int, int, int)| #[trigger] s.contains(cell) ==>
                0 <= cell.0 < reqs && 0 <= cell.1 < decls && 0 <= cell.2 < indices
        }
        &&& forall|d: Key| #[trigger] held.map_view().contains_key(d) ==> holders.dom().contains(d)
    }

    /// The `(computation, context)` the named shared block under `d` counts under in
    /// `unheld_named`; `None` for a digest the group does not know or knows without a pool
    /// identity.
    pub open(crate) spec fn named_at(shared: Map<Key, Shared>, d: Key) -> Option<(Key, usize)> {
        if shared.contains_key(d) && shared[d].id.is_some() {
            Some((shared[d].computation, shared[d].ctx))
        } else {
            None
        }
    }

    /// The named shared blocks of a group under `(computation, context)` `at` that no running
    /// request's cell holds (`held` counts no holder of them).
    pub open(crate) spec fn unheld_of(
        shared: Map<Key, Shared>,
        held: Map<Key, u128>,
        at: (Key, usize),
    ) -> Set<Key> {
        shared.dom().filter(|d: Key| Self::named_at(shared, d) == Some(at) && !held.contains_key(d))
    }

    /// The count `unheld` keeps for `at`, zero when it keeps none.
    pub open(crate) spec fn count_at(unheld: Map<(Key, usize), usize>, at: (Key, usize)) -> nat {
        if unheld.contains_key(at) { unheld[at] as nat } else { 0 }
    }

    /// Per-group invariant of `unheld_named`: it counts, per `(computation, context)`, exactly the
    /// named shared blocks no running request holds (`unheld_of`), and keeps no zero count.
    #[verifier::opaque]
    pub open(crate) spec fn group_unheld_ok(
        unheld: DenseMap<(Key, usize), usize>,
        shared: Map<Key, Shared>,
        held: Map<Key, u128>,
    ) -> bool {
        &&& unheld.wf()
        &&& forall|at: (Key, usize)|
            #[trigger] Self::unheld_of(shared, held, at).len() == Self::count_at(unheld.map_view(), at)
        &&& forall|at: (Key, usize)| #[trigger] unheld.map_view().contains_key(at) ==> unheld.map_view()[at] >= 1
    }

    /// `requests * contexts <= usize::MAX`, so across `indices <= usize::MAX` blocks every shared
    /// block's holder count stays strictly below `u128::MAX` and never saturates.
    pub open(crate) spec fn cells_fit(requests: int, contexts: int) -> bool {
        requests * contexts <= usize::MAX as int
    }

    /// Per-group agreement between the ghost holder sets and running requests' tables.
    pub open(crate) spec fn group_holders_match(&self, g: int, holders: Map<Key, Set<(int, int, int)>>) -> bool {
        &&& forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len()
            && self.reqs@[r].state == RequestState::Running
            && self.reqs@[r].group as int == g
            && 0 <= c < self.decls@.len()
            && 0 <= k < self.num_indices as int ==>
            match #[trigger] self.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => holders.dom().contains(d) && holders[d].contains((r, c, k)),
                _ => true,
            }
        &&& forall|d: Key, cell: (int, int, int)|
            holders.dom().contains(d) && #[trigger] holders[d].contains(cell) ==>
            self.cell_holds_shared(g, d, cell.0, cell.1, cell.2)
    }

    /// Holder index invariant across all groups (`held`, `holders`, `unheld_named`).
    #[verifier::opaque]
    pub open(crate) spec fn held_inv(&self) -> bool {
        &&& self.held@.len() == self.shared@.len()
        &&& self.holders@.len() == self.shared@.len()
        &&& self.unheld_named@.len() == self.shared@.len()
        &&& forall|g: int| 0 <= g < self.shared@.len() ==> {
            &&& Self::group_held_ok(
                #[trigger] self.held@[g],
                self.holders@[g],
                self.reqs@.len() as int,
                self.decls@.len() as int,
                self.num_indices as int,
            )
            &&& self.group_holders_match(g, self.holders@[g])
        }
        &&& forall|g: int| 0 <= g < self.shared@.len() ==> Self::group_unheld_ok(
            #[trigger] self.unheld_named@[g],
            self.shared@[g].map_view(),
            self.held@[g].map_view(),
        )
        &&& Self::cells_fit(self.reqs@.len() as int, self.decls@.len() as int)
    }

    /// O(1) active-snapshot index invariant: for every running request and overwritten context
    /// `c`, every non-empty cell in `req.tab[c]` lies at `req.snap_slot[c]`.
    #[verifier::opaque]
    pub open(crate) spec fn snap_slot_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            &&& req.snap_slot@.len() == self.decls@.len()
            &&& forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Overwrite
                && 0 <= k < self.num_indices as int
                && (#[trigger] req.tab@[c]@[k]) != Cell::Empty
                ==> req.snap_slot@[c] == Some(k as usize)
        }
    }

    /// Precomputed-digest invariant: any `Digests` carried by a request belongs to a waiting
    /// or running request (before its first commit extends `rec`) and matches its isolation key,
    /// record, placeholders, and block size.
    #[verifier::opaque]
    pub open(crate) spec fn digests_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() ==> match (#[trigger] self.reqs@[r]).digests {
            Some(d) => {
                &&& (self.reqs@[r].state == RequestState::Waiting
                    || self.reqs@[r].state == RequestState::Running)
                &&& d.spec_for(
                    self.reqs@[r].salt@,
                    self.reqs@[r].rec@,
                    self.reqs@[r].inputs@,
                    self.block_size as nat,
                )
            },
            None => true,
        }
    }

    /// Postcondition of [`Contexts::tier_hits`]: empty on invalid/non-waiting/skip-cache/empty-tier
    /// requests, and every returned `(c, idx, x)` is a valid cell missing from the request's group,
    /// present in `self.tier`, and carrying the exact cryptographic digest of its block or snapshot.
    pub open(crate) spec fn spec_tier_hits_ok(&self, request: usize, hits: Seq<(usize, usize, Key)>) -> bool {
        &&& (request >= self.reqs@.len()
            || self.tier.keys_spec().len() == 0
            || self.reqs@[request as int].state != RequestState::Waiting
            || self.reqs@[request as int].skip_reading_prefix_cache)
            ==> hits.len() == 0
        &&& forall|i: int| 0 <= i < hits.len() ==> {
            let (c, idx, x) = #[trigger] hits[i];
            &&& (request as int) < self.reqs@.len()
            &&& self.reqs@[request as int].state == RequestState::Waiting
            &&& !self.reqs@[request as int].skip_reading_prefix_cache
            &&& 0 <= c < self.decls@.len()
            &&& (idx as int) < self.num_indices as int
            &&& !self.has(self.reqs@[request as int].group as int, x)
            &&& self.tier.map_view().contains_key(x)
            &&& (self.decls@[c as int].kind == Kind::Append ==>
                x.0@ == spec_block_digest(
                    self.computation,
                    c as nat,
                    self.decls@[c as int].by_content,
                    self.decls@[c as int].after as nat,
                    self.reqs@[request as int].salt@,
                    self.reqs@[request as int].rec@,
                    self.reqs@[request as int].inputs@,
                    idx as int,
                    self.block_size as nat,
                ))
            &&& (self.decls@[c as int].kind == Kind::Overwrite ==>
                x.0@ == spec_snap_digest(
                    self.computation,
                    c as nat,
                    self.reqs@[request as int].salt@,
                    self.reqs@[request as int].rec@,
                    self.reqs@[request as int].inputs@,
                    (idx as int + 1) * (self.block_size as int),
                    self.block_size as nat,
                ))
        }
    }

    /// Exact set of `KeyForm::Tail` digests in one group's shared catalogue.
    pub open(crate) spec fn group_tails_of(shared: Map<Key, Shared>) -> Set<Key> {
        shared.dom().filter(|d: Key| shared[d].form == KeyForm::Tail)
    }

    /// O(1) per-group tail count invariant (`tail_count[g] == |group_tails_of(shared[g])|`).
    #[verifier::opaque]
    pub open(crate) spec fn tail_count_inv(&self) -> bool {
        &&& self.tail_count@.len() == self.shared@.len()
        &&& forall|g: int| 0 <= g < self.shared@.len() ==>
            #[trigger] self.tail_count@[g] as nat == Self::group_tails_of(self.shared@[g].map_view()).len()
    }

    /// O(1) free-slot lower-bound invariant: no slot below `free_hint` is `Free`.
    #[verifier::opaque]
    pub open(crate) spec fn free_hint_inv(&self) -> bool {
        &&& self.free_hint <= self.reqs@.len()
        &&& forall|i: int| 0 <= i < self.free_hint as int ==> (#[trigger] self.reqs@[i]).state != RequestState::Free
    }

    /// Combined O(1) index invariants kept alongside `state_wf`.
    pub open(crate) spec fn index_wf(&self) -> bool {
        &&& self.id_index_inv()
        &&& self.held_inv()
        &&& self.snap_slot_inv()
        &&& self.digests_inv()
        &&& self.tail_count_inv()
        &&& self.free_hint_inv()
    }

    pub open(crate) spec fn wf(&self) -> bool {
        &&& self.state_wf()
        &&& self.index_wf()
        &&& self.outputs.wf()
    }

    // -----------------------------------------------------------------------
    // Public safety properties (`ContextSafety.tla`)
    // -----------------------------------------------------------------------

    /// C1 (`Coherent`): every private position a running request reads through the device's
    /// progress holds the content of the device's record (with `after`, through the token past
    /// it); every shared block it maps is the block under its own key's digest (H1); every
    /// overwritten value is the value after the device's progress.
    pub open(crate) spec fn coherent(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            let b = self.block_size as int;
            &&& drec.len() >= req.rec@.len()
            &&& drec.subrange(0, req.rec@.len() as int) =~= req.rec@
            &&& req.n as int <= dn
            &&& forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, b)] {
                    Cell::Empty => true,
                    Cell::Own => {
                        &&& i + 1 + (self.decls@[c].after as int) <= drec.len()
                        &&& req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                            self.computation,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            drec,
                            i,
                        ))
                    }
                    Cell::Shared(d) => {
                        &&& self.has(req.group as int, d)
                        &&& d.0@ == spec_block_digest(
                            self.computation,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            req.salt@,
                            drec,
                            req.inputs@,
                            block_of(i, b),
                            self.block_size as nat,
                        )
                    }
                }
            &&& forall|c: int|
                0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite ==> {
                    &&& req.live@[c]
                    &&& dn <= drec.len()
                    &&& #[trigger] req.lval@[c] == Some(state_at(self.computation, c as nat, drec, dn))
                }
        }
    }

    /// C2 (`Retained`): every committed position a running request's window reads is mapped,
    /// in a private block or a shared block its group knows.
    pub open(crate) spec fn retained(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] {
                    Cell::Empty => false,
                    Cell::Own => req.pval@[c][block_of(i, self.block_size as int)][slot_of(i, self.block_size as int)].is_some(),
                    Cell::Shared(d) => self.has(req.group as int, d),
                }
        }
    }

    /// C3 (`Keyed`): a shared block's content is the content its key names.
    pub open(crate) spec fn keyed(&self) -> bool {
        forall|g: int, d: Key| #[trigger] self.has(g, d) ==>
            self.entry(g, d).val@ =~= key_content(self.entry(g, d).spec_key(), self.block_size as nat)
    }

    /// C4 (`Snapshotted`): a snapshot is of a committed prefix.
    pub open(crate) spec fn snapshotted(&self) -> bool {
        forall|g: int, d: Key| #[trigger] self.has(g, d) && self.entry(g, d).form == KeyForm::Snapshot ==>
            self.ever@.contains(self.entry(g, d).tokens@)
    }

    /// C9 (`Reserved`): every position past a running request's committed ones through the
    /// bound of its steps in flight and each appended context's `ahead` past them is private.
    pub open(crate) spec fn reserved(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, spec_upper_c(req, self.decls@[c].ahead as nat), self.block_size as int) ==>
                #[trigger] req.tab@[c]@[k] == Cell::Own
        }
    }

    /// C5 (`Isolated`): a position not private to a request holds nothing it wrote, a shared
    /// block a request holds is one its group knows, and every step's positions are reserved.
    pub open(crate) spec fn isolated(&self) -> bool {
        &&& forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len() && 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
            && #[trigger] self.reqs@[r].tab@[c]@[k] != Cell::Own ==>
            self.reqs@[r].pval@[c][k] =~= blank_val(self.block_size as nat)
        &&& forall|r: int, c: int|
            0 <= r < self.reqs@.len() && 0 <= c < self.decls@.len() && !(#[trigger] self.reqs@[r].live@[c]) ==>
            self.reqs@[r].lval@[c].is_none()
        &&& forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len() && 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
            match #[trigger] self.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => self.has(self.reqs@[r].group as int, d),
                _ => true,
            }
        &&& self.reserved()
    }

    /// C6 (`Placement`): a step runs only over positions the pool placed.
    pub open(crate) spec fn placement(&self) -> bool {
        forall|r: int, j: int|
            0 <= r < self.reqs@.len() && 0 <= j < self.reqs@[r].steps@.len()
            && (#[trigger] self.reqs@[r].steps@[j]).forwarded ==> self.reqs@[r].steps@[j].placed
    }

    /// C10 (`Published`): a shared block of a prefix, a snapshot or a tail holds positions some
    /// request committed (and the record's token after them); no step in flight, nor its
    /// `ahead`, is published.
    pub open(crate) spec fn published(&self) -> bool {
        forall|g: int, d: Key|
            #[trigger] self.has(g, d)
            && self.entry(g, d).form != KeyForm::Content ==>
            self.ever@.contains(self.entry(g, d).tokens@)
    }

    /// C14 (`Windowed`): a running request holds no shared block of a windowed appended context
    /// whose positions have all left its window.
    pub open(crate) spec fn windowed(&self) -> bool {
        let b = self.block_size as int;
        forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len()
            && (#[trigger] self.reqs@[r]).state == RequestState::Running
            && 0 <= c < self.decls@.len()
            && self.decls@[c].kind == Kind::Append
            && self.decls@[c].window > 0
            && 0 <= k < self.num_indices as int
            ==> match #[trigger] self.reqs@[r].tab@[c]@[k] {
                Cell::Shared(_) => (k + 1) * b + (self.decls@[c].window as int) > self.reqs@[r].n as int,
                _ => true,
            }
    }

    /// C15 (`SaltIsolated`): every shared block a running request holds is named by the digest
    /// of the request's own key for it, which is chained from the request's isolation key
    /// (`keys::spec_chain_root`): a block of an appended context by its block key, a snapshot of
    /// an overwritten context by its snapshot key at the depth it holds. Under H1 a request maps
    /// no block or snapshot a request of another salt published.
    pub open(crate) spec fn salt_isolated(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, k: int|
                0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == if self.decls@[c].kind == Kind::Append {
                        spec_block_digest(
                            self.computation,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            k,
                            self.block_size as nat,
                        )
                    } else {
                        spec_snap_digest(
                            self.computation,
                            c as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            (k + 1) * (self.block_size as int),
                            self.block_size as nat,
                        )
                    },
                    _ => true,
                }
        }
    }

    /// C13 (`Filled`): a private block of a running request that writes lies past its committed
    /// positions, or the digest of its key over the request's record is one this layer published
    /// (a duplicate, which a commit handed the pool under its key and kept as the request's own)
    /// or kept private while publication was suspended (`skipped`).
    pub open(crate) spec fn filled(&self) -> bool {
        forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len() && self.reqs@[r].state == RequestState::Running && !self.reqs@[r].no_write
            && 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
            && #[trigger] self.reqs@[r].tab@[c]@[k] == Cell::Own
            && (k + 1) * (self.block_size as int) <= self.reqs@[r].n as int
            ==> (self.pubs@.contains(spec_own_digest(*self, self.reqs@[r], c, k))
                || self.skipped@.contains(spec_own_digest(*self, self.reqs@[r], c, k)))
    }

    /// C12 (`Released`): a request holds private positions only through its committed ones and
    /// the reservation of its steps in flight; one that is not running holds no step and no
    /// position.
    pub open(crate) spec fn released(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() ==> {
            let req = #[trigger] self.reqs@[r];
            &&& req.state != RequestState::Running ==> {
                &&& req.steps@.len() == 0
                &&& forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                    #[trigger] req.tab@[c]@[k] != Cell::Own
            }
            &&& req.state == RequestState::Running ==>
                forall|c: int, k: int|
                    0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
                    && #[trigger] req.tab@[c]@[k] == Cell::Own ==>
                    k * (self.block_size as int) < spec_upper_c(req, self.decls@[c].ahead as nat)
        }
    }
}

// ---------------------------------------------------------------------------
// The actions (`Contexts.tla`), one `spec fn` each
// ---------------------------------------------------------------------------

/// Static configuration equality between pre- and post-states.
pub open(crate) spec fn spec_same_config(pre: Contexts, post: Contexts) -> bool {
    &&& spec_same_dims(pre, post)
    &&& post.tier == pre.tier
}

/// The configuration and the groups are unchanged; the tier may change (`Store`, `Demote`).
pub open(crate) spec fn spec_same_dims(pre: Contexts, post: Contexts) -> bool {
    &&& post.block_size == pre.block_size
    &&& post.max_len == pre.max_len
    &&& post.max_bound == pre.max_bound
    &&& post.max_in_flight == pre.max_in_flight
    &&& post.max_ahead == pre.max_ahead
    &&& post.num_indices == pre.num_indices
    &&& post.decls@ == pre.decls@
    &&& post.publishing == pre.publishing
    &&& post.shared@.len() == pre.shared@.len()
    &&& forall|g: int| 0 <= g < post.shared@.len() ==> (#[trigger] post.shared@[g]).wf()
}

/// Every request but `r` is unchanged.
pub open(crate) spec fn spec_others_same(pre: Contexts, post: Contexts, r: int) -> bool {
    &&& post.reqs@.len() == pre.reqs@.len()
    &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr]
}

/// Group `g`'s shared blocks are unchanged.
pub open(crate) spec fn spec_group_same(pre: Contexts, post: Contexts, g: int) -> bool {
    post.shared@[g].map_view() == pre.shared@[g].map_view()
}

/// Every group's shared blocks but `g`'s are unchanged.
pub open(crate) spec fn spec_shared_same_except(pre: Contexts, post: Contexts, g: int) -> bool {
    forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g ==> #[trigger] spec_group_same(pre, post, gg)
}

/// Every group's shared blocks are unchanged.
pub open(crate) spec fn spec_shared_same(pre: Contexts, post: Contexts) -> bool {
    forall|gg: int| 0 <= gg < pre.shared@.len() ==> #[trigger] spec_group_same(pre, post, gg)
}

/// Request `pr` keeps `qr`'s record, group, chain and cells.
pub open(crate) spec fn spec_same_cells(pr: Request, qr: Request) -> bool {
    &&& pr.tab@ == qr.tab@
    &&& pr.live@ == qr.live@
    &&& pr.pval@ == qr.pval@
    &&& pr.lval@ == qr.lval@
}

pub open(crate) spec fn spec_same_record(pr: Request, qr: Request) -> bool {
    &&& pr.rec@ == qr.rec@
    &&& pr.inputs@ == qr.inputs@
    &&& pr.salt@ == qr.salt@
    &&& pr.skip_reading_prefix_cache == qr.skip_reading_prefix_cache
    &&& pr.no_write == qr.no_write
    &&& pr.chain@ == qr.chain@
    &&& pr.group == qr.group
}

/// The machine's state changes in nothing but its output queue.
pub open(crate) spec fn spec_stutter(pre: Contexts, post: Contexts) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& post.reqs@ == pre.reqs@
}

/// The state `try_new` builds (`Contexts.tla` `Init`, with no slot yet).
pub open(crate) spec fn spec_init(s: Contexts, computation: Key) -> bool {
    &&& s.config_wf()
    &&& s.reqs@.len() == 0
    &&& s.computation == computation
    &&& s.publishing
    &&& s.ever@ == Set::<Seq<Token>>::empty()
    &&& s.pubs@ == Set::<Seq<u8>>::empty()
    &&& s.skipped@ == Set::<Seq<u8>>::empty()
    &&& forall|g: int| 0 <= g < s.shared@.len() ==> (#[trigger] s.shared@[g]).map_view() == Map::<Key, Shared>::empty()
}

/// `Input::SetPublishing`: toggles whether commits and `KeepTail` publish filled blocks into the
/// shared catalogue. Everything else is unchanged.
#[verifier::opaque]
pub open(crate) spec fn spec_set_publishing(pre: Contexts, post: Contexts, publishing: bool) -> bool {
    &&& post.block_size == pre.block_size
    &&& post.max_len == pre.max_len
    &&& post.max_bound == pre.max_bound
    &&& post.max_in_flight == pre.max_in_flight
    &&& post.max_ahead == pre.max_ahead
    &&& post.num_indices == pre.num_indices
    &&& post.decls@ == pre.decls@
    &&& post.tier == pre.tier
    &&& post.shared@.len() == pre.shared@.len()
    &&& forall|g: int| 0 <= g < post.shared@.len() ==> (#[trigger] post.shared@[g]).wf()
    &&& post.computation == pre.computation
    &&& post.publishing == publishing
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& post.reqs@ == pre.reqs@
}

/// `Input::SetFenced`: toggles `fenced` on the shared block under `key` in `group` (when present)
/// while leaving all keys, contents, identities, holders, and requests unchanged.
#[verifier::opaque]
pub open(crate) spec fn spec_set_fenced(
    pre: Contexts,
    post: Contexts,
    group: usize,
    key: Key,
    fenced: bool,
) -> bool {
    let g = group as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& post.reqs@ == pre.reqs@
    &&& g < pre.shared@.len()
    &&& spec_shared_same_except(pre, post, g)
    &&& forall|x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x)
    &&& forall|x: Key| pre.has(g, x) && x != key ==> #[trigger] post.entry(g, x) == pre.entry(g, x)
    &&& (pre.has(g, key) ==> post.entry(g, key) == Shared { fenced, ..pre.entry(g, key) })
}

/// A request arrives (`Input::AddRequest`; `Contexts.tla` `AddRequest` for a reused slot):
/// it waits in the lowest free slot, or a new one, with its prompt and home group.
#[verifier::opaque]
pub open(crate) spec fn spec_add_request(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
    inputs: Seq<Placeholder>,
    salt: Seq<u8>,
    skip_reading_prefix_cache: bool,
    no_write: bool,
) -> bool {
    let r = spec_first_free(pre.reqs@, 0);
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (home as int) < pre.shared@.len()
    &&& 1 <= prompt.len() < pre.max_len as int
    &&& if r < pre.reqs@.len() {
        post.reqs@.len() == pre.reqs@.len()
    } else {
        &&& pre.reqs@.len() < usize::MAX as int
        &&& Contexts::cells_fit((pre.reqs@.len() + 1) as int, pre.decls@.len() as int)
        &&& post.reqs@.len() == pre.reqs@.len() + 1
    }
    &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr]
    &&& ({
        let q = post.reqs@[r];
        &&& q.state == RequestState::Waiting
        &&& q.rec@ == prompt
        &&& q.inputs@ == inputs
        &&& q.salt@ == salt
        &&& q.skip_reading_prefix_cache == skip_reading_prefix_cache
        &&& q.no_write == no_write
        &&& q.n == 0
        &&& q.published == 0
        &&& q.group == home
        &&& q.steps@.len() == 0
        &&& spec_chain_ok(q, pre.block_size as nat)
        &&& spec_req_shape(q, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat)
        &&& spec_cells_released(q, pre.block_size as nat)
    })
}

/// Whether context `c` of request `r` can start at depth `d` in group `g` (`Reaches`).
pub open(crate) spec fn spec_reaches(s: Contexts, r: int, g: int, c: int, d: int) -> bool {
    let b = s.block_size as int;
    let decl = s.decls@[c];
    let rec = s.reqs@[r].rec@;
    let x = s.reqs@[r].inputs@;
    if decl.kind == Kind::Append {
        forall|k: int| 0 <= k && (k + 1) * b <= d && (decl.window == 0 || (k + 1) * b + (decl.window as int) > d) ==>
            s.found_readable(g, #[trigger] spec_block_digest(s.computation, c as nat, decl.by_content, decl.after as nat, s.reqs@[r].salt@, rec, x, k, b as nat))
    } else {
        d == 0 || s.found_readable(g, spec_snap_digest(s.computation, c as nat, s.reqs@[r].salt@, rec, x, d, b as nat))
    }
}

/// Whether every context of `r` reaches depth `d` in `g`.
pub open(crate) spec fn spec_all_reach(s: Contexts, r: int, g: int, d: int) -> bool {
    forall|c: int| 0 <= c < s.decls@.len() ==> #[trigger] spec_reaches(s, r, g, c, d)
}

/// Whether every context the layer declares keeps a tail (`TailContexts = Contexts`): each is
/// appended, with neither `content` nor `after`. Only then can a request start inside a block.
pub open(crate) spec fn spec_tail_capable(s: Contexts) -> bool {
    forall|c: int| 0 <= c < s.decls@.len() ==> {
        let d = #[trigger] s.decls@[c];
        &&& d.kind == Kind::Append
        &&& !d.by_content
        &&& d.after == 0
    }
}

/// Whether request `r` can start at depth `e` (inside a block) in group `g` from tails
/// (`TailEnds`): every context keeps a tail, the request reads the prefix cache, and the group
/// knows a tail of every context under the digest of the request's own tail key at `e`.
pub open(crate) spec fn spec_tail_hit(s: Contexts, r: int, g: int, e: int) -> bool {
    let p = s.reqs@[r];
    &&& spec_tail_capable(s)
    &&& !p.skip_reading_prefix_cache
    &&& forall|c: int| 0 <= c < s.decls@.len() ==>
        s.found_readable_tail(g, #[trigger] spec_tail_digest(s.computation, c as nat, p.salt@, p.rec@, p.inputs@, e, s.block_size as nat))
}

/// `Contexts.tla` `Admit(r)`: maps the deepest block-aligned prefix `d` every context reaches,
/// gives each overwritten context a private copy-on-write value, and continues to the deepest
/// depth `e` inside the next block at which every context's group holds a tail of the request's
/// own tokens: each context's block at `d` becomes a private copy of that tail (a clone), and the
/// request holds `e` positions. A window holds the blocks it reads at `e`.
#[verifier::opaque]
pub open(crate) spec fn spec_admit(pre: Contexts, post: Contexts, r: usize) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Waiting
    &&& pre.reqs@[r as int].steps@.len() == 0
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        let g = p.group as int;
        let e = q.n as int;
        let d = (e / b) * b;
        // `d == Start(r, g)`: block-aligned, inside the record, reached by every context, the
        // deepest such depth, or 0 for a request that skips reading the prefix cache.
        &&& 0 <= d
        &&& d < p.rec@.len()
        &&& d < pre.max_len as int
        &&& spec_all_reach(pre, r as int, g, d)
        &&& p.skip_reading_prefix_cache ==> d == 0
        &&& !p.skip_reading_prefix_cache ==> forall|f: int| d < f < p.rec@.len() && f % b == 0
            ==> !#[trigger] spec_all_reach(pre, r as int, g, f)
        // `e`: the deepest tail end past `d` within its block and the record's last token, or
        // `d` when there is none.
        &&& e < p.rec@.len()
        &&& e < pre.max_len as int
        &&& e > d ==> spec_tail_hit(pre, r as int, g, e)
        &&& forall|f: int| e < f < d + b && f < p.rec@.len() ==> !#[trigger] spec_tail_hit(pre, r as int, g, f)
        &&& q.state == RequestState::Running
        &&& q.published == q.n
        &&& spec_same_record(q, p)
        &&& q.steps@.len() == 0
        &&& spec_req_shape(q, nc, ni, pre.block_size as nat)
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
            let decl = pre.decls@[c];
            let cell = #[trigger] q.tab@[c]@[k];
            if decl.kind == Kind::Append {
                if (k + 1) * b <= d && (decl.window == 0 || (k + 1) * b + (decl.window as int) > e) {
                    exists|x: Key| cell == Cell::Shared(x) && x.0@ == spec_block_digest(
                        pre.computation, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, p.inputs@, k, b as nat)
                } else if e > d && k * b == d {
                    cell == Cell::Own
                } else {
                    cell == Cell::Empty
                }
            } else if d > 0 && (k + 1) * b == d {
                exists|x: Key| cell == Cell::Shared(x) && x.0@ == spec_snap_digest(pre.computation, c as nat, p.salt@, p.rec@, p.inputs@, d, b as nat)
            } else {
                cell == Cell::Empty
            }
        }
        // The clone holds what the tail under the digest of the request's own tail key holds:
        // the content of the request's positions `[d, e)` (H1).
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> #[trigger] q.pval@[c][k] ==
            if e > d && k * b == d { tail_val(pre.computation, c as nat, p.rec@, d, e, b as nat) } else { p.pval@[c][k] }
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] q.live@[c]) == (pre.decls@[c].kind == Kind::Overwrite)
        &&& forall|c: int| 0 <= c < nc ==> #[trigger] q.lval@[c] == if pre.decls@[c].kind == Kind::Overwrite {
            Some(state_at(pre.computation, c as nat, p.rec@, d))
        } else {
            None
        }
    })
}

/// Whether `KeepTail(r)` is enabled: `r` runs, writes while publication is active, its committed
/// positions end inside a block, and every context keeps a tail.
pub open(crate) spec fn spec_keep_tail_enabled(pre: Contexts, r: usize) -> bool {
    &&& pre.publishing
    &&& (r as int) < pre.reqs@.len()
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& !pre.reqs@[r as int].no_write
    &&& (pre.reqs@[r as int].n as int) % (pre.block_size as int) != 0
    &&& spec_tail_capable(pre)
}

/// The tail entry `KeepTail` adds for context `c` of request `p`, holding its first `n`
/// positions' last partial block.
pub open(crate) spec fn keep_tail_entry(pre: Contexts, p: Request, c: int, e: Shared) -> bool {
    let b = pre.block_size as int;
    let n = p.n as int;
    &&& e.computation == pre.computation
    &&& e.ctx as int == c
    &&& e.form == KeyForm::Tail
    &&& e.id.is_none()
    &&& e.tokens@ == p.rec@.subrange(0, n)
    &&& e.val@ == tail_val(pre.computation, c as nat, p.rec@, (n / b) * b, n, b as nat)
}

/// The digest of the tail of context `c` of request `p` at its committed positions.
pub open(crate) spec fn keep_tail_digest(pre: Contexts, p: Request, c: int) -> Seq<u8> {
    spec_tail_digest(pre.computation, c as nat, p.salt@, p.rec@, p.inputs@, p.n as int, pre.block_size as nat)
}

/// The digests of the tails of the first `c` contexts of `p` its group did not know.
pub open(crate) spec fn keep_tail_new(pre: Contexts, p: Request, c: nat) -> Set<Seq<u8>>
    decreases c,
{
    if c == 0 {
        Set::empty()
    } else {
        let s = keep_tail_new(pre, p, (c - 1) as nat);
        let x = keep_tail_digest(pre, p, c - 1);
        if pre.found(p.group as int, x) { s } else { s.insert(x) }
    }
}

/// The published keys once `KeepTail` of `p` published each tail its group did not know.
pub open(crate) spec fn keep_tail_pubs(pre: Contexts, p: Request) -> Set<Seq<u8>> {
    pre.pubs@.union(keep_tail_new(pre, p, pre.decls@.len()))
}

/// `Contexts.tla` `KeepTail(r)`: running request `r` publishes the partial last block of each
/// context its group does not know under the digest of its tail key at its committed positions.
/// Its cells, record and steps are unchanged; its committed prefix is recorded as committed (it
/// is: the request committed those positions).
#[verifier::opaque]
pub open(crate) spec fn spec_keep_tail(pre: Contexts, post: Contexts, r: usize) -> bool {
    let p = pre.reqs@[r as int];
    let g = p.group as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.reqs@ == pre.reqs@
    &&& spec_keep_tail_enabled(pre, r)
    &&& post.ever@ == pre.ever@.insert(p.rec@.subrange(0, p.n as int))
    &&& post.pubs@ == keep_tail_pubs(pre, p)
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same_except(pre, post, g)
    &&& forall|x: Key| #[trigger] post.has(g, x) <==>
        (pre.has(g, x) || exists|c: int| 0 <= c < pre.decls@.len() && x.0@ == #[trigger] keep_tail_digest(pre, p, c))
    &&& forall|x: Key| pre.has(g, x) ==> #[trigger] post.entry(g, x) == pre.entry(g, x)
    &&& forall|x: Key| #[trigger] post.has(g, x) && !pre.has(g, x) ==>
        exists|c: int| 0 <= c < pre.decls@.len() && x.0@ == keep_tail_digest(pre, p, c) && #[trigger] keep_tail_entry(pre, p, c, post.entry(g, x))
}

/// Whether `Pick(r, bound)` is enabled: `r` runs with room in its window, and `bound` is within
/// the step bound and the request's length.
pub open(crate) spec fn spec_pick_enabled(pre: Contexts, r: usize, bound: usize) -> bool {
    &&& (r as int) < pre.reqs@.len()
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() < pre.max_in_flight as nat
    &&& 1 <= bound <= pre.max_bound
    &&& spec_upper(pre.reqs@[r as int]) + bound as int <= pre.max_len as int
}

/// Whether `Withdraw(r)` is enabled: `r` runs and its newest step has not run.
pub open(crate) spec fn spec_withdraw_enabled(pre: Contexts, r: usize) -> bool {
    &&& (r as int) < pre.reqs@.len()
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() > 0
    &&& !pre.reqs@[r as int].steps@.last().forwarded
}

/// Whether `Forget(r)` is enabled: `r` ended.
pub open(crate) spec fn spec_forget_enabled(pre: Contexts, r: usize) -> bool {
    &&& (r as int) < pre.reqs@.len()
    &&& pre.reqs@[r as int].state == RequestState::Done
}

/// `Contexts.tla` `Pick(r)`: a reservation of a step of at most `max_bound` positions.
pub open(crate) spec fn spec_pick(pre: Contexts, post: Contexts, r: usize, bound: usize) -> bool {
    &&& bound <= pre.max_bound
    &&& spec_reserve(pre, post, r, bound)
}

/// Whether `Import(r, through)` is enabled: `r` runs with no step in flight, and the positions
/// past its committed ones through `through` lie within its record.
pub open(crate) spec fn spec_import_enabled(pre: Contexts, r: usize, through: usize) -> bool {
    &&& (r as int) < pre.reqs@.len()
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() == 0
    &&& pre.reqs@[r as int].n < through
    &&& through as int <= pre.reqs@[r as int].rec@.len()
}

/// `Contexts.tla` `Import(r, d)` (P/D disaggregation): a running request with no step in flight
/// reserves the positions past its committed ones through `through`, within its record, as one
/// step another host computes; the step lands by the ordinary `Forward` and `Commit`, which
/// publish what it filled under the layer's own keys.
pub open(crate) spec fn spec_import(pre: Contexts, post: Contexts, r: usize, through: usize) -> bool {
    &&& spec_import_enabled(pre, r, through)
    &&& spec_reserve(pre, post, r, (through - pre.reqs@[r as int].n) as usize)
}

/// `Contexts.tla` `Reserve(r, k)`: reserves `bound` positions past `Upper(r)` and each appended
/// context's `ahead` past them, and queues an unplaced step.
#[verifier::opaque]
pub open(crate) spec fn spec_reserve(pre: Contexts, post: Contexts, r: usize, bound: usize) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() < pre.max_in_flight as nat
    &&& 1 <= bound
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        let from = spec_upper(p);
        let top = from + bound as int;
        &&& top <= pre.max_len as int
        &&& q.state == RequestState::Running
        &&& q.n == p.n
        &&& spec_same_record(q, p)
        &&& q.live@ == p.live@
        &&& q.pval@ == p.pval@
        &&& q.lval@ == p.lval@
        &&& q.tab@.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] q.tab@[c])@.len() == ni
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> #[trigger] q.tab@[c]@[k] ==
            if pre.decls@[c].kind == Kind::Append
                && step_index(k, from, top + pre.decls@[c].ahead as int, b)
                && p.tab@[c]@[k] == Cell::Empty
            {
                Cell::Own
            } else {
                p.tab@[c]@[k]
            }
        &&& q.steps@.len() == p.steps@.len() + 1
        &&& forall|j: int| 0 <= j < p.steps@.len() ==> #[trigger] q.steps@[j] == p.steps@[j]
        &&& ({
            let s = q.steps@[p.steps@.len() as int];
            &&& s.bound == bound
            &&& s.asked as int == top
            &&& !s.placed
            &&& s.pipelined == (p.steps@.len() > 0)
            &&& !s.forwarded
            &&& s.base == 0
            &&& s.top == 0
            &&& s.committed_pos == 0
            &&& s.out@.len() == 0
            &&& s.inputs@.len() == 0
            &&& s.record@.len() == 0
        })
    })
}

/// `Contexts.tla` `Placed(r)`: the pool placed the oldest unplaced reservation, the one it was
/// asked to place through `through`.
#[verifier::opaque]
pub open(crate) spec fn spec_placed(pre: Contexts, post: Contexts, r: usize, through: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        let i = spec_placed_count(p.steps@) as int;
        &&& i < p.steps@.len()
        &&& p.steps@[i].asked == through
        &&& q.state == p.state
        &&& q.n == p.n
        &&& spec_same_record(q, p)
        &&& spec_same_cells(q, p)
        &&& q.steps@.len() == p.steps@.len()
        &&& forall|j: int| 0 <= j < p.steps@.len() && j != i ==> #[trigger] q.steps@[j] == p.steps@[j]
        &&& ({
            let s = p.steps@[i];
            let t = q.steps@[i];
            &&& t.placed
            &&& t.bound == s.bound
            &&& t.asked == s.asked
            &&& t.pipelined == s.pipelined
            &&& t.forwarded == s.forwarded
            &&& t.base == s.base
            &&& t.top == s.top
            &&& t.committed_pos == s.committed_pos
            &&& t.out@ == s.out@
            &&& t.inputs@ == s.inputs@
            &&& t.record@ == s.record@
        })
    })
}

/// The steps of `p` before `keep` stay in flight and the others are dropped: the private
/// positions past the reservation of the steps that stay are released (`Contexts.tla` `Trim`).
pub open(crate) spec fn spec_trim(pre: Contexts, p: Request, q: Request, keep: int) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let kept = p.steps@.subrange(0, keep);
    let upper = p.n as int + spec_sum_bounds(kept) as int;
    &&& 0 <= keep <= p.steps@.len()
    &&& q.state == p.state
    &&& q.n == p.n
    &&& spec_same_record(q, p)
    &&& q.live@ == p.live@
    &&& q.lval@ == p.lval@
    &&& q.steps@ == kept
    &&& spec_req_shape(q, nc, ni, pre.block_size as nat)
    &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
        let gone = pre.decls@[c].kind == Kind::Append
            && p.tab@[c]@[k] == Cell::Own
            && k * b >= upper + if keep > 0 { pre.decls@[c].ahead as int } else { 0 };
        &&& #[trigger] q.tab@[c]@[k] == if gone { Cell::Empty } else { p.tab@[c]@[k] }
        &&& q.pval@[c][k] == if gone { blank_val(pre.block_size as nat) } else { p.pval@[c][k] }
    }
}

/// The reach of an appended context of `ahead` before step `s` reserved (`Contexts.tla` step
/// `watermark`): the positions past the committed ones and every step then in flight
/// (`asked - bound`), and the context's `ahead` past them when steps were in flight. The pool
/// held the pages of every private block starting below it before `s` asked for more; the
/// blocks `s` itself made private start at or past it.
pub open(crate) spec fn spec_watermark(s: Step, ahead: nat) -> int {
    s.asked as int - s.bound as int + if s.pipelined { ahead as int } else { 0 }
}

/// The lowest watermark of steps `lo .. hi` (`lo < hi`) in an appended context of `ahead`. A
/// commit between two reservations can lower `Upper(r)`, so a later step's watermark may lie
/// below an earlier one's.
pub open(crate) spec fn spec_low_mark(steps: Seq<Step>, lo: int, hi: int, ahead: nat) -> int
    decreases hi - lo,
{
    if hi <= lo + 1 {
        spec_watermark(steps[lo], ahead)
    } else {
        let m = spec_low_mark(steps, lo, hi - 1, ahead);
        let w = spec_watermark(steps[hi - 1], ahead);
        if w < m { w } else { m }
    }
}

/// The position in context `c` from which `Short(r)` releases nothing (`Contexts.tla`
/// `ShortMark`): the lowest watermark of the steps it drops, the unplaced ones. Every private
/// block starting below it the pool holds; every one at or past it only a dropped reservation
/// made private, and the pool gave its blocks up when it answered short.
pub open(crate) spec fn spec_short_mark(pre: Contexts, p: Request, c: int) -> int {
    spec_low_mark(p.steps@, spec_placed_count(p.steps@) as int, p.steps@.len() as int, pre.decls@[c].ahead as nat)
}

/// `Contexts.tla` `Short(r)`: the pool could not place the unplaced reservations; their steps
/// are dropped.
#[verifier::opaque]
pub open(crate) spec fn spec_short(pre: Contexts, post: Contexts, r: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& (spec_placed_count(pre.reqs@[r as int].steps@) as int) < pre.reqs@[r as int].steps@.len()
    &&& spec_trim(pre, pre.reqs@[r as int], post.reqs@[r as int], spec_placed_count(pre.reqs@[r as int].steps@) as int)
}

/// `Contexts.tla` `Withdraw(r)`: the newest step, which has not run, is dropped.
#[verifier::opaque]
pub open(crate) spec fn spec_withdraw(pre: Contexts, post: Contexts, r: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() > 0
    &&& !pre.reqs@[r as int].steps@.last().forwarded
    &&& spec_trim(pre, pre.reqs@[r as int], post.reqs@[r as int], pre.reqs@[r as int].steps@.len() - 1)
}

/// `Contexts.tla` `Forward(r)`: the oldest placed step that has not run runs from the device's
/// progress, writing every appended context's positions `base .. top` (over the record it
/// leaves where they stood, over its proposals past them) and the drafter's chain through each
/// context's `ahead`, and settling each overwritten value on the state after the positions
/// that stood.
#[verifier::opaque]
pub open(crate) spec fn spec_forward(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        let i = spec_ran_count(p.steps@) as int;
        &&& i < p.steps@.len()
        &&& !p.steps@[i].forwarded
        &&& p.steps@[i].placed
        &&& ({
            let s = p.steps@[i];
            let base = spec_dev_n(p);
            let top = base + s.bound as int;
            let dev = spec_dev_rec(p);
            let l = dev.len() as int;
            let m: int = if top < l { top } else { l + tokens.len() as int - 1 };
            let record: Seq<Token> = if top < l { dev } else { dev + tokens };
            let t = q.steps@[i];
            &&& if top < l { tokens.len() == 0 } else { 1 <= tokens.len() && tokens.len() as int <= top - l + 1 }
            &&& q.state == RequestState::Running
            &&& q.n == p.n
            &&& spec_same_record(q, p)
            &&& q.tab@ == p.tab@
            &&& q.live@ == p.live@
            &&& q.steps@.len() == p.steps@.len()
            &&& forall|j: int| 0 <= j < p.steps@.len() && j != i ==> #[trigger] q.steps@[j] == p.steps@[j]
            &&& t.bound == s.bound
            &&& t.asked == s.asked
            &&& t.pipelined == s.pipelined
            &&& t.placed
            &&& t.forwarded
            &&& t.base as int == base
            &&& t.top as int == top
            &&& t.committed_pos as int == m
            &&& t.out@ == if top < l { Seq::<Token>::empty() } else { tokens }
            &&& t.record@ == record
            &&& t.inputs@.len() == top + 1
            &&& t.inputs@.subrange(0, m) =~= record.subrange(0, m)
            &&& q.pval@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> (#[trigger] q.pval@[c]).len() == ni
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> (#[trigger] q.pval@[c][k]).len() == b
            &&& forall|c: int, k: int, j: int| 0 <= c < nc && 0 <= k < ni && 0 <= j < b ==> {
                let decl = pre.decls@[c];
                let x = k * b + j;
                #[trigger] q.pval@[c][k][j] == if decl.kind == Kind::Append && base <= x && x < top + decl.ahead as int {
                    if x < top {
                        Some(pos_content(
                            pre.computation,
                            c as nat,
                            decl.by_content,
                            decl.after as nat,
                            if x < m { record } else { t.inputs@ },
                            x,
                        ))
                    } else {
                        Some(draft_content(pre.computation, c as nat))
                    }
                } else {
                    p.pval@[c][k][j]
                }
            }
            &&& q.lval@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> #[trigger] q.lval@[c] == if pre.decls@[c].kind == Kind::Overwrite {
                Some(state_at(pre.computation, c as nat, t.inputs@, m))
            } else {
                p.lval@[c]
            }
        })
    })
}

// ---- Commit ---------------------------------------------------------------

/// The landing step's committed position and the record it leaves.
pub open(crate) spec fn commit_kept(p: Request) -> int {
    p.steps@[0].committed_pos as int
}

pub open(crate) spec fn commit_rest(p: Request) -> Seq<Step> {
    p.steps@.subrange(1, p.steps@.len() as int)
}

/// The positions the steps still in flight reserve in context `c`.
pub open(crate) spec fn commit_reserved(pre: Contexts, p: Request, c: int) -> int {
    let rest = commit_rest(p);
    commit_kept(p) + spec_sum_bounds(rest) as int
        + if rest.len() > 0 { pre.decls@[c].ahead as int } else { 0 }
}

/// Block `k` of context `c` left the window.
pub open(crate) spec fn commit_passed(pre: Contexts, p: Request, c: int, k: int) -> bool {
    let w = pre.decls@[c].window as int;
    w > 0 && (k + 1) * (pre.block_size as int) + w <= commit_kept(p)
}

pub open(crate) spec fn commit_dropped(pre: Contexts, p: Request, c: int, k: int) -> bool {
    &&& pre.decls@[c].kind == Kind::Append
    &&& p.tab@[c]@[k] == Cell::Own
    &&& (k * (pre.block_size as int) >= commit_reserved(pre, p, c) || commit_passed(pre, p, c, k))
}

/// The position in context `c` from which a commit or a discard of running request `p` leaves
/// the private blocks it empties to the pool's answer (`Contexts.tla` `PoolHolds`): the lowest
/// watermark of the steps the pool has not placed (`spec_short_mark`); past every position when
/// the pool placed every step. The pool holds every private block starting below it whatever it
/// answers; one at or past it only an unplaced reservation made private, and the pool holds it
/// only until it answers that reservation's `Grow`, giving it up if it answers short.
pub open(crate) spec fn unplaced_mark(pre: Contexts, p: Request, c: int) -> int {
    if (spec_placed_count(p.steps@) as int) < p.steps@.len() {
        spec_short_mark(pre, p, c)
    } else {
        usize::MAX as int
    }
}

/// `marks` holds each context's `unplaced_mark` for `p`. Opaque, so that a commit carries the
/// marks it reads before its walk without unfolding their quantifier in the walk.
#[verifier::opaque]
pub open(crate) spec fn unplaced_marked(pre: Contexts, p: Request, marks: Seq<usize>) -> bool {
    &&& marks.len() == pre.decls@.len()
    &&& forall|c: int| 0 <= c < marks.len() ==> #[trigger] marks[c] as int == unplaced_mark(pre, p, c)
}

/// Cell `(c, k)` a commit or a discard of `p` empties is one only an unplaced reservation made
/// private: a block of an appended context starting at or past `unplaced_mark`. It is listed
/// `dropped`, never `released`.
pub open(crate) spec fn unplaced_only(pre: Contexts, p: Request, c: int, k: int) -> bool {
    &&& 0 <= c < pre.decls@.len()
    &&& pre.decls@[c].kind == Kind::Append
    &&& k * (pre.block_size as int) >= unplaced_mark(pre, p, c)
}

/// The split of the cells `emptied` a commit or a discard of `p` empties into those it hands
/// back to the pool (`released`) and those it leaves to the pool's answer to an unplaced
/// reservation (`dropped`): every emptied cell is in exactly one of them, those only an unplaced
/// reservation made private dropped. Opaque, so that a commit's walk does not unfold the
/// partition's quantifiers over every sequence it holds.
#[verifier::opaque]
pub open(crate) spec fn unplaced_split(
    pre: Contexts,
    p: Request,
    emptied: Seq<(usize, usize)>,
    released: Seq<(usize, usize)>,
    dropped: Seq<(usize, usize)>,
) -> bool {
    &&& forall|x: (usize, usize)| #[trigger] released.contains(x)
        <==> (emptied.contains(x) && !unplaced_only(pre, p, x.0 as int, x.1 as int))
    &&& forall|x: (usize, usize)| #[trigger] dropped.contains(x)
        <==> (emptied.contains(x) && unplaced_only(pre, p, x.0 as int, x.1 as int))
}

pub open(crate) spec fn commit_unheld(pre: Contexts, p: Request, c: int, k: int) -> bool {
    &&& pre.decls@[c].kind == Kind::Append
    &&& p.tab@[c]@[k] is Shared
    &&& commit_passed(pre, p, c, k)
}

/// C13 Filled and C14 Windowed of private block `k` of running request `req`, in a context of
/// blocks of `b` positions and window `w` (`0` for none), `published` whether the digest of the
/// block's key over the request's record is one this layer published (`pubs`): the block
/// reaches past the committed positions, or the window still reads it and either the request
/// writes nothing (it keeps the blocks it fills) or the block is a duplicate a commit handed the
/// pool under its published key.
pub open(crate) spec fn spec_filled_own(req: Request, b: int, w: int, k: int, published: bool) -> bool {
    ||| (k + 1) * b > req.n as int
    ||| (req.no_write || published) && (w == 0 || (k + 1) * b + w > req.n as int)
}

/// The digest of the key of block `k` of appended context `c` of request `req` over its record
/// (what a commit publishes the block under).
pub open(crate) spec fn spec_own_digest(s: Contexts, req: Request, c: int, k: int) -> Seq<u8> {
    let decl = s.decls@[c];
    spec_block_digest(s.computation, c as nat, decl.by_content, decl.after as nat, req.salt@, req.rec@, req.inputs@, k, s.block_size as nat)
}

/// `spec_filled_own` of private block `(c, k)` of request `req` in state `s`.
pub open(crate) spec fn spec_filled_cell(s: Contexts, req: Request, c: int, k: int) -> bool {
    let d = spec_own_digest(s, req, c, k);
    spec_filled_own(req, s.block_size as int, s.decls@[c].window as int, k, s.pubs@.contains(d) || s.skipped@.contains(d))
}

/// The committed position past which a commit of `p` takes the blocks of context `c` it hands
/// the pool: the request's committed positions `n`, or, in a context without a window, its
/// publication watermark when that is lower. The watermark stays behind `n` only across commits
/// that landed while publication was suspended, so the first commit after publication resumes
/// also takes the blocks those commits kept private (a windowed context keeps at most its window
/// private, and only its newly filled blocks are taken).
pub open(crate) spec fn commit_from(pre: Contexts, p: Request, c: int) -> int {
    if pre.decls@[c].window == 0 && (p.published as int) < (p.n as int) {
        p.published as int
    } else {
        p.n as int
    }
}

/// The publication watermark a commit of `p` that keeps the request running leaves: the
/// committed position the step reaches, or, for a request that writes while publication is
/// suspended, the watermark it held (at most its committed positions), so that the first commit
/// after publication resumes takes the blocks this one kept private.
pub open(crate) spec fn commit_published(pre: Contexts, p: Request) -> int {
    if !pre.publishing && !p.no_write {
        if (p.published as int) < (p.n as int) { p.published as int } else { p.n as int }
    } else {
        commit_kept(p)
    }
}

/// Block `k` of context `c` is filled by the kept positions and was not handed the pool yet while
/// publication is active (it ends past `commit_from`: newly filled, or kept private by a commit
/// while publication was suspended): it is published, or, when the group holds its key already,
/// handed the pool as a duplicate and kept as the request's own. A request that writes nothing,
/// or any request while publication is suspended (`!pre.publishing`), keeps it as its own and
/// hands the pool nothing.
pub open(crate) spec fn commit_full(pre: Contexts, p: Request, c: int, k: int) -> bool {
    &&& pre.decls@[c].kind == Kind::Append
    &&& p.tab@[c]@[k] == Cell::Own
    &&& (k + 1) * (pre.block_size as int) > commit_from(pre, p, c)
    &&& (k + 1) * (pre.block_size as int) <= commit_kept(p)
    &&& !commit_passed(pre, p, c, k)
    &&& !p.no_write
    &&& pre.publishing
}

/// Block `k` of context `c` is newly filled by the kept positions while publication is suspended
/// (`!pre.publishing`): it stays private and its digest is recorded in ghost `skipped`.
pub open(crate) spec fn commit_skipped_cell(pre: Contexts, p: Request, c: int, k: int) -> bool {
    &&& pre.decls@[c].kind == Kind::Append
    &&& p.tab@[c]@[k] == Cell::Own
    &&& (k + 1) * (pre.block_size as int) > p.n as int
    &&& (k + 1) * (pre.block_size as int) <= commit_kept(p)
    &&& !commit_passed(pre, p, c, k)
    &&& !p.no_write
    &&& !pre.publishing
}

/// Block `k` of context `c` is newly filled by the kept positions while shared cache publication
/// is suppressed (`p.no_write || !pre.publishing`): it stays `Cell::Own` and is sealed privately
/// (`Output::Committed::sealed`) when the request continues (`!done`).
pub open(crate) spec fn commit_sealed(pre: Contexts, p: Request, c: int, k: int) -> bool {
    &&& pre.decls@[c].kind == Kind::Append
    &&& p.tab@[c]@[k] == Cell::Own
    &&& (k + 1) * (pre.block_size as int) > p.n as int
    &&& (k + 1) * (pre.block_size as int) <= commit_kept(p)
    &&& !commit_passed(pre, p, c, k)
    &&& (p.no_write || !pre.publishing)
}

/// The digest a filled block is published under: its key over the record the step leaves.
pub open(crate) spec fn commit_pub_bytes(pre: Contexts, p: Request, c: int, k: int) -> Seq<u8> {
    let decl = pre.decls@[c];
    spec_block_digest(pre.computation, c as nat, decl.by_content, decl.after as nat, p.salt@, p.steps@[0].record@, p.inputs@, k, pre.block_size as nat)
}

/// A filled block whose key a shared block of the group holds: a duplicate, which stays the
/// request's own.
pub open(crate) spec fn commit_dup(pre: Contexts, p: Request, c: int, k: int) -> bool {
    commit_full(pre, p, c, k) && pre.found(p.group as int, commit_pub_bytes(pre, p, c, k))
}

/// Whether cell `(c, k)` lies in one of the half-open ranges `adopted` whose shared blocks the
/// pool already holds in place for the request.
pub open(crate) spec fn commit_adopted(adopted: Seq<CellRange>, c: int, k: int) -> bool {
    exists|i: int| 0 <= i < adopted.len()
        && (#[trigger] adopted[i]).context as int == c
        && adopted[i].start as int <= k
        && k < adopted[i].end as int
}

/// A duplicate filled block that stays private (`Cell::Own`): any duplicate not already held
/// shared in place by the pool (`!commit_adopted`), opaque so `commit_cell` names the catalogue
/// lookup without unfolding it.
#[verifier::opaque]
pub open(crate) spec fn commit_kept_dup(
    pre: Contexts,
    p: Request,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
) -> bool {
    commit_dup(pre, p, c, k) && !commit_adopted(adopted, c, k)
}

pub open(crate) spec fn commit_fresh(pre: Contexts, p: Request, c: int, k: int) -> bool {
    commit_full(pre, p, c, k) && !pre.found(p.group as int, commit_pub_bytes(pre, p, c, k))
}

/// Whether `e` is the shared block a fresh filled block becomes.
pub open(crate) spec fn commit_fresh_entry(pre: Contexts, p: Request, c: int, k: int, e: Shared) -> bool {
    let decl = pre.decls@[c];
    let key = block_key_spec(pre.computation, c as nat, decl.by_content, decl.after as nat, p.steps@[0].record@, k, pre.block_size as int);
    &&& e.computation == pre.computation
    &&& e.ctx as int == c
    &&& e.form == key.form
    &&& e.id.is_none()
    &&& e.tokens@ == key.tokens
    &&& e.val@ == p.pval@[c][k]
}

/// The deepest block boundary the landing step crossed and committed (`0` for none).
pub open(crate) spec fn commit_boundary(pre: Contexts, p: Request) -> int {
    let b = pre.block_size as int;
    let s = p.steps@[0];
    let x = ((s.committed_pos as int) / b) * b;
    if x > s.base as int { x } else { 0 }
}

/// Whether overwritten context `c` takes a snapshot at the boundary (it is listed).
pub open(crate) spec fn commit_snap(pre: Contexts, p: Request, snapshots: Seq<usize>, c: int) -> bool {
    &&& pre.decls@[c].kind == Kind::Overwrite
    &&& snapshots.contains(c as usize)
    &&& commit_boundary(pre, p) > 0
}

pub open(crate) spec fn commit_snap_bytes(pre: Contexts, p: Request, c: int) -> Seq<u8> {
    spec_snap_digest(pre.computation, c as nat, p.salt@, p.steps@[0].record@, p.inputs@, commit_boundary(pre, p), pre.block_size as nat)
}

pub open(crate) spec fn commit_new_snap(pre: Contexts, p: Request, snapshots: Seq<usize>, c: int) -> bool {
    commit_snap(pre, p, snapshots, c) && !pre.found(p.group as int, commit_snap_bytes(pre, p, c))
}

/// Whether `e` is the shared block a new snapshot becomes: the state at the boundary.
pub open(crate) spec fn commit_snap_entry(pre: Contexts, p: Request, c: int, e: Shared) -> bool {
    let s = p.steps@[0];
    let d = commit_boundary(pre, p);
    &&& e.computation == pre.computation
    &&& e.ctx as int == c
    &&& e.form == KeyForm::Snapshot
    &&& e.id.is_none()
    &&& e.tokens@ == s.record@.subrange(0, d)
    &&& e.val@ == live_val_seq(pre.block_size as nat, state_at(pre.computation, c as nat, s.record@, d))
}

/// A slot of a private block the landing step computed past what was kept, which no later step
/// that ran wrote again, is cleared.
pub open(crate) spec fn commit_clear(pre: Contexts, p: Request, c: int, k: int, j: int) -> bool {
    let x = k * (pre.block_size as int) + j;
    let ahead = pre.decls@[c].ahead as nat;
    &&& x >= spec_written_max(commit_kept(p), commit_rest(p), ahead)
    &&& x < p.steps@[0].top as int + ahead as int
}

/// The new cell `(c, k)` of the landing request. An overwritten context that takes a snapshot
/// holds that snapshot alone: every snapshot it held before (the one its admission mapped, or one
/// an earlier commit took) is released, staying in the group's catalogue for later requests, so
/// a request holds at most one snapshot of each overwritten context however many boundaries it
/// commits. An overwritten context that takes none keeps its cells.
pub open(crate) spec fn commit_cell(
    pre: Contexts,
    p: Request,
    snapshots: Seq<usize>,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
    cell: Cell,
) -> bool {
    let b = pre.block_size as int;
    if commit_snap(pre, p, snapshots, c) && (k + 1) * b == commit_boundary(pre, p) {
        exists|x: Key| cell == Cell::Shared(x) && x.0@ == commit_snap_bytes(pre, p, c)
    } else if pre.decls@[c].kind == Kind::Append {
        if commit_dropped(pre, p, c, k) || commit_unheld(pre, p, c, k) {
            cell == Cell::Empty
        } else if commit_full(pre, p, c, k) && !commit_kept_dup(pre, p, adopted, c, k) {
            exists|x: Key| cell == Cell::Shared(x) && x.0@ == commit_pub_bytes(pre, p, c, k)
        } else {
            cell == p.tab@[c]@[k]
        }
    } else if commit_snap(pre, p, snapshots, c) {
        cell == Cell::Empty
    } else {
        cell == p.tab@[c]@[k]
    }
}

/// The digests of the blocks `0 .. k` of context `c` the kept positions of `p` newly fill.
pub open(crate) spec fn commit_row_pubs(pre: Contexts, p: Request, c: int, k: nat) -> Set<Seq<u8>>
    decreases k,
{
    if k == 0 {
        Set::empty()
    } else {
        let s = commit_row_pubs(pre, p, c, (k - 1) as nat);
        if commit_full(pre, p, c, k - 1) { s.insert(commit_pub_bytes(pre, p, c, k - 1)) } else { s }
    }
}

/// The digests of what a commit of `p` takes in the contexts `0 .. c`: the blocks the kept
/// positions newly fill and the snapshots.
pub open(crate) spec fn commit_taken_pubs(pre: Contexts, p: Request, snapshots: Seq<usize>, c: nat) -> Set<Seq<u8>>
    decreases c,
{
    if c == 0 {
        Set::empty()
    } else {
        let c1 = c - 1;
        let s = commit_taken_pubs(pre, p, snapshots, (c - 1) as nat).union(commit_row_pubs(pre, p, c1, pre.num_indices as nat));
        if commit_snap(pre, p, snapshots, c1) { s.insert(commit_snap_bytes(pre, p, c1)) } else { s }
    }
}

/// The published keys once a commit of `p` handed the pool every block its kept positions newly
/// filled and every snapshot it took, duplicates included.
pub open(crate) spec fn commit_pubs(pre: Contexts, p: Request, snapshots: Seq<usize>) -> Set<Seq<u8>> {
    pre.pubs@.union(commit_taken_pubs(pre, p, snapshots, pre.decls@.len()))
}

proof fn lemma_commit_row_pubs(pre: Contexts, p: Request, c: int, k: int, j: nat)
    requires
        0 <= k < j,
        commit_full(pre, p, c, k),
    ensures
        commit_row_pubs(pre, p, c, j).contains(commit_pub_bytes(pre, p, c, k)),
    decreases j,
{
    if k < j - 1 {
        lemma_commit_row_pubs(pre, p, c, k, (j - 1) as nat);
    }
}

proof fn lemma_commit_taken_pubs(pre: Contexts, p: Request, snapshots: Seq<usize>, c: int, x: Seq<u8>, j: nat)
    requires
        0 <= c < j,
        commit_row_pubs(pre, p, c, pre.num_indices as nat).contains(x)
            || (commit_snap(pre, p, snapshots, c) && x == commit_snap_bytes(pre, p, c)),
    ensures
        commit_taken_pubs(pre, p, snapshots, j).contains(x),
    decreases j,
{
    if c < j - 1 {
        lemma_commit_taken_pubs(pre, p, snapshots, c, x, (j - 1) as nat);
    }
}

/// A commit publishes every block its kept positions newly fill and keeps every key published
/// before.
pub(crate) proof fn lemma_commit_pubs(pre: Contexts, p: Request, snapshots: Seq<usize>)
    ensures
        pre.pubs@.subset_of(commit_pubs(pre, p, snapshots)),
        forall|c: int, k: int|
            0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int && #[trigger] commit_full(pre, p, c, k)
            ==> commit_pubs(pre, p, snapshots).contains(commit_pub_bytes(pre, p, c, k)),
{
    assert forall|c: int, k: int|
        0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int && #[trigger] commit_full(pre, p, c, k)
        implies commit_pubs(pre, p, snapshots).contains(commit_pub_bytes(pre, p, c, k))
    by {
        lemma_commit_row_pubs(pre, p, c, k, pre.num_indices as nat);
        lemma_commit_taken_pubs(pre, p, snapshots, c, commit_pub_bytes(pre, p, c, k), pre.decls@.len());
    };
}

/// The digests of the blocks `0 .. k` of context `c` skipped while publication was suspended.
pub open(crate) spec fn commit_row_skipped(pre: Contexts, p: Request, c: int, k: nat) -> Set<Seq<u8>>
    decreases k,
{
    if k == 0 {
        Set::empty()
    } else {
        let s = commit_row_skipped(pre, p, c, (k - 1) as nat);
        if commit_skipped_cell(pre, p, c, k - 1) { s.insert(commit_pub_bytes(pre, p, c, k - 1)) } else { s }
    }
}

/// The digests skipped by a commit of `p` across contexts `0 .. c`.
pub open(crate) spec fn commit_taken_skipped(pre: Contexts, p: Request, c: nat) -> Set<Seq<u8>>
    decreases c,
{
    if c == 0 {
        Set::empty()
    } else {
        commit_taken_skipped(pre, p, (c - 1) as nat)
            .union(commit_row_skipped(pre, p, c - 1, pre.num_indices as nat))
    }
}

/// Ghost `skipped` set after a commit of `p`.
pub open(crate) spec fn commit_skipped(pre: Contexts, p: Request) -> Set<Seq<u8>> {
    pre.skipped@.union(commit_taken_skipped(pre, p, pre.decls@.len()))
}

proof fn lemma_commit_row_skipped(pre: Contexts, p: Request, c: int, k: int, j: nat)
    requires
        0 <= k < j,
        commit_skipped_cell(pre, p, c, k),
    ensures
        commit_row_skipped(pre, p, c, j).contains(commit_pub_bytes(pre, p, c, k)),
    decreases j,
{
    if k < j - 1 {
        lemma_commit_row_skipped(pre, p, c, k, (j - 1) as nat);
    }
}

proof fn lemma_commit_taken_skipped(pre: Contexts, p: Request, c: int, x: Seq<u8>, j: nat)
    requires
        0 <= c < j,
        commit_row_skipped(pre, p, c, pre.num_indices as nat).contains(x),
    ensures
        commit_taken_skipped(pre, p, j).contains(x),
    decreases j,
{
    if c < j - 1 {
        lemma_commit_taken_skipped(pre, p, c, x, (j - 1) as nat);
    }
}

/// A commit while `!pre.publishing` records every filled block it left private in ghost `skipped`,
/// and keeps every key recorded before.
pub(crate) proof fn lemma_commit_skipped(pre: Contexts, p: Request)
    ensures
        pre.skipped@.subset_of(commit_skipped(pre, p)),
        forall|c: int, k: int|
            0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int && #[trigger] commit_skipped_cell(pre, p, c, k)
            ==> commit_skipped(pre, p).contains(commit_pub_bytes(pre, p, c, k)),
{
    assert forall|c: int, k: int|
        0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int && #[trigger] commit_skipped_cell(pre, p, c, k)
        implies commit_skipped(pre, p).contains(commit_pub_bytes(pre, p, c, k))
    by {
        lemma_commit_row_skipped(pre, p, c, k, pre.num_indices as nat);
        lemma_commit_taken_skipped(pre, p, c, commit_pub_bytes(pre, p, c, k), pre.decls@.len());
    };
}

/// `Contexts.tla` `Commit(r)`: the oldest step lands with the `snapshots` the caller lists, none
/// for a request that writes nothing or while publication is suspended.
#[verifier::opaque]
pub open(crate) spec fn spec_commit(
    pre: Contexts,
    post: Contexts,
    r: usize,
    snapshots: Seq<usize>,
    adopted: Seq<CellRange>,
) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() > 0
    &&& pre.reqs@[r as int].steps@[0].forwarded
    &&& (pre.reqs@[r as int].no_write || !pre.publishing) ==> snapshots.len() == 0
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        let g = p.group as int;
        let s = p.steps@[0];
        let r2 = s.record@;
        let m = s.committed_pos as int;
        let done = r2.len() >= pre.max_len as int;
        // The shared blocks: the group gains the fresh filled blocks and new snapshots.
        &&& spec_shared_same_except(pre, post, g)
        &&& forall|x: Key| #[trigger] post.has(g, x) <==> (
            pre.has(g, x)
            || (exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && commit_fresh(pre, p, c, k)
                && x.0@ == commit_pub_bytes(pre, p, c, k))
            || (exists|c: int| 0 <= c < nc && commit_new_snap(pre, p, snapshots, c)
                && x.0@ == commit_snap_bytes(pre, p, c)))
        &&& forall|x: Key| pre.has(g, x) ==> #[trigger] post.entry(g, x) == pre.entry(g, x)
        &&& forall|x: Key| post.has(g, x) && !pre.has(g, x) ==> (
            (exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && commit_fresh(pre, p, c, k)
                && x.0@ == commit_pub_bytes(pre, p, c, k) && commit_fresh_entry(pre, p, c, k, #[trigger] post.entry(g, x)))
            || (exists|c: int| 0 <= c < nc && commit_new_snap(pre, p, snapshots, c)
                && x.0@ == commit_snap_bytes(pre, p, c) && commit_snap_entry(pre, p, c, post.entry(g, x))))
        // The record holds the token after the positions that stood.
        &&& post.ever@ == add_prefixes(pre.ever@, r2, (m + 1) as nat)
        &&& post.pubs@ == commit_pubs(pre, p, snapshots)
        &&& post.skipped@ == commit_skipped(pre, p)
        &&& q.rec@ == r2
        &&& q.inputs@ == p.inputs@
        &&& q.salt@ == p.salt@
        &&& q.skip_reading_prefix_cache == p.skip_reading_prefix_cache
        &&& q.no_write == p.no_write
        &&& q.group == p.group
        &&& spec_chain_ok(q, pre.block_size as nat)
        &&& spec_req_shape(q, nc, ni, pre.block_size as nat)
        &&& if done {
            &&& q.state == RequestState::Done
            &&& q.n == 0
            &&& q.published == 0
            &&& q.steps@.len() == 0
            &&& spec_cells_released(q, pre.block_size as nat)
        } else {
            &&& q.state == RequestState::Running
            &&& q.n as int == m
            &&& q.published as int == commit_published(pre, p)
            &&& q.steps@ == commit_rest(p)
            &&& q.live@ == p.live@
            &&& q.lval@ == p.lval@
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                let cell = #[trigger] q.tab@[c]@[k];
                &&& commit_cell(pre, p, snapshots, adopted, c, k, cell)
                &&& cell == Cell::Own ==> forall|j: int| 0 <= j < b ==>
                    #[trigger] q.pval@[c][k][j] == if commit_clear(pre, p, c, k, j) { None } else { p.pval@[c][k][j] }
                &&& cell != Cell::Own ==> q.pval@[c][k] == blank_val(pre.block_size as nat)
            }
        }
    })
}

/// Whether `Discard(r)` is enabled: `r` waits or runs.
pub open(crate) spec fn spec_discard_enabled(pre: Contexts, r: usize) -> bool {
    &&& (r as int) < pre.reqs@.len()
    &&& (pre.reqs@[r as int].state == RequestState::Running
        || pre.reqs@[r as int].state == RequestState::Waiting)
}

/// `Contexts.tla` `Discard(r)`: a waiting or running request ends, whatever steps it has in
/// flight; none of them commits and every position it holds is released.
#[verifier::opaque]
pub open(crate) spec fn spec_discard(pre: Contexts, post: Contexts, r: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& spec_others_same(pre, post, r as int)
    &&& spec_discard_enabled(pre, r)
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        &&& q.state == RequestState::Done
        &&& q.n == 0
        &&& q.published == 0
        &&& q.steps@.len() == 0
        &&& spec_same_record(q, p)
        &&& spec_req_shape(q, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat)
        &&& spec_cells_released(q, pre.block_size as nat)
    })
}

/// Whether `Preempt(r)` is enabled: `r` runs with no step in flight.
pub open(crate) spec fn spec_preempt_enabled(pre: Contexts, r: usize) -> bool {
    &&& (r as int) < pre.reqs@.len()
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() == 0
}

/// `Contexts.tla` `Preempt(r)`: an idle running request gives up its positions and waits.
#[verifier::opaque]
pub open(crate) spec fn spec_preempt(pre: Contexts, post: Contexts, r: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Running
    &&& pre.reqs@[r as int].steps@.len() == 0
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        &&& q.state == RequestState::Waiting
        &&& q.n == 0
        &&& q.published == 0
        &&& q.steps@.len() == 0
        &&& spec_same_record(q, p)
        &&& spec_req_shape(q, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat)
        &&& spec_cells_released(q, pre.block_size as nat)
    })
}

/// `Contexts.tla` `Reclaim(g, key)`: the shared block the pool names `block` is dropped when no
/// request of its group holds it.
#[verifier::opaque]
pub open(crate) spec fn spec_reclaim(pre: Contexts, post: Contexts, block: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& post.reqs@ == pre.reqs@
    &&& exists|g: int, x: Key| #[trigger] pre.has(g, x) && pre.entry(g, x).id == Some(block) && {
        &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && pre.reqs@[rr].group as int == g ==> !#[trigger] pre.holds(rr, x)
        &&& spec_shared_same_except(pre, post, g)
        &&& post.shared@[g].map_view() == pre.shared@[g].map_view().remove(x)
    }
}

/// The host tier's map is well formed. Opaque, so that the map's hash-table facts stay out of
/// every proof that does not touch the tier.
#[verifier::opaque]
pub open(crate) spec fn tier_wf(tier: DenseMap<Key, Shared>) -> bool {
    tier.wf()
}

/// C16 (`TierKeyed`) over the blocks the host tier holds: each holds what its key names, and a
/// prefix or snapshot key there names a prefix some request committed. A free function of the
/// tier, the committed prefixes and the block size, so that an input that changes none of them
/// keeps it by congruence.
#[verifier::opaque]
pub open(crate) spec fn tier_inv(tier: Map<Key, Shared>, ever: Set<Seq<Token>>, b: nat) -> bool {
    forall|d: Key| #[trigger] tier.contains_key(d) ==> {
        let e = tier[d];
        &&& e.val@.len() == b as int
        &&& e.val@ =~= key_content(e.spec_key(), b)
        &&& e.form != KeyForm::Content ==> ever.contains(e.tokens@)
    }
}

/// The tier's copy of shared block `e`: its key and content, no pool identity.
pub open(crate) spec fn tier_copy(e: Shared) -> Shared {
    Shared { computation: e.computation, ctx: e.ctx, form: e.form, id: None, fenced: false, tokens: e.tokens, val: e.val }
}

/// Group `g`'s copy of the tier's block `e`, under the pool's identity `block`.
pub open(crate) spec fn loaded_copy(e: Shared, block: usize) -> Shared {
    Shared { computation: e.computation, ctx: e.ctx, form: e.form, id: Some(block), fenced: false, tokens: e.tokens, val: e.val }
}

/// `Contexts.tla` `Store(g, key)`: the pool's copy of shared block `block` of `group` to the
/// tier completed; the tier, which did not hold its digest, holds it from now on.
#[verifier::opaque]
pub open(crate) spec fn spec_store(pre: Contexts, post: Contexts, group: usize, block: usize) -> bool {
    let g = group as int;
    &&& spec_same_dims(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& post.reqs@ == pre.reqs@
    &&& exists|x: Key| #[trigger] pre.has(g, x) && pre.entry(g, x).id == Some(block) && {
        &&& !pre.tier.map_view().contains_key(x)
        &&& post.tier.map_view() == pre.tier.map_view().insert(x, tier_copy(pre.entry(g, x)))
    }
}

/// `Contexts.tla` `Load(g, key)`: the pool loaded the tier's block under `digest` into `group`
/// as block `block`; the group, which did not know the digest, knows it with the tier's content.
/// The block is of a context the layer declared.
#[verifier::opaque]
pub open(crate) spec fn spec_load(pre: Contexts, post: Contexts, group: usize, block: usize, digest: Key) -> bool {
    let g = group as int;
    let e = pre.tier.map_view()[digest];
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& post.reqs@ == pre.reqs@
    &&& g < pre.shared@.len()
    &&& pre.tier.map_view().contains_key(digest)
    &&& e.ctx < pre.decls@.len()
    &&& !pre.has(g, digest)
    &&& forall|gg: int, x: Key| #[trigger] pre.has(gg, x) ==> pre.entry(gg, x).id != Some(block)
    &&& spec_shared_same_except(pre, post, g)
    &&& post.shared@[g].map_view() == pre.shared@[g].map_view().insert(digest, loaded_copy(e, block))
}

/// `Contexts.tla` `Demote(g, key)`: unheld shared block `block` leaves its group, the tier
/// keeping its copy (or already holding the digest).
#[verifier::opaque]
pub open(crate) spec fn spec_demote(pre: Contexts, post: Contexts, block: usize) -> bool {
    &&& spec_same_dims(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& post.reqs@ == pre.reqs@
    &&& exists|g: int, x: Key| #[trigger] pre.has(g, x) && pre.entry(g, x).id == Some(block) && {
        &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && pre.reqs@[rr].group as int == g ==> !#[trigger] pre.holds(rr, x)
        &&& spec_shared_same_except(pre, post, g)
        &&& post.shared@[g].map_view() == pre.shared@[g].map_view().remove(x)
        &&& post.tier.map_view() == if pre.tier.map_view().contains_key(x) {
                pre.tier.map_view()
            } else {
                pre.tier.map_view().insert(x, tier_copy(pre.entry(g, x)))
            }
    }
}

/// `Contexts.tla` `TierLearned(key)`: the pool states its host tier holds a block under `key`,
/// whose digest is `digest` (one another scheduler stored). The tier, which did not hold the
/// digest, holds the content the key names, with no pool identity; a prefix or a snapshot is of
/// a prefix its publisher committed. The key is of a context the layer declared, and never a
/// tail's.
#[verifier::opaque]
pub open(crate) spec fn spec_tier_learned(pre: Contexts, post: Contexts, key: SpecKey, digest: Key) -> bool {
    &&& spec_same_dims(pre, post)
    &&& post.computation == pre.computation
    &&& spec_shared_same(pre, post)
    &&& post.reqs@ == pre.reqs@
    &&& key.ctx < pre.decls@.len()
    &&& key.form != KeyForm::Tail
    &&& !pre.tier.map_view().contains_key(digest)
    &&& post.ever@ == if key.form == KeyForm::Content { pre.ever@ } else { pre.ever@.insert(key.tokens) }
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& post.tier.map_view() == pre.tier.map_view().insert(digest, post.tier.map_view()[digest])
    &&& ({
        let e = post.tier.map_view()[digest];
        &&& e.spec_key() == key
        &&& e.id.is_none()
        &&& e.val@ == key_content(key, pre.block_size as nat)
    })
}

/// `TierEvict(digest)`: the pool's host tier no longer holds `digest`; the tier drops it and
/// nothing else changes.
#[verifier::opaque]
pub open(crate) spec fn spec_tier_evict(pre: Contexts, post: Contexts, digest: Key) -> bool {
    &&& spec_same_dims(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& post.reqs@ == pre.reqs@
    &&& pre.tier.map_view().contains_key(digest)
    &&& post.tier.map_view() == pre.tier.map_view().remove(digest)
}

/// `Contexts.tla` `Learned(g, key)`: the pool states it holds shared block `block` of `group`
/// under `key`. A block the layer knows by that digest takes the pool's identity, whether or not
/// it had one (a commit's duplicate learns the identity of the copy the pool kept: the same
/// one, or the request's own copy's when the pool held none); another is added, its preimage
/// taken as committed by its publisher. No other block has the identity, so identities stay
/// unique. The published keys are this layer's own (`pubs`), which a block the pool states
/// does not add to.
#[verifier::opaque]
pub open(crate) spec fn spec_learned(pre: Contexts, post: Contexts, group: usize, block: usize, key: SpecKey, digest: Key) -> bool {
    let g = group as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& post.reqs@ == pre.reqs@
    &&& g < pre.shared@.len()
    &&& key.ctx < pre.decls@.len()
    &&& forall|gg: int, x: Key| #[trigger] pre.has(gg, x) && !(gg == g && x == digest) ==> pre.entry(gg, x).id != Some(block)
    &&& spec_shared_same_except(pre, post, g)
    &&& if pre.has(g, digest) {
        let e = pre.entry(g, digest);
        &&& e.computation == key.computation
        &&& e.ctx as nat == key.ctx
        &&& e.form == key.form
        &&& post.ever@ == pre.ever@
        &&& forall|x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x)
        &&& forall|x: Key| pre.has(g, x) && x != digest ==> #[trigger] post.entry(g, x) == pre.entry(g, x)
        &&& ({
            let f = post.entry(g, digest);
            &&& f.computation == e.computation
            &&& f.ctx == e.ctx
            &&& f.form == e.form
            &&& f.id == Some(block)
            &&& f.tokens@ == e.tokens@
            &&& f.val@ == e.val@
        })
    } else {
        &&& post.ever@ == if key.form == KeyForm::Content { pre.ever@ } else { pre.ever@.insert(key.tokens) }
        &&& forall|x: Key| #[trigger] post.has(g, x) <==> (pre.has(g, x) || x == digest)
        &&& forall|x: Key| pre.has(g, x) ==> #[trigger] post.entry(g, x) == pre.entry(g, x)
        &&& ({
            let f = post.entry(g, digest);
            &&& f.computation == key.computation
            &&& f.ctx as nat == key.ctx
            &&& f.form == key.form
            &&& f.id == Some(block)
            &&& f.tokens@ == key.tokens
            &&& f.val@ == key_content(key, pre.block_size as nat)
        })
    }
}

/// `Fault(g)` is enabled: a running request of group `group` has steps in flight.
pub open(crate) spec fn spec_fault_enabled(pre: Contexts, group: usize) -> bool {
    exists|r: int| 0 <= r < pre.reqs@.len() && (#[trigger] pre.reqs@[r]).state == RequestState::Running
        && pre.reqs@[r].steps@.len() > 0 && pre.reqs@[r].group == group
}

/// `Contexts.tla` `Fault(g)`: the steps in flight on group `group` are lost. A request of the
/// group whose overwritten value a lost step settled starts again; another keeps its committed
/// positions and loses the rest; a request of another group is untouched.
#[verifier::opaque]
pub open(crate) spec fn spec_fault(pre: Contexts, post: Contexts, group: usize) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& post.reqs@.len() == pre.reqs@.len()
    &&& spec_fault_enabled(pre, group)
    &&& forall|r: int| 0 <= r < pre.reqs@.len() ==> {
        let p = #[trigger] pre.reqs@[r];
        let q = post.reqs@[r];
        let lost = p.state == RequestState::Running && p.steps@.len() > 0 && p.group == group;
        let invalid = lost && spec_ran_count(p.steps@) > 0 && pre.has_overwritten_spec();
        if !lost {
            q == p
        } else if invalid {
            &&& q.state == RequestState::Waiting
            &&& q.n == 0
            &&& q.published == 0
            &&& q.steps@.len() == 0
            &&& spec_same_record(q, p)
            &&& spec_req_shape(q, nc, ni, pre.block_size as nat)
            &&& spec_cells_released(q, pre.block_size as nat)
        } else {
            &&& q.state == RequestState::Running
            &&& q.n == p.n
            &&& q.steps@.len() == 0
            &&& spec_same_record(q, p)
            &&& q.live@ == p.live@
            &&& q.lval@ == p.lval@
            &&& spec_req_shape(q, nc, ni, pre.block_size as nat)
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                let past = pre.decls@[c].kind == Kind::Append && k * b >= p.n as int;
                &&& #[trigger] q.tab@[c]@[k] == if past { Cell::Empty } else { p.tab@[c]@[k] }
                &&& past ==> q.pval@[c][k] == blank_val(pre.block_size as nat)
                &&& !past ==> forall|j: int| 0 <= j < b ==>
                    #[trigger] q.pval@[c][k][j] == if k * b + j >= p.n as int { None } else { p.pval@[c][k][j] }
            }
        }
    }
}

/// `Contexts.tla` `Replace`: the packages are replaced at a step boundary by ones with
/// computation digest `computation` (and `decls`, when given); every running request gives up its
/// contexts and waits. Returning to an earlier computation digest re-hits blocks previously
/// published under it.
#[verifier::opaque]
pub open(crate) spec fn spec_replace(
    pre: Contexts,
    post: Contexts,
    computation: Key,
    decls: Option<Seq<ContextDecl>>,
) -> bool {
    let nd = match decls { Some(ds) => ds, None => pre.decls@ };
    &&& post.block_size == pre.block_size
    &&& post.max_len == pre.max_len
    &&& post.max_bound == pre.max_bound
    &&& post.max_in_flight == pre.max_in_flight
    &&& post.max_ahead == pre.max_ahead
    &&& post.num_indices == pre.num_indices
    &&& post.publishing == pre.publishing
    &&& post.tier == pre.tier
    &&& post.shared@.len() == pre.shared@.len()
    &&& forall|g: int| 0 <= g < post.shared@.len() ==> (#[trigger] post.shared@[g]).wf()
    &&& post.decls@ == nd
    &&& forall|c: int| 0 <= c < post.decls@.len() ==> pre.decl_ok(#[trigger] post.decls@[c])
    &&& Contexts::cells_fit(pre.reqs@.len() as int, nd.len() as int)
    &&& post.computation == computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& forall|r: int| 0 <= r < pre.reqs@.len() ==> (#[trigger] pre.reqs@[r]).steps@.len() == 0
    &&& post.reqs@.len() == pre.reqs@.len()
    &&& forall|r: int| 0 <= r < pre.reqs@.len() ==> {
        let p = #[trigger] pre.reqs@[r];
        let q = post.reqs@[r];
        &&& q.state == if p.state == RequestState::Running { RequestState::Waiting } else { p.state }
        &&& q.n == 0
        &&& q.published == if p.state == RequestState::Running { 0 } else { p.published }
        &&& q.steps@.len() == 0
        &&& spec_same_record(q, p)
        &&& spec_req_shape(q, nd.len() as int, pre.num_indices as int, pre.block_size as nat)
        &&& spec_cells_released(q, pre.block_size as nat)
    }
}

/// The declarations a `Replace` states, as `spec_replace` takes them.
pub open(crate) spec fn decls_view(decls: Option<Vec<ContextDecl>>) -> Option<Seq<ContextDecl>> {
    match decls {
        Some(ds) => Some(ds@),
        None => None,
    }
}

/// `Replace` is enabled: no step is in flight anywhere, and every declaration it states (`decls`,
/// when given) is one the layer runs within its indices.
pub open(crate) spec fn spec_replace_enabled(pre: Contexts, decls: Option<Seq<ContextDecl>>) -> bool {
    &&& forall|r: int| 0 <= r < pre.reqs@.len() ==> (#[trigger] pre.reqs@[r]).steps@.len() == 0
    &&& match decls {
        Some(ds) => spec_decls_ok(pre, ds)
            && Contexts::cells_fit(pre.reqs@.len() as int, ds.len() as int),
        None => true,
    }
}

/// Every declaration of `ds` is one the layer runs within its indices.
pub open(crate) spec fn spec_decls_ok(pre: Contexts, ds: Seq<ContextDecl>) -> bool {
    forall|c: int| 0 <= c < ds.len() ==> pre.decl_ok(#[trigger] ds[c])
}

/// `Contexts.tla` `Move(r, g2)`: a request changes groups at a step boundary; a shared block it
/// holds that the new group lacks is copied there under its key.
#[verifier::opaque]
pub open(crate) spec fn spec_move(pre: Contexts, post: Contexts, r: usize, group: usize) -> bool {
    let g2 = group as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& (r as int) < pre.reqs@.len()
    &&& g2 < pre.shared@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        let g1 = p.group as int;
        &&& g2 != g1
        &&& p.steps@.len() == 0
        &&& (p.state == RequestState::Waiting || p.state == RequestState::Running)
        &&& q.group == group
        &&& q.state == p.state
        &&& q.n == p.n
        &&& q.rec@ == p.rec@
        &&& q.inputs@ == p.inputs@
        &&& q.salt@ == p.salt@
        &&& q.skip_reading_prefix_cache == p.skip_reading_prefix_cache
        &&& q.no_write == p.no_write
        &&& q.chain@ == p.chain@
        &&& q.steps@.len() == 0
        &&& spec_same_cells(q, p)
        &&& spec_shared_same_except(pre, post, g2)
        &&& forall|x: Key| #[trigger] post.has(g2, x) <==> (pre.has(g2, x) || pre.holds(r as int, x))
        &&& forall|x: Key| pre.has(g2, x) ==> #[trigger] post.entry(g2, x) == pre.entry(g2, x)
        &&& forall|x: Key| !pre.has(g2, x) && pre.holds(r as int, x) ==> {
            let e = pre.entry(g1, x);
            let f = #[trigger] post.entry(g2, x);
            &&& f.computation == e.computation
            &&& f.ctx == e.ctx
            &&& f.form == e.form
            &&& f.id.is_none()
            &&& f.tokens@ == e.tokens@
            &&& f.val@ == e.val@
        }
    })
}

/// C11 (`Recorded`): a request's record only grows by appending, except a slot that is
/// forgotten or reused (the record of the request that arrives in it starts there).
pub open(crate) spec fn spec_recorded(pre: Contexts, post: Contexts) -> bool {
    forall|r: int| 0 <= r < pre.reqs@.len() && r < post.reqs@.len()
        && (#[trigger] pre.reqs@[r]).state != RequestState::Free
        && post.reqs@[r].state != RequestState::Free ==> {
        &&& post.reqs@[r].rec@.len() >= pre.reqs@[r].rec@.len()
        &&& post.reqs@[r].rec@.subrange(0, pre.reqs@[r].rec@.len() as int) =~= pre.reqs@[r].rec@
    }
}

/// C7 (`HandoffKeeps`): a running request that changes groups keeps running with every
/// position it holds.
pub open(crate) spec fn spec_handoff_keeps(pre: Contexts, post: Contexts) -> bool {
    forall|r: int| 0 <= r < pre.reqs@.len() && r < post.reqs@.len()
        && (#[trigger] post.reqs@[r]).group != pre.reqs@[r].group
        && pre.reqs@[r].state == RequestState::Running ==>
        post.reqs@[r].state == RequestState::Running && post.reqs@[r].n == pre.reqs@[r].n
}

/// C8 (`FaultKeeps`): a lost step costs a running request nothing but its own positions,
/// unless it overwrote a value in place.
pub open(crate) spec fn spec_fault_keeps(pre: Contexts, post: Contexts) -> bool {
    forall|r: int| 0 <= r < pre.reqs@.len() && r < post.reqs@.len()
        && (#[trigger] pre.reqs@[r]).state == RequestState::Running
        && (spec_ran_count(pre.reqs@[r].steps@) == 0 || !pre.has_overwritten_spec()) ==>
        post.reqs@[r].state == RequestState::Running && post.reqs@[r].n == pre.reqs@[r].n
}

/// `Contexts.tla` `Forget(r)`: an ended request's slot becomes reusable; its record goes.
#[verifier::opaque]
pub open(crate) spec fn spec_forget(pre: Contexts, post: Contexts, r: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& post.skipped@ == pre.skipped@
    &&& spec_shared_same(pre, post)
    &&& (r as int) < pre.reqs@.len()
    &&& spec_others_same(pre, post, r as int)
    &&& pre.reqs@[r as int].state == RequestState::Done
    &&& ({
        let p = pre.reqs@[r as int];
        let q = post.reqs@[r as int];
        &&& q.state == RequestState::Free
        &&& q.n == 0
        &&& q.group == p.group
        &&& q.rec@.len() == 0
        &&& q.inputs@.len() == 0
        &&& q.salt@.len() == 0
        &&& q.chain@.len() == 0
        &&& q.steps@.len() == 0
        &&& spec_same_cells(q, p)
    })
}

} // verus!
