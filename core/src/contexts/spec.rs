#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use super::types::Contexts;
#[cfg(verus_keep_ghost)]
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Arithmetic, set-counting, and content specifications
// ---------------------------------------------------------------------------

pub open spec fn block_of(i: int, b: int) -> int {
    i / b
}

pub open spec fn slot_of(i: int, b: int) -> int {
    i % b
}

pub open spec fn reads_pos(window: nat, n: nat, i: nat) -> bool {
    window == 0 || i + window >= n
}

pub open spec fn pos_content(
    ver: nat,
    c: nat,
    by_content: bool,
    s: Seq<Token>,
    i: int,
) -> SpecContent {
    if by_content {
        SpecContent { ver, ctx: c, tokens: seq![s[i]] }
    } else {
        SpecContent { ver, ctx: c, tokens: s.subrange(0, i + 1) }
    }
}

pub open spec fn state_at(ver: nat, c: nat, s: Seq<Token>, d: int) -> SpecContent {
    SpecContent { ver, ctx: c, tokens: s.subrange(0, d) }
}

pub open spec fn block_key_spec(
    ver: nat,
    c: nat,
    by_content: bool,
    s: Seq<Token>,
    k: int,
    b: int,
) -> SpecKey {
    if by_content {
        SpecKey { ver, ctx: c, form: KeyForm::Content, tokens: s.subrange(k * b, (k + 1) * b) }
    } else {
        SpecKey { ver, ctx: c, form: KeyForm::Prefix, tokens: s.subrange(0, (k + 1) * b) }
    }
}

pub open spec fn snap_key_spec(ver: nat, c: nat, s: Seq<Token>, d: int) -> SpecKey {
    SpecKey { ver, ctx: c, form: KeyForm::Snapshot, tokens: s.subrange(0, d) }
}

pub open spec fn key_content(key: SpecKey, b: nat) -> Seq<Option<SpecContent>> {
    Seq::new(
        b,
        |j: int| match key.form {
            KeyForm::Content => Some(SpecContent { ver: key.ver, ctx: key.ctx, tokens: seq![key.tokens[j]] }),
            KeyForm::Prefix => Some(
                SpecContent {
                    ver: key.ver,
                    ctx: key.ctx,
                    tokens: key.tokens.subrange(0, key.tokens.len() - b + j + 1),
                }
            ),
            KeyForm::Snapshot => if j == 0 {
                Some(SpecContent { ver: key.ver, ctx: key.ctx, tokens: key.tokens })
            } else {
                None
            },
        },
    )
}

pub open spec fn blank_val(b: nat) -> Seq<Option<SpecContent>> {
    Seq::new(b, |_j: int| None)
}

pub open spec fn live_val_seq(b: nat, v: SpecContent) -> Seq<Option<SpecContent>> {
    Seq::new(b, |j: int| if j == 0 { Some(v) } else { None })
}

pub open spec fn step_index(k: int, base: int, top: int, b: int) -> bool {
    k * b < top && (k + 1) * b > base
}

/// Sum of reserved `bound` across a sequence of in-flight steps (`Contexts.tla` `SumBounds`).
pub open spec fn spec_sum_bounds(steps: Seq<Step>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        spec_sum_bounds(steps.drop_last()) + steps.last().bound as nat
    }
}

/// Length of the leading forwarded prefix of `steps` (`Contexts.tla` `LastRan`).
pub open spec fn spec_ran_count(steps: Seq<Step>) -> nat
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

/// Highest position reserved by `req` (`Contexts.tla` `Upper`).
pub open spec fn spec_upper(req: Request) -> int {
    req.n as int + spec_sum_bounds(req.steps@) as int
}

/// Device committed position for `req` (`Contexts.tla` `DevN`).
pub open spec fn spec_dev_n(req: Request) -> int {
    let rc = spec_ran_count(req.steps@);
    if rc == 0 {
        req.n as int
    } else {
        req.steps@[(rc - 1) as int].committed_pos as int
    }
}

/// Device token record for `req` (`Contexts.tla` `DevRec`).
pub open spec fn spec_dev_rec(req: Request) -> Seq<Token> {
    let rc = spec_ran_count(req.steps@);
    if rc == 0 {
        req.rec@
    } else {
        req.steps@[(rc - 1) as int].out@
    }
}

/// Highest position written by `kept` or any forwarded step in `rest` (`Contexts.tla` `written`).
pub open spec fn spec_written_max(kept: int, rest: Seq<Step>) -> int
    decreases rest.len(),
{
    if rest.len() == 0 {
        kept
    } else {
        let prev = spec_written_max(kept, rest.drop_last());
        if rest.last().forwarded && (rest.last().top as int) > prev {
            rest.last().top as int
        } else {
            prev
        }
    }
}

pub(super) proof fn lemma_sum_bounds_push(steps: Seq<Step>, s: Step)
    ensures
        spec_sum_bounds(steps.push(s)) == spec_sum_bounds(steps) + s.bound as nat,
{
    assert(steps.push(s).drop_last() =~= steps);
}

pub(super) proof fn lemma_sum_bounds_tail(steps: Seq<Step>)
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

pub(super) proof fn lemma_sum_bounds_update(steps: Seq<Step>, idx: int, s: Step)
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

pub(super) proof fn lemma_sum_bounds_subrange_mono(steps: Seq<Step>, i: int, j: int)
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

pub(super) proof fn lemma_sum_bounds_subrange_update(
    steps: Seq<Step>,
    idx: int,
    s: Step,
    k: int,
)
    requires
        0 <= idx < steps.len(),
        s.bound == steps[idx].bound,
        0 <= k <= steps.len(),
    ensures
        spec_sum_bounds(steps.update(idx, s).subrange(0, k))
            == spec_sum_bounds(steps.subrange(0, k)),
{
    if idx < k {
        assert(steps.update(idx, s).subrange(0, k) =~= steps.subrange(0, k).update(idx, s));
        lemma_sum_bounds_update(steps.subrange(0, k), idx, s);
    } else {
        assert(steps.update(idx, s).subrange(0, k) =~= steps.subrange(0, k));
    }
}

pub(super) proof fn lemma_sum_bounds_tail_subrange(steps: Seq<Step>, k: int)
    requires
        steps.len() > 0,
        1 <= k <= steps.len(),
    ensures
        spec_sum_bounds(steps.subrange(0, k))
            == steps[0].bound as nat
                + spec_sum_bounds(steps.subrange(1, steps.len() as int).subrange(0, k - 1)),
{
    let sub = steps.subrange(0, k);
    lemma_sum_bounds_tail(sub);
    assert(sub.subrange(1, k) =~= steps.subrange(1, steps.len() as int).subrange(0, k - 1));
}

pub(super) proof fn lemma_ran_count_props(steps: Seq<Step>)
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

pub(super) proof fn lemma_ran_count_push_unfwd(steps: Seq<Step>, s: Step)
    requires
        !s.forwarded,
    ensures
        spec_ran_count(steps.push(s)) == spec_ran_count(steps),
{
    assert(steps.push(s).drop_last() =~= steps);
}

pub(super) proof fn lemma_ran_count_update_fwd(steps: Seq<Step>, idx: int, s: Step)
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

pub(super) proof fn lemma_ran_count_tail_fwd(steps: Seq<Step>)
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

pub(super) proof fn lemma_written_max_props(kept: int, rest: Seq<Step>)
    ensures
        spec_written_max(kept, rest) >= kept,
        forall|j: int| 0 <= j < rest.len() && rest[j].forwarded ==>
            (rest[j].top as int) <= spec_written_max(kept, rest),
    decreases rest.len(),
{
    if rest.len() > 0 {
        let p = rest.drop_last();
        lemma_written_max_props(kept, p);
        assert forall|j: int| 0 <= j < rest.len() && rest[j].forwarded implies
            (rest[j].top as int) <= spec_written_max(kept, rest)
        by {
            if j < rest.len() - 1 {
                assert(rest[j] == p[j]);
            } else {
                assert(rest[j] == rest.last());
            }
        };
    }
}

pub(super) proof fn lemma_step_chain_bounds(req: Request, max_len: int)
    requires
        req.state == RequestState::Running,
        (req.n as int) < req.rec@.len(),
        spec_upper(req) <= max_len,
        forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded,
        forall|j: int| 0 <= j < req.steps@.len() && req.steps@[j].forwarded ==> {
            let s = #[trigger] req.steps@[j];
            let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
            let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
            &&& s.base as int == prev_n
            &&& s.top as int == s.base as int + s.bound as int
            &&& s.base < s.committed_pos
            &&& s.committed_pos <= s.top
            &&& s.out@.len() >= prev_rec.len()
            &&& (s.committed_pos as int) < s.out@.len()
            &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
        },
    ensures
        req.n as int <= spec_dev_n(req),
        spec_dev_n(req) <= spec_upper(req),
        spec_dev_n(req) <= max_len,
        spec_dev_n(req) < spec_dev_rec(req).len(),
        spec_dev_rec(req).len() >= req.rec@.len(),
        spec_dev_rec(req).subrange(0, req.rec@.len() as int) =~= req.rec@,
        forall|j: int| 0 <= j < spec_ran_count(req.steps@) as int ==> {
            let s = #[trigger] req.steps@[j];
            &&& req.n as int <= s.base as int
            &&& (s.committed_pos as int) <= (s.top as int)
            &&& (s.top as int) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int
            &&& (s.top as int) <= spec_upper(req)
            &&& (s.committed_pos as int) <= spec_dev_n(req)
            &&& s.out@.len() <= spec_dev_rec(req).len()
            &&& spec_dev_rec(req).subrange(0, s.out@.len() as int) =~= s.out@
        },
{
    lemma_ran_count_props(req.steps@);
    let rc = spec_ran_count(req.steps@) as int;
    lemma_step_chain_prefix(req, max_len, rc);
}

#[verifier::spinoff_prover]
#[verifier::rlimit(60)]
proof fn lemma_step_chain_prefix(req: Request, max_len: int, k: int)
    requires
        req.state == RequestState::Running,
        (req.n as int) < req.rec@.len(),
        spec_upper(req) <= max_len,
        0 <= k <= spec_ran_count(req.steps@) as int,
        forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded,
        forall|j: int| 0 <= j < req.steps@.len() && req.steps@[j].forwarded ==> {
            let s = #[trigger] req.steps@[j];
            let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
            let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
            &&& s.base as int == prev_n
            &&& s.top as int == s.base as int + s.bound as int
            &&& s.base < s.committed_pos
            &&& s.committed_pos <= s.top
            &&& s.out@.len() >= prev_rec.len()
            &&& (s.committed_pos as int) < s.out@.len()
            &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
        },
    ensures
        ({
            let cur_n = if k == 0 { req.n as int } else { req.steps@[k - 1].committed_pos as int };
            let cur_rec = if k == 0 { req.rec@ } else { req.steps@[k - 1].out@ };
            &&& req.n as int <= cur_n
            &&& cur_n <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, k)) as int
            &&& cur_n <= spec_upper(req)
            &&& cur_n < cur_rec.len()
            &&& cur_rec.len() >= req.rec@.len()
            &&& cur_rec.subrange(0, req.rec@.len() as int) =~= req.rec@
            &&& forall|j: int| 0 <= j < k ==> {
                let s = #[trigger] req.steps@[j];
                &&& req.n as int <= s.base as int
                &&& (s.committed_pos as int) <= (s.top as int)
                &&& (s.top as int) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int
                &&& (s.top as int) <= spec_upper(req)
                &&& (s.committed_pos as int) <= cur_n
                &&& s.out@.len() <= cur_rec.len()
                &&& cur_rec.subrange(0, s.out@.len() as int) =~= s.out@
            }
        }),
    decreases k,
{
    lemma_ran_count_props(req.steps@);
    if k == 0 {
        assert(req.steps@.subrange(0, 0) =~= Seq::empty());
        assert(req.rec@.subrange(0, req.rec@.len() as int) =~= req.rec@);
    } else {
        lemma_step_chain_prefix(req, max_len, k - 1);
        let s = req.steps@[k - 1];
        assert(s.forwarded);
        let sub_k = req.steps@.subrange(0, k);
        assert(sub_k.drop_last() =~= req.steps@.subrange(0, k - 1));
        assert(sub_k.last() == s);
        lemma_sum_bounds_subrange_mono(req.steps@, k, req.steps@.len() as int);
        assert(req.steps@.subrange(0, req.steps@.len() as int) =~= req.steps@);
        let prev_rec = if k == 1 { req.rec@ } else { req.steps@[k - 2].out@ };
        assert(s.out@.subrange(0, req.rec@.len() as int) =~= req.rec@) by {
            assert(s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec);
            assert(prev_rec.subrange(0, req.rec@.len() as int) =~= req.rec@);
            assert forall|idx: int| 0 <= idx < req.rec@.len() implies s.out@.subrange(0, req.rec@.len() as int)[idx] == req.rec@[idx] by {
                assert(s.out@.subrange(0, prev_rec.len() as int)[idx] == prev_rec[idx]);
                assert(prev_rec.subrange(0, req.rec@.len() as int)[idx] == req.rec@[idx]);
            };
        };
        assert forall|j: int| 0 <= j < k implies {
            let sj = #[trigger] req.steps@[j];
            &&& req.n as int <= sj.base as int
            &&& (sj.committed_pos as int) <= (sj.top as int)
            &&& (sj.top as int) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int
            &&& (sj.top as int) <= spec_upper(req)
            &&& (sj.committed_pos as int) <= s.committed_pos as int
            &&& sj.out@.len() <= s.out@.len()
            &&& s.out@.subrange(0, sj.out@.len() as int) =~= sj.out@
        } by {
            if j == k - 1 {
                assert(s.out@.subrange(0, s.out@.len() as int) =~= s.out@);
            } else {
                let sj = req.steps@[j];
                assert(prev_rec.subrange(0, sj.out@.len() as int) =~= sj.out@);
                assert(s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec);
                assert forall|idx: int| 0 <= idx < sj.out@.len() implies s.out@.subrange(0, sj.out@.len() as int)[idx] == sj.out@[idx] by {
                    assert(s.out@.subrange(0, prev_rec.len() as int)[idx] == prev_rec[idx]);
                    assert(prev_rec.subrange(0, sj.out@.len() as int)[idx] == sj.out@[idx]);
                };
            }
        };
    }
}

pub open spec fn add_prefixes(ever: Set<Seq<Token>>, s: Seq<Token>, m: nat) -> Set<Seq<Token>>
    decreases m,
{
    if m == 0 {
        ever
    } else {
        add_prefixes(ever, s, (m - 1) as nat).insert(s.subrange(0, m as int))
    }
}

pub(super) proof fn lemma_add_prefixes_props(ever: Set<Seq<Token>>, s: Seq<Token>, m: nat)
    ensures
        forall|p: Seq<Token>| ever.contains(p) ==> add_prefixes(ever, s, m).contains(p),
        forall|d: int| 1 <= d <= m as int ==> add_prefixes(ever, s, m).contains(s.subrange(0, d)),
    decreases m,
{
    if m > 0 {
        lemma_add_prefixes_props(ever, s, (m - 1) as nat);
    }
}

pub open spec fn idx_seq(n: nat) -> Seq<int> {
    Seq::new(n, |i: int| i)
}

pub open spec fn idx_range(n: nat) -> Set<int> {
    idx_seq(n).to_set()
}

pub open(super) spec fn blocks_used_in_group(blocks: Seq<Block>, g: int) -> Set<int> {
    idx_range(blocks.len()).filter(
        |b: int| blocks[b].state != BlockState::Free && blocks[b].group == Some(g as usize)
    )
}

pub open(super) spec fn blocks_free_set(blocks: Seq<Block>) -> Set<int> {
    idx_range(blocks.len()).filter(
        |b: int| blocks[b].state == BlockState::Free
    )
}

pub open spec fn count_ow_from(decls: Seq<ContextDecl>, c: int) -> nat
    decreases (if 0 <= c <= decls.len() { decls.len() - c } else { 0 }),
{
    if c < 0 || c >= decls.len() {
        0
    } else {
        let rest = count_ow_from(decls, c + 1);
        if decls[c].kind == Kind::Overwrite { rest + 1 } else { rest }
    }
}

pub(super) proof fn lemma_idx_range_finite(n: nat)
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

pub(super) proof fn lemma_div_mod_bounds(i: int, b: int, max_len: int, num_indices: int)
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

pub(super) proof fn lemma_block_slot_roundtrip(k: int, j: int, b: int)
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

pub(super) proof fn lemma_block_key_content_match(
    ver: nat,
    c: nat,
    by_content: bool,
    s: Seq<Token>,
    k: int,
    b: int,
)
    requires
        b >= 1,
        k >= 0,
        (k + 1) * b <= s.len(),
    ensures
        forall|j: int| 0 <= j < b ==>
            (#[trigger] key_content(block_key_spec(ver, c, by_content, s, k, b), b as nat)[j])
                == Some(pos_content(ver, c, by_content, s, k * b + j)),
{
    let key = block_key_spec(ver, c, by_content, s, k, b);
    let kc = key_content(key, b as nat);
    assert(k * b >= 0) by (nonlinear_arith) requires k >= 0, b >= 1;
    assert(k * b + b == (k + 1) * b) by (nonlinear_arith) requires k >= 0, b >= 1;
    assert forall|j: int| 0 <= j < b implies
        kc[j] == Some(pos_content(ver, c, by_content, s, k * b + j))
    by {
        if by_content {
            assert(key.tokens[j] == s[k * b + j]);
        } else {
            assert(key.tokens.len() == (k + 1) * b);
            assert(key.tokens.len() - b + j + 1 == k * b + j + 1);
            assert(key.tokens.subrange(0, k * b + j + 1) =~= s.subrange(0, k * b + j + 1));
        }
    };
}

// ---------------------------------------------------------------------------
// Contexts specs, inductive invariant, and safety theorems
// ---------------------------------------------------------------------------

impl Contexts {
    /// Spec accessors for the `Contexts.tla` state variables.
    pub open(super) spec fn spec_block_size(&self) -> usize {
        self.block_size
    }

    pub open(super) spec fn spec_max_len(&self) -> usize {
        self.max_len
    }

    pub open(super) spec fn spec_max_bound(&self) -> usize {
        self.max_bound
    }

    pub open(super) spec fn spec_max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    pub open(super) spec fn spec_num_indices(&self) -> usize {
        self.num_indices
    }

    pub open(super) spec fn spec_decls(&self) -> Seq<ContextDecl> {
        self.decls@
    }

    pub open(super) spec fn spec_caps(&self) -> Seq<usize> {
        self.caps@
    }

    pub open(super) spec fn spec_used(&self) -> Seq<usize> {
        self.used@
    }

    pub open(super) spec fn spec_free_count(&self) -> usize {
        self.free_count
    }

    pub open(super) spec fn spec_blocks(&self) -> Seq<Block> {
        self.blocks@
    }

    pub open(super) spec fn spec_reqs(&self) -> Seq<Request> {
        self.reqs@
    }

    pub open(super) spec fn spec_ver(&self) -> usize {
        self.ver
    }

    pub open(super) spec fn spec_ever(&self) -> Set<Seq<Token>> {
        self.ever@
    }

    pub open(super) spec fn group_used_set(&self, g: int) -> Set<int> {
        blocks_used_in_group(self.blocks@, g)
    }

    pub open(super) spec fn free_set(&self) -> Set<int> {
        blocks_free_set(self.blocks@)
    }

    pub open(super) spec fn spec_holds_tab(&self, r: int, b: int) -> bool {
        exists|c: int, k: int|
            0 <= c < self.decls@.len()
            && 0 <= k < self.num_indices as int
            && self.reqs@[r].tab@[c]@[k] == Some(b as usize)
    }

    pub open(super) spec fn spec_holds_live(&self, r: int, b: int) -> bool {
        exists|c: int|
            0 <= c < self.decls@.len()
            && self.reqs@[r].live@[c] == Some(b as usize)
    }

    pub open(super) spec fn spec_holds(&self, r: int, b: int) -> bool {
        self.spec_holds_tab(r, b) || self.spec_holds_live(r, b)
    }

    pub open(super) spec fn has_overwritten_spec(&self) -> bool {
        exists|c: int| 0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite
    }

    pub open(super) spec fn has_shared_key(&self, g: usize, key: SpecKey) -> bool {
        exists|b: int| 0 <= b < self.blocks@.len()
            && self.blocks@[b].state == BlockState::Shared
            && self.blocks@[b].group == Some(g)
            && match self.blocks@[b].key {
                Some(bk) => bk.spec_view() == key,
                None => false,
            }
    }

    pub open(super) spec fn valid_key(&self, key: SpecKey) -> bool {
        &&& 1 <= key.ver <= self.ver as nat
        &&& match key.form {
            KeyForm::Content => {
                &&& key.tokens.len() == self.block_size as nat
                &&& (key.ver == self.ver as nat ==> (
                    key.ctx < self.decls@.len()
                    && self.decls@[key.ctx as int].kind == Kind::Append
                    && self.decls@[key.ctx as int].by_content
                ))
            }
            KeyForm::Prefix => {
                &&& key.tokens.len() >= self.block_size as nat
                &&& key.tokens.len() % (self.block_size as nat) == 0
                &&& self.ever@.contains(key.tokens)
                &&& (key.ver == self.ver as nat ==> (
                    key.ctx < self.decls@.len()
                    && self.decls@[key.ctx as int].kind == Kind::Append
                    && !self.decls@[key.ctx as int].by_content
                ))
            }
            KeyForm::Snapshot => {
                &&& key.tokens.len() >= self.block_size as nat
                &&& key.tokens.len() % (self.block_size as nat) == 0
                &&& self.ever@.contains(key.tokens)
                &&& (key.ver == self.ver as nat ==> (
                    key.ctx < self.decls@.len()
                    && self.decls@[key.ctx as int].kind == Kind::Overwrite
                ))
            }
        }
    }

    pub open(super) spec fn state_config_wf(&self) -> bool {
        &&& self.block_size >= 1
        &&& self.max_len >= 1
        &&& self.max_bound >= 1
        &&& self.max_in_flight >= 1
        &&& (self.max_len as int) + (self.block_size as int) <= usize::MAX as int
        &&& self.num_indices as int == ((self.max_len as int) + (self.block_size as int) - 1) / (self.block_size as int)
        &&& (self.num_indices as int) * (self.block_size as int) <= usize::MAX as int
        &&& (self.num_indices as int) * (self.block_size as int) >= self.max_len as int
        &&& self.ver >= 1
        &&& self.used@.len() == self.caps@.len()
        &&& self.caps@.len() <= usize::MAX as int
        &&& self.blocks@.len() <= usize::MAX as int
        &&& self.ever.wf()
        &&& forall|r: int| 0 <= r < self.reqs@.len() ==> {
            let req = #[trigger] self.reqs@[r];
            &&& req.group < self.caps@.len()
            &&& req.tab@.len() == self.decls@.len()
            &&& req.live@.len() == self.decls@.len()
            &&& forall|c: int| 0 <= c < self.decls@.len() ==>
                (#[trigger] req.tab@[c])@.len() == self.num_indices as int
        }
    }

    pub open(super) spec fn config_wf(&self) -> bool {
        &&& self.state_config_wf()
        &&& self.outputs.wf()
    }

    pub open(super) spec fn block_inv(&self) -> bool {
        forall|b: int| 0 <= b < self.blocks@.len() ==> {
            let blk = #[trigger] self.blocks@[b];
            &&& blk.val@.len() == self.block_size as int
            &&& match blk.state {
                BlockState::Free => {
                    &&& blk.group.is_none()
                    &&& blk.key.is_none()
                    &&& blk.val@ =~= blank_val(self.block_size as nat)
                }
                BlockState::Private => {
                    &&& match blk.group {
                        Some(g) => (g as int) < self.caps@.len(),
                        None => false,
                    }
                    &&& blk.key.is_none()
                }
                BlockState::Shared => {
                    &&& match blk.group {
                        Some(g) => (g as int) < self.caps@.len(),
                        None => false,
                    }
                    &&& match blk.key {
                        Some(k) => {
                            &&& self.valid_key(k.spec_view())
                            &&& blk.val@ =~= key_content(k.spec_view(), self.block_size as nat)
                        }
                        None => false,
                    }
                }
            }
        }
    }

    pub open(super) spec fn count_inv(&self) -> bool {
        &&& self.free_count as nat == self.free_set().len()
        &&& forall|g: int| 0 <= g < self.caps@.len() ==> {
            &&& self.used@[g] as nat == self.group_used_set(g).len()
            &&& self.used@[g] <= self.caps@[g]
        }
    }

    pub open(super) spec fn req_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() ==> {
            let req = #[trigger] self.reqs@[r];
            &&& req.rec@.len() >= 1
            &&& req.state != RequestState::Done ==> req.rec@.len() < self.max_len as int
            &&& req.state != RequestState::Running ==> {
                &&& req.n == 0
                &&& req.steps@.len() == 0
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                        req.tab@[c]@[k].is_none()
                &&& forall|c: int|
                    0 <= c < self.decls@.len() ==> req.live@[c].is_none()
            }
            &&& req.state == RequestState::Running ==> {
                &&& (req.n as int) < req.rec@.len()
                &&& (req.n as int) < self.max_len as int
                &&& req.steps@.len() <= self.max_in_flight as nat
                &&& spec_upper(req) <= self.max_len as int
                &&& forall|c: int| 0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Append ==> {
                    &&& req.live@[c].is_none()
                    &&& forall|k: int| 0 <= k < self.num_indices as int ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < self.blocks@.len()
                                &&& self.blocks@[b as int].state != BlockState::Free
                                &&& self.blocks@[b as int].group == Some(req.group)
                                &&& k * (self.block_size as int) < spec_upper(req)
                                &&& ((k + 1) * (self.block_size as int) > req.n as int ==>
                                    self.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                }
                &&& forall|c: int| 0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite ==> {
                    &&& match req.live@[c] {
                        Some(lb) => {
                            &&& (lb as int) < self.blocks@.len()
                            &&& self.blocks@[lb as int].state == BlockState::Private
                            &&& self.blocks@[lb as int].group == Some(req.group)
                        }
                        None => false,
                    }
                    &&& forall|k: int| 0 <= k < self.num_indices as int ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < self.blocks@.len()
                                &&& self.blocks@[b as int].state == BlockState::Shared
                                &&& self.blocks@[b as int].group == Some(req.group)
                            }
                            None => true,
                        }
                }
            }
        }
    }

    #[verifier::opaque]
    pub open(super) spec fn step_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            let bs = self.block_size as int;
            &&& forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, spec_upper(req), bs) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < self.blocks@.len()
                        && self.blocks@[b as int].state == BlockState::Private,
                    None => false,
                }
            &&& forall|i: int, j: int|
                0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==>
                    req.steps@[j].forwarded
            &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
                let s = #[trigger] req.steps@[j];
                let step_top_bound = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
                &&& 1 <= s.bound <= self.max_bound
                &&& s.blocks@.len() == self.decls@.len()
                &&& forall|c: int| 0 <= c < self.decls@.len() ==>
                    (#[trigger] s.blocks@[c])@.len() == self.num_indices as int
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Append
                    && 0 <= k < self.num_indices as int
                    && step_index(k, req.n as int, step_top_bound, bs) ==>
                    (#[trigger] s.blocks@[c]@[k]) == req.tab@[c]@[k]
                &&& s.forwarded ==> {
                    let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
                    let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
                    &&& s.base as int == prev_n
                    &&& s.top as int == s.base as int + s.bound as int
                    &&& s.base < s.committed_pos
                    &&& s.committed_pos <= s.top
                    &&& s.inputs@.len() == s.top as int
                    &&& s.out@.len() >= prev_rec.len()
                    &&& (s.committed_pos as int) < s.out@.len()
                    &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                    &&& s.out@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
                }
            }
        }
    }

    #[verifier::opaque]
    pub open(super) spec fn content_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] {
                    Some(b) => self.blocks@[b as int].val@[slot_of(i, self.block_size as int)]
                        == Some(pos_content(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            drec,
                            i,
                        )),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        self.blocks@[lb as int].val@[0]
                            == Some(state_at(self.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        }
    }

    #[verifier::opaque]
    pub open(super) spec fn retained_inv(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                (#[trigger] req.tab@[c]@[block_of(i, self.block_size as int)]).is_some()
        }
    }

    #[verifier::opaque]
    pub open(super) spec fn priv_unique(&self) -> bool {
        &&& forall|r1: int, r2: int, b: int|
            0 <= r1 < self.reqs@.len()
            && 0 <= r2 < self.reqs@.len()
            && 0 <= b < self.blocks@.len()
            && self.blocks@[b].state == BlockState::Private
            && #[trigger] self.spec_holds(r1, b)
            && #[trigger] self.spec_holds(r2, b) ==> r1 == r2
        &&& forall|r: int, c1: int, c2: int, k1: int, k2: int|
            0 <= r < self.reqs@.len()
            && 0 <= c1 < self.decls@.len()
            && 0 <= c2 < self.decls@.len()
            && 0 <= k1 < self.num_indices as int
            && 0 <= k2 < self.num_indices as int ==>
            match #[trigger] self.reqs@[r].tab@[c1]@[k1] {
                Some(b) => (#[trigger] self.reqs@[r].tab@[c2]@[k2] == Some(b)
                    && (b as int) < self.blocks@.len()
                    && self.blocks@[b as int].state == BlockState::Private)
                    ==> (c1 == c2 && k1 == k2),
                None => true,
            }
        &&& forall|r: int, c1: int, c2: int|
            0 <= r < self.reqs@.len()
            && 0 <= c1 < self.decls@.len()
            && 0 <= c2 < self.decls@.len() ==>
            match #[trigger] self.reqs@[r].live@[c1] {
                Some(b) => #[trigger] self.reqs@[r].live@[c2] == Some(b) ==> c1 == c2,
                None => true,
            }
        &&& forall|r: int, c1: int, c2: int, k: int|
            0 <= r < self.reqs@.len()
            && 0 <= c1 < self.decls@.len()
            && 0 <= c2 < self.decls@.len()
            && 0 <= k < self.num_indices as int ==>
            match #[trigger] self.reqs@[r].live@[c1] {
                Some(b) => #[trigger] self.reqs@[r].tab@[c2]@[k] != Some(b),
                None => true,
            }
    }

    pub open(super) spec fn state_wf(&self) -> bool {
        &&& self.state_config_wf()
        &&& self.block_inv()
        &&& self.count_inv()
        &&& self.req_inv()
        &&& self.step_inv()
        &&& self.content_inv()
        &&& self.retained_inv()
        &&& self.priv_unique()
    }

    pub open(super) spec fn wf(&self) -> bool {
        &&& self.state_wf()
        &&& self.outputs.wf()
    }

    // -----------------------------------------------------------------------
    // Public safety invariants C1–C6, C9, C10, C12
    // -----------------------------------------------------------------------

    /// C1 (`ContextSafety.tla` `Coherent`).
    pub open(super) spec fn coherent(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& drec.len() >= req.rec@.len()
            &&& drec.subrange(0, req.rec@.len() as int) =~= req.rec@
            &&& req.n as int <= dn
            &&& forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] {
                    Some(b) => {
                        &&& i < drec.len()
                        &&& self.blocks@[b as int].val@[slot_of(i, self.block_size as int)]
                            == Some(pos_content(
                                self.ver as nat,
                                c as nat,
                                self.decls@[c].by_content,
                                drec,
                                i,
                            ))
                    }
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) => {
                        &&& dn <= drec.len()
                        &&& self.blocks@[lb as int].val@[0]
                            == Some(state_at(self.ver as nat, c as nat, drec, dn))
                    }
                    None => false,
                }
        }
    }

    /// C2 (`ContextSafety.tla` `Retained`).
    pub open(super) spec fn retained(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] {
                    Some(b) => {
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state != BlockState::Free
                        &&& self.blocks@[b as int].val@[slot_of(i, self.block_size as int)].is_some()
                    }
                    None => false,
                }
        }
    }

    /// C3 (`ContextSafety.tla` `Keyed`).
    pub open(super) spec fn keyed(&self) -> bool {
        forall|b: int| 0 <= b < self.blocks@.len() && (#[trigger] self.blocks@[b]).state == BlockState::Shared ==>
            match self.blocks@[b].key {
                Some(k) => self.blocks@[b].val@ =~= key_content(k.spec_view(), self.block_size as nat),
                None => false,
            }
    }

    /// C4 (`ContextSafety.tla` `Snapshotted`).
    pub open(super) spec fn snapshotted(&self) -> bool {
        forall|b: int| 0 <= b < self.blocks@.len() && (#[trigger] self.blocks@[b]).state == BlockState::Shared ==>
            match self.blocks@[b].key {
                Some(k) => k.form == KeyForm::Snapshot ==> self.ever@.contains(k.tokens@),
                None => true,
            }
    }

    /// C9 (`ContextSafety.tla` `Reserved`): every position past `n[r]` through `Upper(r)` has a
    /// private block owned exclusively by `r`.
    pub open(super) spec fn reserved(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running ==> {
            let req = self.reqs@[r];
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, spec_upper(req), self.block_size as int) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => {
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state == BlockState::Private
                        &&& self.spec_holds(r, b as int)
                        &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && self.spec_holds(r2, b as int) ==> r2 == r
                    }
                    None => false,
                }
        }
    }

    /// C5 (`ContextSafety.tla` `Isolated`).
    pub open(super) spec fn isolated(&self) -> bool {
        &&& forall|r1: int, r2: int, b: int|
            0 <= r1 < self.reqs@.len()
            && 0 <= r2 < self.reqs@.len()
            && 0 <= b < self.blocks@.len()
            && self.blocks@[b].state == BlockState::Private
            && #[trigger] self.spec_holds(r1, b)
            && #[trigger] self.spec_holds(r2, b) ==> r1 == r2
        &&& forall|r: int, b: int|
            0 <= r < self.reqs@.len()
            && 0 <= b < self.blocks@.len()
            && #[trigger] self.spec_holds(r, b) ==> {
                &&& self.blocks@[b].state != BlockState::Free
                &&& self.blocks@[b].group == Some(self.reqs@[r].group)
            }
        &&& self.reserved()
        &&& forall|r: int, j: int|
            #![trigger self.reqs@[r].steps@[j]]
            0 <= r < self.reqs@.len() && 0 <= j < self.reqs@[r].steps@.len() ==> {
                let req = self.reqs@[r];
                let s = req.steps@[j];
                let step_upper = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
                forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Append
                    && 0 <= k < self.num_indices as int
                    && step_index(k, req.n as int, step_upper, self.block_size as int) ==>
                    match #[trigger] s.blocks@[c]@[k] {
                        Some(b) => {
                            &&& (b as int) < self.blocks@.len()
                            &&& self.blocks@[b as int].state == BlockState::Private
                            &&& self.spec_holds(r, b as int)
                            &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && self.spec_holds(r2, b as int) ==> r2 == r
                        }
                        None => true,
                    }
            }
    }

    /// C6 (`ContextSafety.tla` `Bounded`).
    pub open(super) spec fn bounded(&self) -> bool {
        forall|g: int| 0 <= g < self.caps@.len() ==>
            self.group_used_set(g).len() <= self.caps@[g] as nat
    }

    /// C10 (`ContextSafety.tla` `Published`): every shared prefix or snapshot block holds a
    /// committed prefix from `ever`.
    pub open(super) spec fn published(&self) -> bool {
        forall|b: int| 0 <= b < self.blocks@.len() && (#[trigger] self.blocks@[b]).state == BlockState::Shared ==>
            match self.blocks@[b].key {
                Some(k) => (k.form == KeyForm::Prefix || k.form == KeyForm::Snapshot)
                    ==> self.ever@.contains(k.tokens@),
                None => true,
            }
    }

    /// C12 (`ContextSafety.tla` `Released`): every non-running request holds no steps in flight
    /// and no non-shared blocks.
    pub open(super) spec fn released(&self) -> bool {
        forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state != RequestState::Running ==> {
            let req = self.reqs@[r];
            &&& req.steps@.len() == 0
            &&& forall|c: int, k: int|
                0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                    match #[trigger] req.tab@[c]@[k] {
                        Some(b) => (b as int) < self.blocks@.len()
                            && self.blocks@[b as int].state == BlockState::Shared,
                        None => true,
                    }
        }
    }

    pub proof fn lemma_wf_implies_coherent(&self)
        requires self.state_wf(),
        ensures self.coherent(),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        assert forall|r: int|
            0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running
        implies {
            let req = self.reqs@[r];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& drec.len() >= req.rec@.len()
            &&& drec.subrange(0, req.rec@.len() as int) =~= req.rec@
            &&& req.n as int <= dn
            &&& dn < drec.len()
        } by {
            lemma_step_chain_bounds(self.reqs@[r], self.max_len as int);
        };
    }

    pub proof fn lemma_wf_implies_retained(&self)
        requires self.state_wf(),
        ensures self.retained(),
    {
        reveal(Contexts::retained_inv);
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        assert forall|r: int|
            0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running
        implies {
            let req = self.reqs@[r];
            forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] {
                    Some(b) => {
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state != BlockState::Free
                        &&& self.blocks@[b as int].val@[slot_of(i, self.block_size as int)].is_some()
                    }
                    None => false,
                }
        } by {
            let req = self.reqs@[r];
            lemma_step_chain_bounds(req, self.max_len as int);
            assert forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat)
            implies match #[trigger] req.tab@[c]@[block_of(i, self.block_size as int)] {
                Some(b) => {
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state != BlockState::Free
                    &&& self.blocks@[b as int].val@[slot_of(i, self.block_size as int)].is_some()
                }
                None => false,
            } by {
                lemma_div_mod_bounds(i, self.block_size as int, self.max_len as int, self.num_indices as int);
                let k = block_of(i, self.block_size as int);
                assert(req.tab@[c]@[k].is_some());
                let b = req.tab@[c]@[k].unwrap();
                assert(i < spec_dev_n(req));
                assert(self.blocks@[b as int].val@[slot_of(i, self.block_size as int)].is_some());
            };
        };
    }

    pub proof fn lemma_wf_implies_reserved(&self)
        requires self.state_wf(),
        ensures self.reserved(),
    {
        reveal(Contexts::priv_unique);
        reveal(Contexts::step_inv);
        assert forall|r: int|
            0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running
        implies {
            let req = self.reqs@[r];
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, spec_upper(req), self.block_size as int) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => {
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state == BlockState::Private
                        &&& self.spec_holds(r, b as int)
                        &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && self.spec_holds(r2, b as int) ==> r2 == r
                    }
                    None => false,
                }
        } by {
            let req = self.reqs@[r];
            assert forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, spec_upper(req), self.block_size as int)
            implies match #[trigger] req.tab@[c]@[k] {
                Some(b) => {
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Private
                    &&& self.spec_holds(r, b as int)
                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && self.spec_holds(r2, b as int) ==> r2 == r
                }
                None => false,
            } by {
                let b = req.tab@[c]@[k].unwrap();
                assert(self.spec_holds_tab(r, b as int));
                assert(self.spec_holds(r, b as int));
            };
        };
    }

    pub proof fn lemma_wf_implies_isolated(&self)
        requires self.state_wf(),
        ensures self.isolated(),
    {
        self.lemma_wf_implies_reserved();
        reveal(Contexts::priv_unique);
        reveal(Contexts::step_inv);
        assert forall|r: int, b: int|
            0 <= r < self.reqs@.len() && 0 <= b < self.blocks@.len() && #[trigger] self.spec_holds(r, b)
        implies self.blocks@[b].state != BlockState::Free && self.blocks@[b].group == Some(self.reqs@[r].group) by {
            let req = self.reqs@[r];
            if self.spec_holds_tab(r, b) {
                let (c, k) = choose|c: int, k: int|
                    0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
                    && req.tab@[c]@[k] == Some(b as usize);
                assert(req.state == RequestState::Running);
                if self.decls@[c].kind == Kind::Append {
                    assert(self.blocks@[b].state != BlockState::Free);
                    assert(self.blocks@[b].group == Some(req.group));
                } else {
                    assert(self.blocks@[b].state == BlockState::Shared);
                    assert(self.blocks@[b].group == Some(req.group));
                }
            } else {
                let c = choose|c: int| 0 <= c < self.decls@.len() && req.live@[c] == Some(b as usize);
                assert(req.state == RequestState::Running);
                assert(self.decls@[c].kind == Kind::Overwrite);
                assert(self.blocks@[b].state == BlockState::Private);
                assert(self.blocks@[b].group == Some(req.group));
            }
        };

        assert forall|r: int, j: int|
            #![trigger self.reqs@[r].steps@[j]]
            0 <= r < self.reqs@.len() && 0 <= j < self.reqs@[r].steps@.len()
        implies {
            let req = self.reqs@[r];
            let s = req.steps@[j];
            let step_upper = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, step_upper, self.block_size as int) ==>
                match #[trigger] s.blocks@[c]@[k] {
                    Some(b) => {
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state == BlockState::Private
                        &&& self.spec_holds(r, b as int)
                        &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && self.spec_holds(r2, b as int) ==> r2 == r
                    }
                    None => true,
                }
        } by {
            let req = self.reqs@[r];
            assert(req.state == RequestState::Running);
            let s = req.steps@[j];
            let step_upper = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
            lemma_sum_bounds_subrange_mono(req.steps@, j + 1, req.steps@.len() as int);
            assert(req.steps@.subrange(0, req.steps@.len() as int) =~= req.steps@);
            assert(step_upper <= spec_upper(req));
            assert forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int
                && step_index(k, req.n as int, step_upper, self.block_size as int)
            implies match #[trigger] s.blocks@[c]@[k] {
                Some(b) => {
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Private
                    &&& self.spec_holds(r, b as int)
                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && self.spec_holds(r2, b as int) ==> r2 == r
                }
                None => true,
            } by {
                assert(step_index(k, req.n as int, spec_upper(req), self.block_size as int));
                assert(s.blocks@[c]@[k] == req.tab@[c]@[k]);
                let b = s.blocks@[c]@[k].unwrap();
                assert(self.spec_holds_tab(r, b as int));
                assert(self.spec_holds(r, b as int));
            };
        };
    }

    pub proof fn lemma_wf_implies_bounded(&self)
        requires self.state_wf(),
        ensures self.bounded(),
    {
        assert forall|g: int| 0 <= g < self.caps@.len() implies
            self.group_used_set(g).len() <= self.caps@[g] as nat
        by {
            assert(self.used@[g] as nat == self.group_used_set(g).len());
            assert(self.used@[g] <= self.caps@[g]);
        };
    }

    pub proof fn lemma_wf_implies_published(&self)
        requires self.state_wf(),
        ensures self.published(),
    {
    }

    pub proof fn lemma_wf_implies_released(&self)
        requires self.state_wf(),
        ensures self.released(),
    {
    }

    pub proof fn lemma_wf_implies_safety(&self)
        requires
            self.state_wf(),
        ensures
            self.coherent(),
            self.retained(),
            self.keyed(),
            self.snapshotted(),
            self.isolated(),
            self.bounded(),
            self.reserved(),
            self.published(),
            self.released(),
    {
        self.lemma_wf_implies_coherent();
        self.lemma_wf_implies_retained();
        self.lemma_wf_implies_reserved();
        self.lemma_wf_implies_isolated();
        self.lemma_wf_implies_bounded();
        self.lemma_wf_implies_published();
        self.lemma_wf_implies_released();
    }

    // -----------------------------------------------------------------------
    // Block-pool cardinality lemmas and single-block mutations
    // -----------------------------------------------------------------------

}

// ---------------------------------------------------------------------------
// 9. 1-to-1 `Contexts.tla` specification layer & `ContextSafety.tla` proofs
// ---------------------------------------------------------------------------

/// Static configuration equality between pre- and post-states (fixed `decls`).
pub open spec fn spec_same_config(pre: Contexts, post: Contexts) -> bool {
    &&& post.spec_block_size() == pre.spec_block_size()
    &&& post.spec_max_len() == pre.spec_max_len()
    &&& post.spec_max_bound() == pre.spec_max_bound()
    &&& post.spec_max_in_flight() == pre.spec_max_in_flight()
    &&& post.spec_num_indices() == pre.spec_num_indices()
    &&& post.spec_decls() == pre.spec_decls()
    &&& post.spec_caps() == pre.spec_caps()
    &&& post.spec_blocks().len() == pre.spec_blocks().len()
}

/// Static configuration equality allowing declaration replacement (`Replace`).
pub open spec fn spec_same_config_allow_decls(pre: Contexts, post: Contexts) -> bool {
    &&& post.spec_block_size() == pre.spec_block_size()
    &&& post.spec_max_len() == pre.spec_max_len()
    &&& post.spec_max_bound() == pre.spec_max_bound()
    &&& post.spec_max_in_flight() == pre.spec_max_in_flight()
    &&& post.spec_num_indices() == pre.spec_num_indices()
    &&& post.spec_caps() == pre.spec_caps()
    &&& post.spec_blocks().len() == pre.spec_blocks().len()
}

/// Whether `blk` is in the canonical `Free` state (`Contexts.tla` `FreeState`/`FreeKey`/`FreeVal`/`FreeGrp`).
pub open spec fn spec_block_free(blk: Block, bs: nat) -> bool {
    &&& blk.spec_state() == BlockState::Free
    &&& blk.spec_group().is_none()
    &&& blk.spec_key().is_none()
    &&& blk.spec_val() =~= blank_val(bs)
}

/// Whether `req` has properly sized, all-`None` `tab` and `live` tables (`Empty` / `NoLive`).
pub open spec fn spec_req_empty_cells(req: Request, nc: int, ni: int) -> bool {
    &&& req.tab@.len() == nc
    &&& req.live@.len() == nc
    &&& forall|c: int| 0 <= c < nc ==> (#[trigger] req.tab@[c])@.len() == ni
    &&& forall|c: int| 0 <= c < nc ==> (#[trigger] req.live@[c]).is_none()
    &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> (#[trigger] req.tab@[c]@[k]).is_none()
}

/// Cell-wise equality between two `[ctx][index]` block tables.
pub open spec fn spec_tab_eq(
    a: Seq<Vec<Option<usize>>>,
    b: Seq<Vec<Option<usize>>>,
    nc: int,
    ni: int,
) -> bool {
    &&& a.len() == nc
    &&& b.len() == nc
    &&& forall|c: int| 0 <= c < nc ==> {
        &&& (#[trigger] a[c])@.len() == ni
        &&& b[c]@.len() == ni
        &&& a[c]@ =~= b[c]@
    }
}

/// Cached `free_count` and `used[g]` match the exact block-set cardinalities (`FreeBlocks`, `Used(g)`).
pub open spec fn spec_counters_match(s: Contexts) -> bool {
    &&& s.spec_used().len() == s.spec_caps().len()
    &&& s.spec_free_count() as nat == s.free_set().len()
    &&& forall|g: int| 0 <= g < s.spec_caps().len() ==>
        s.spec_used()[g] as nat == s.group_used_set(g).len()
}

/// Exact set of pool blocks newly allocated (`Free -> non-Free`) during a transition.
pub open spec fn spec_alloc_set(pre: Contexts, post: Contexts) -> Set<int> {
    idx_range(pre.spec_blocks().len()).filter(
        |b: int|
            pre.spec_blocks()[b].spec_state() == BlockState::Free
            && post.spec_blocks()[b].spec_state() != BlockState::Free,
    )
}

/// `Contexts.tla` `Room(g, m)`: group `g` has capacity for `m` more blocks and `m` free blocks exist.
pub open spec fn spec_room(s: Contexts, g: int, m: nat) -> bool {
    &&& 0 <= g < s.spec_caps().len()
    &&& s.group_used_set(g).len() + m <= s.spec_caps()[g] as nat
    &&& s.free_set().len() >= m
}

/// `Contexts.tla` `Lookup(g, key)`: block `b` is a shared block in group `g` under logical `key`.
pub open spec fn spec_shared_matches(s: Contexts, g: usize, b: usize, key: SpecKey) -> bool {
    &&& (b as int) < s.spec_blocks().len()
    &&& s.spec_blocks()[b as int].spec_state() == BlockState::Shared
    &&& s.spec_blocks()[b as int].spec_group() == Some(g)
    &&& match s.spec_blocks()[b as int].spec_key() {
        Some(bk) => bk.spec_view() == key,
        None => false,
    }
}

/// Inductive state invariant (`ContextInductive.tla` `IndInv`).
pub open spec fn spec_inv(s: Contexts) -> bool {
    s.state_wf()
}

/// Initial state predicate (`Contexts.tla` `Init` under valid configuration sizes).
pub open spec fn spec_init(s: Contexts) -> bool {
    &&& s.spec_block_size() >= 1
    &&& s.spec_max_len() >= 1
    &&& s.spec_max_bound() >= 1
    &&& s.spec_max_in_flight() >= 1
    &&& (s.spec_max_len() as int) + (s.spec_block_size() as int) <= usize::MAX as int
    &&& s.spec_num_indices() as int
        == ((s.spec_max_len() as int) + (s.spec_block_size() as int) - 1) / (s.spec_block_size() as int)
    &&& (s.spec_num_indices() as int) * (s.spec_block_size() as int) <= usize::MAX as int
    &&& (s.spec_num_indices() as int) * (s.spec_block_size() as int) >= s.spec_max_len() as int
    &&& s.spec_caps().len() >= 1
    &&& s.spec_caps().len() <= usize::MAX as int
    &&& s.spec_used().len() == s.spec_caps().len()
    &&& forall|g: int| 0 <= g < s.spec_caps().len() ==> s.spec_used()[g] == 0
    &&& s.spec_blocks().len() <= usize::MAX as int
    &&& s.spec_free_count() as int == s.spec_blocks().len()
    &&& forall|b: int| 0 <= b < s.spec_blocks().len() ==>
        spec_block_free(#[trigger] s.spec_blocks()[b], s.spec_block_size() as nat)
    &&& s.spec_reqs().len() == 0
    &&& s.spec_ver() == 1
    &&& s.spec_ever() =~= Set::empty()
}

/// Stuttering step (`UNCHANGED vars` in `Contexts.tla`; only the implementation output queue may change).
pub open spec fn spec_stutter(pre: Contexts, post: Contexts) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& post.spec_used() == pre.spec_used()
    &&& post.spec_free_count() == pre.spec_free_count()
    &&& post.spec_blocks() == pre.spec_blocks()
    &&& post.spec_reqs() == pre.spec_reqs()
}

/// Request arrival action (`Input::AddRequest`): registers a waiting request with its prompt and home group.
#[verifier::opaque]
pub open spec fn spec_add_request(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let r = pre.spec_reqs().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& post.spec_used() == pre.spec_used()
    &&& post.spec_free_count() == pre.spec_free_count()
    &&& post.spec_blocks() == pre.spec_blocks()
    &&& (home as int) < pre.spec_caps().len()
    &&& 1 <= prompt.len() < pre.spec_max_len() as int
    &&& pre.spec_reqs().len() < usize::MAX as int
    &&& post.spec_reqs().len() == r + 1
    &&& forall|rr: int| 0 <= rr < r ==> (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
    &&& post.spec_reqs()[r].state == RequestState::Waiting
    &&& post.spec_reqs()[r].rec@ == prompt
    &&& post.spec_reqs()[r].n == 0
    &&& post.spec_reqs()[r].group == home
    &&& post.spec_reqs()[r].steps@.len() == 0
    &&& spec_req_empty_cells(post.spec_reqs()[r], nc, ni)
}

/// Whether every declared context reaches block-aligned depth `ck * block_size` in group `g`.
pub open spec fn spec_all_reach_k(s: Contexts, r: int, g: usize, ck: int) -> bool {
    forall|c: int| 0 <= c < s.spec_decls().len() ==>
        #[trigger] s.reaches_spec(r, g, c, ck * (s.spec_block_size() as int))
}

/// `Contexts.tla` `Admit(r)`: maps the deepest block-aligned prefix every context reaches in `grp[r]`
/// and allocates copy-on-write private live blocks for each `Overwrite` context.
#[verifier::opaque]
pub open spec fn spec_admit(pre: Contexts, post: Contexts, r: usize) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as int;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& pre.spec_reqs()[r as int].state == RequestState::Waiting
    &&& pre.spec_reqs()[r as int].steps@.len() == 0
    &&& ({
        let g = pre.spec_reqs()[r as int].group;
        let rec = pre.spec_reqs()[r as int].rec@;
        let d = post.spec_reqs()[r as int].n;
        &&& spec_room(pre, g as int, count_ow_from(pre.spec_decls(), 0))
        &&& spec_room(pre, g as int, spec_alloc_set(pre, post).len())
        // `d == Start(r, g)`: block-aligned, `< Len(rec[r])`, reached by all contexts, and maximal.
        &&& (d as int) < rec.len()
        &&& (d as int) < pre.spec_max_len() as int
        &&& (d as int) % bs == 0
        &&& forall|c: int| 0 <= c < nc ==> #[trigger] pre.reaches_spec(r as int, g, c, d as int)
        &&& forall|ck: int|
            0 <= ck < ni
            && ck * bs < rec.len()
            && #[trigger] spec_all_reach_k(pre, r as int, g, ck)
            ==> ck * bs <= d as int
        // Other requests unchanged.
        &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
            (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
        // Admitted request state & dimensions.
        &&& post.spec_reqs()[r as int].state == RequestState::Running
        &&& post.spec_reqs()[r as int].rec@ == rec
        &&& post.spec_reqs()[r as int].group == g
        &&& post.spec_reqs()[r as int].steps@.len() == 0
        &&& post.spec_reqs()[r as int].tab@.len() == nc
        &&& post.spec_reqs()[r as int].live@.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] post.spec_reqs()[r as int].tab@[c])@.len() == ni
        // `mapped(c, k)` for `Append` and `Overwrite`.
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
            let cell = #[trigger] post.spec_reqs()[r as int].tab@[c]@[k];
            if pre.spec_decls()[c].kind == Kind::Append {
                if (k + 1) * bs <= d as int
                    && (pre.spec_decls()[c].window == 0
                        || (k + 1) * bs + (pre.spec_decls()[c].window as int) > d as int)
                {
                    match cell {
                        Some(b) => spec_shared_matches(
                            pre,
                            g,
                            b,
                            block_key_spec(
                                pre.spec_ver() as nat,
                                c as nat,
                                pre.spec_decls()[c].by_content,
                                rec,
                                k,
                                bs,
                            ),
                        ),
                        None => false,
                    }
                } else {
                    cell.is_none()
                }
            } else {
                if d > 0 && (k + 1) * bs == d as int {
                    match cell {
                        Some(b) => spec_shared_matches(
                            pre,
                            g,
                            b,
                            snap_key_spec(pre.spec_ver() as nat, c as nat, rec, d as int),
                        ),
                        None => false,
                    }
                } else {
                    cell.is_none()
                }
            }
        }
        // Injective `f: Overwritten -> FreeBlocks` recorded directly in `post.reqs[r].live`.
        &&& forall|c: int| 0 <= c < nc ==> {
            let lcell = #[trigger] post.spec_reqs()[r as int].live@[c];
            if pre.spec_decls()[c].kind == Kind::Overwrite {
                match lcell {
                    Some(lb) => {
                        &&& (lb as int) < nb
                        &&& pre.spec_blocks()[lb as int].spec_state() == BlockState::Free
                        &&& post.spec_blocks()[lb as int].spec_state() == BlockState::Private
                        &&& post.spec_blocks()[lb as int].spec_group() == Some(g)
                        &&& post.spec_blocks()[lb as int].spec_key().is_none()
                        &&& post.spec_blocks()[lb as int].spec_val()
                            =~= live_val_seq(bs as nat, state_at(pre.spec_ver() as nat, c as nat, rec, d as int))
                    }
                    None => false,
                }
            } else {
                lcell.is_none()
            }
        }
        &&& forall|c1: int, c2: int|
            0 <= c1 < nc && 0 <= c2 < nc && c1 != c2
            && post.spec_reqs()[r as int].live@[c1].is_some() ==>
            post.spec_reqs()[r as int].live@[c1] != post.spec_reqs()[r as int].live@[c2]
        // Frame: every block not allocated as a live block of `r` is unchanged.
        &&& forall|b: int| 0 <= b < nb ==> (
            !(exists|c: int| 0 <= c < nc && post.spec_reqs()[r as int].live@[c] == Some(b as usize))
            ==> (#[trigger] post.spec_blocks()[b]) == pre.spec_blocks()[b]
        )
    })
}

/// Whether `(c, k)` needs a fresh private block during `Pick(r, bound)` for range `[from, top)`.
pub open spec fn spec_pick_need(
    pre: Contexts,
    r: int,
    from: int,
    top: int,
    c: int,
    k: int,
) -> bool {
    &&& pre.spec_decls()[c].kind == Kind::Append
    &&& step_index(k, from, top, pre.spec_block_size() as int)
    &&& pre.spec_reqs()[r].tab@[c]@[k].is_none()
}

/// `Contexts.tla` `Pick(r)`: reserves private blocks for `bound` positions past `Upper(r)` and
/// appends an unforwarded step record to `steps[r]`.
#[verifier::opaque]
pub open spec fn spec_pick(
    pre: Contexts,
    post: Contexts,
    r: usize,
    bound: usize,
) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as int;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& pre.spec_reqs()[r as int].state == RequestState::Running
    &&& pre.spec_reqs()[r as int].steps@.len() < pre.spec_max_in_flight() as nat
    &&& 1 <= bound <= pre.spec_max_bound()
    &&& ({
        let old_req = pre.spec_reqs()[r as int];
        let g = old_req.group;
        let from = spec_upper(old_req);
        let top = from + (bound as int);
        let need_cnt = Contexts::count_pick_need_from(
            pre.spec_decls(),
            old_req.tab@,
            from,
            top,
            bs,
            0,
        );
        &&& top <= pre.spec_max_len() as int
        &&& spec_room(pre, g as int, need_cnt)
        &&& spec_room(pre, g as int, spec_alloc_set(pre, post).len())
        // Other requests unchanged.
        &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
            (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
        // Request `r` keeps `Running`, `rec`, `n`, `group`, `live`.
        &&& post.spec_reqs()[r as int].state == RequestState::Running
        &&& post.spec_reqs()[r as int].rec@ == old_req.rec@
        &&& post.spec_reqs()[r as int].n == old_req.n
        &&& post.spec_reqs()[r as int].group == g
        &&& post.spec_reqs()[r as int].live@ == old_req.live@
        &&& post.spec_reqs()[r as int].tab@.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] post.spec_reqs()[r as int].tab@[c])@.len() == ni
        // Injective `f: need -> FreeBlocks` recorded directly in `post.reqs[r].tab`.
        &&& forall|c: int, idx: int| 0 <= c < nc && 0 <= idx < ni ==> {
            let new_cell = #[trigger] post.spec_reqs()[r as int].tab@[c]@[idx];
            if spec_pick_need(pre, r as int, from, top, c, idx) {
                match new_cell {
                    Some(b) => {
                        &&& (b as int) < nb
                        &&& pre.spec_blocks()[b as int].spec_state() == BlockState::Free
                        &&& post.spec_blocks()[b as int].spec_state() == BlockState::Private
                        &&& post.spec_blocks()[b as int].spec_group() == Some(g)
                        &&& post.spec_blocks()[b as int].spec_key() == pre.spec_blocks()[b as int].spec_key()
                        &&& post.spec_blocks()[b as int].spec_val() == pre.spec_blocks()[b as int].spec_val()
                    }
                    None => false,
                }
            } else {
                new_cell == old_req.tab@[c]@[idx]
            }
        }
        &&& forall|c1: int, c2: int, k1: int, k2: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
            && (c1 != c2 || k1 != k2)
            && spec_pick_need(pre, r as int, from, top, c1, k1)
            && spec_pick_need(pre, r as int, from, top, c2, k2) ==>
            post.spec_reqs()[r as int].tab@[c1]@[k1] != post.spec_reqs()[r as int].tab@[c2]@[k2]
        // Frame: every block not allocated for `need` is unchanged.
        &&& forall|b: int| 0 <= b < nb ==> (
            !(exists|c: int, idx: int|
                0 <= c < nc && 0 <= idx < ni
                && spec_pick_need(pre, r as int, from, top, c, idx)
                && post.spec_reqs()[r as int].tab@[c]@[idx] == Some(b as usize))
            ==> (#[trigger] post.spec_blocks()[b]) == pre.spec_blocks()[b]
        )
        // New step appended at tail of `steps[r]` with `forwarded == false` and snapshot `blocks == tab'`.
        &&& post.spec_reqs()[r as int].steps@.len() == old_req.steps@.len() + 1
        &&& forall|j: int| 0 <= j < old_req.steps@.len() ==>
            post.spec_reqs()[r as int].steps@[j] == old_req.steps@[j]
        &&& ({
            let s = post.spec_reqs()[r as int].steps@[old_req.steps@.len() as int];
            &&& s.bound == bound
            &&& !s.forwarded
            &&& s.base == 0
            &&& s.top == 0
            &&& s.committed_pos == 0
            &&& s.out@.len() == 0
            &&& s.spec_inputs().len() == 0
            &&& spec_tab_eq(s.blocks@, post.spec_reqs()[r as int].tab@, nc, ni)
        })
    })
}

/// `Contexts.tla` `Forward(r)`: executes the oldest unforwarded step `i = spec_ran_count(steps[r])`
/// from `(DevN(r), DevRec(r))`, writes appended positions `base..top` into `s.blocks`, settles every
/// `Overwrite` live block to `StateAt(ver, c, inputs, m)`, and records `(base, top, m, out, inputs)`.
#[verifier::opaque]
pub open spec fn spec_forward(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as int;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& post.spec_used() == pre.spec_used()
    &&& post.spec_free_count() == pre.spec_free_count()
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& pre.spec_reqs()[r as int].state == RequestState::Running
    &&& ({
        let old_req = pre.spec_reqs()[r as int];
        let rc = spec_ran_count(old_req.steps@) as int;
        &&& 0 <= rc < old_req.steps@.len()
        &&& !old_req.steps@[rc].forwarded
        &&& ({
            let s = old_req.steps@[rc];
            let base = spec_dev_n(old_req);
            let top = base + (s.bound as int);
            let dev = spec_dev_rec(old_req);
            let l = dev.len() as int;
            let m: int = if top < l { top } else { l + (tokens.len() as int) - 1 };
            let out: Seq<Token> = if top < l { dev } else { dev + tokens };
            &&& if top < l {
                tokens.len() == 0
            } else {
                1 <= tokens.len() && (tokens.len() as int) <= top - l + 1
            }
            &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
                (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
            &&& post.spec_reqs()[r as int].state == RequestState::Running
            &&& post.spec_reqs()[r as int].rec@ == old_req.rec@
            &&& post.spec_reqs()[r as int].n == old_req.n
            &&& post.spec_reqs()[r as int].group == old_req.group
            &&& spec_tab_eq(post.spec_reqs()[r as int].tab@, old_req.tab@, nc, ni)
            &&& post.spec_reqs()[r as int].live@ == old_req.live@
            &&& post.spec_reqs()[r as int].steps@.len() == old_req.steps@.len()
            &&& forall|j: int| 0 <= j < old_req.steps@.len() && j != rc ==>
                post.spec_reqs()[r as int].steps@[j] == old_req.steps@[j]
            &&& ({
                let s2 = post.spec_reqs()[r as int].steps@[rc];
                &&& s2.bound == s.bound
                &&& s2.forwarded
                &&& s2.base as int == base
                &&& s2.top as int == top
                &&& s2.committed_pos as int == m
                &&& s2.out@ =~= out
                &&& s2.spec_inputs().len() == top
                &&& s2.spec_inputs().subrange(0, m) =~= out.subrange(0, m)
                &&& spec_tab_eq(s2.blocks@, s.blocks@, nc, ni)
                &&& forall|b: int| 0 <= b < nb ==> {
                    let ob = pre.spec_blocks()[b];
                    let pb = #[trigger] post.spec_blocks()[b];
                    &&& pb.spec_state() == ob.spec_state()
                    &&& pb.spec_group() == ob.spec_group()
                    &&& pb.spec_key() == ob.spec_key()
                    &&& pb.spec_val().len() == bs
                    &&& forall|j: int| 0 <= j < bs ==> {
                        if exists|c: int, k: int|
                            0 <= c < nc && pre.spec_decls()[c].kind == Kind::Append
                            && 0 <= k < ni
                            && s.blocks@[c]@[k] == Some(b as usize)
                            && base <= k * bs + j < top
                        {
                            forall|c: int, k: int|
                                0 <= c < nc && pre.spec_decls()[c].kind == Kind::Append
                                && 0 <= k < ni
                                && s.blocks@[c]@[k] == Some(b as usize)
                                && base <= k * bs + j < top ==>
                                pb.spec_val()[j] == Some(pos_content(
                                    pre.spec_ver() as nat,
                                    c as nat,
                                    pre.spec_decls()[c].by_content,
                                    s2.spec_inputs(),
                                    k * bs + j,
                                ))
                        } else if j == 0 && exists|c: int|
                            0 <= c < nc && pre.spec_decls()[c].kind == Kind::Overwrite
                            && old_req.live@[c] == Some(b as usize)
                        {
                            forall|c: int|
                                0 <= c < nc && pre.spec_decls()[c].kind == Kind::Overwrite
                                && old_req.live@[c] == Some(b as usize) ==>
                                pb.spec_val()[0] == Some(state_at(
                                    pre.spec_ver() as nat,
                                    c as nat,
                                    s2.spec_inputs(),
                                    m,
                                ))
                        } else {
                            pb.spec_val()[j] == ob.spec_val()[j]
                        }
                    }
                }
            })
        })
    })
}

/// Whether appended cell `(c, k)` of `r` is dropped during `Commit(r)` (`Contexts.tla` `dropped`).
pub open spec fn spec_commit_dropped(
    pre: Contexts,
    r: int,
    c: int,
    k: int,
    m: int,
    reserved: int,
) -> bool {
    let bs = pre.spec_block_size() as int;
    &&& pre.spec_decls()[c].kind == Kind::Append
    &&& match pre.spec_reqs()[r].tab@[c]@[k] {
        Some(b) => {
            &&& (b as int) < pre.spec_blocks().len()
            &&& pre.spec_blocks()[b as int].spec_state() == BlockState::Private
            &&& (k * bs >= reserved || pre.commit_unheld(c, k, m))
        }
        None => false,
    }
}

/// Whether appended cell `(c, k)` of `r` is full and retained for publication (`Contexts.tla` `full`).
pub open spec fn spec_commit_full(pre: Contexts, r: int, c: int, k: int, m: int) -> bool {
    let bs = pre.spec_block_size() as int;
    &&& pre.spec_decls()[c].kind == Kind::Append
    &&& match pre.spec_reqs()[r].tab@[c]@[k] {
        Some(b) => {
            &&& (b as int) < pre.spec_blocks().len()
            &&& pre.spec_blocks()[b as int].spec_state() == BlockState::Private
            &&& (k + 1) * bs <= m
            &&& !pre.commit_unheld(c, k, m)
        }
        None => false,
    }
}

/// Whether full cell `(c, k)` deduplicates against an existing shared block in `g` (`Contexts.tla` `dup`).
pub open spec fn spec_commit_dup(
    pre: Contexts,
    r: int,
    c: int,
    k: int,
    m: int,
    r2: Seq<Token>,
) -> bool {
    let g = pre.spec_reqs()[r].group;
    let bs = pre.spec_block_size() as int;
    &&& spec_commit_full(pre, r, c, k, m)
    &&& pre.has_shared_key(
        g,
        block_key_spec(pre.spec_ver() as nat, c as nat, pre.spec_decls()[c].by_content, r2, k, bs),
    )
}

/// `Contexts.tla` `Commit(r)`: lands the oldest forwarded step `steps[r][0]`, publishes filled
/// blocks (deduplicating against existing shared keys), snapshots requested `Overwrite` contexts
/// at the deepest crossed committed boundary, drops blocks outside the window or past the
/// remaining in-flight reservation `reserved`, clears un-re-written ghost slots in `[written, s.top)`,
/// and records committed prefixes in `ever`.
#[verifier::opaque]
pub open spec fn spec_commit(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as int;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& spec_counters_match(post)
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& pre.spec_reqs()[r as int].state == RequestState::Running
    &&& take_snaps.len() == nc
    &&& pre.spec_reqs()[r as int].steps@.len() >= 1
    &&& ({
        let old_req = pre.spec_reqs()[r as int];
        let s = old_req.steps@[0];
        let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
        let g = old_req.group;
        let m: int = s.committed_pos as int;
        let r2: Seq<Token> = s.out@;
        let reserved: int = m + (spec_sum_bounds(rest) as int);
        let written: int = spec_written_max(m, rest);
        let qb: int = (m / bs) * bs;
        let boundary: int = if qb > s.base as int { qb } else { 0 };
        let done: bool = r2.len() >= pre.spec_max_len() as int;
        let new_snaps_cnt = pre.count_new_snaps_from(g, r2, boundary, take_snaps, 0);
        &&& s.forwarded
        &&& forall|c: int| 0 <= c < nc && take_snaps[c] ==>
            pre.spec_decls()[c].kind == Kind::Overwrite && boundary > 0
        &&& spec_room(pre, g as int, new_snaps_cnt)
        &&& spec_room(pre, g as int, spec_alloc_set(pre, post).len())
        // Committed prefixes history (`ever' = ever \cup {Prefix(r2, i) : i \in 1..m}`).
        &&& post.spec_ever() =~= add_prefixes(pre.spec_ever(), r2, m as nat)
        // Other requests unchanged.
        &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
            (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
        // Request `r` post-state.
        &&& post.spec_reqs()[r as int].rec@ == r2
        &&& post.spec_reqs()[r as int].group == g
        &&& if done {
            &&& post.spec_reqs()[r as int].state == RequestState::Done
            &&& post.spec_reqs()[r as int].n == 0
            &&& post.spec_reqs()[r as int].steps@.len() == 0
            &&& spec_req_empty_cells(post.spec_reqs()[r as int], nc, ni)
        } else {
            &&& post.spec_reqs()[r as int].state == RequestState::Running
            &&& post.spec_reqs()[r as int].n as int == m
            &&& post.spec_reqs()[r as int].steps@ =~= rest
            &&& post.spec_reqs()[r as int].live@ == old_req.live@
            &&& post.spec_reqs()[r as int].tab@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> (#[trigger] post.spec_reqs()[r as int].tab@[c])@.len() == ni
            // Appended cells (`newTab(c, k)`).
            &&& forall|c: int, k: int|
                0 <= c < nc && pre.spec_decls()[c].kind == Kind::Append && 0 <= k < ni ==> {
                let cell = #[trigger] post.spec_reqs()[r as int].tab@[c]@[k];
                if spec_commit_dropped(pre, r as int, c, k, m, reserved) || pre.commit_unheld(c, k, m) {
                    cell.is_none()
                } else if spec_commit_dup(pre, r as int, c, k, m, r2) {
                    match cell {
                        Some(sb) => spec_shared_matches(
                            pre,
                            g,
                            sb,
                            block_key_spec(
                                pre.spec_ver() as nat,
                                c as nat,
                                pre.spec_decls()[c].by_content,
                                r2,
                                k,
                                bs,
                            ),
                        ),
                        None => false,
                    }
                } else {
                    cell == old_req.tab@[c]@[k]
                }
            }
            // Overwritten snapshot cells.
            &&& forall|c: int, k: int|
                0 <= c < nc && pre.spec_decls()[c].kind == Kind::Overwrite && 0 <= k < ni ==> {
                let cell = #[trigger] post.spec_reqs()[r as int].tab@[c]@[k];
                if take_snaps[c] && (k + 1) * bs == boundary {
                    match cell {
                        Some(sb) => spec_shared_matches(
                            post,
                            g,
                            sb,
                            snap_key_spec(pre.spec_ver() as nat, c as nat, r2, boundary),
                        ),
                        None => false,
                    }
                } else {
                    cell == old_req.tab@[c]@[k]
                }
            }
        }
        // Pool block transitions (`isSnap`, `ownFreed`, `published`, `clear`).
        &&& forall|b: int| 0 <= b < nb ==> {
            let ob = pre.spec_blocks()[b];
            let pb = #[trigger] post.spec_blocks()[b];
            let is_pub = exists|c: int, k: int|
                0 <= c < nc && 0 <= k < ni
                && (#[trigger] old_req.tab@[c]@[k]) == Some(b as usize)
                && spec_commit_full(pre, r as int, c, k, m)
                && !spec_commit_dup(pre, r as int, c, k, m, r2);
            let is_freed_append = exists|c: int, k: int|
                0 <= c < nc && 0 <= k < ni
                && (#[trigger] old_req.tab@[c]@[k]) == Some(b as usize)
                && (spec_commit_dropped(pre, r as int, c, k, m, reserved)
                    || spec_commit_dup(pre, r as int, c, k, m, r2));
            let is_own_freed = if done {
                ob.spec_state() == BlockState::Private && pre.spec_holds(r as int, b) && !is_pub
            } else {
                is_freed_append
            };
            if ob.spec_state() == BlockState::Free {
                if pb.spec_state() == BlockState::Free {
                    pb == ob
                } else {
                    exists|c: int|
                        0 <= c < nc
                        && take_snaps[c]
                        && !pre.has_shared_key(
                            g,
                            snap_key_spec(pre.spec_ver() as nat, c as nat, r2, boundary),
                        )
                        && spec_shared_matches(
                            post,
                            g,
                            b as usize,
                            snap_key_spec(pre.spec_ver() as nat, c as nat, r2, boundary),
                        )
                        && pb.spec_val() =~= key_content(
                            snap_key_spec(pre.spec_ver() as nat, c as nat, r2, boundary),
                            bs as nat,
                        )
                }
            } else if is_own_freed {
                spec_block_free(pb, bs as nat)
            } else if is_pub {
                &&& pb.spec_state() == BlockState::Shared
                &&& pb.spec_group() == Some(g)
                &&& pb.spec_val() == ob.spec_val()
                &&& forall|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni
                    && (#[trigger] old_req.tab@[c]@[k]) == Some(b as usize)
                    && spec_commit_full(pre, r as int, c, k, m)
                    && !spec_commit_dup(pre, r as int, c, k, m, r2) ==>
                    spec_shared_matches(
                        post,
                        g,
                        b as usize,
                        block_key_spec(
                            pre.spec_ver() as nat,
                            c as nat,
                            pre.spec_decls()[c].by_content,
                            r2,
                            k,
                            bs,
                        ),
                    )
            } else {
                &&& pb.spec_state() == ob.spec_state()
                &&& pb.spec_group() == ob.spec_group()
                &&& pb.spec_key() == ob.spec_key()
                &&& pb.spec_val().len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if !done && exists|c: int, k: int|
                        0 <= c < nc && pre.spec_decls()[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_req.tab@[c]@[k] == Some(b as usize)
                        && ob.spec_state() == BlockState::Private
                        && written <= k * bs + j
                        && k * bs + j < s.top as int
                    {
                        pb.spec_val()[j].is_none()
                    } else {
                        pb.spec_val()[j] == ob.spec_val()[j]
                    }
                }
            }
        }
    })
}

/// `Contexts.tla` `Discard(r)`: ends a running request while steps are in flight, releasing all
/// its private and reserved blocks and clearing `steps[r]`.
#[verifier::opaque]
pub open spec fn spec_discard(pre: Contexts, post: Contexts, r: usize) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as nat;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& pre.spec_reqs()[r as int].state == RequestState::Running
    &&& pre.spec_reqs()[r as int].steps@.len() >= 1
    &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
        (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
    &&& post.spec_reqs()[r as int].state == RequestState::Done
    &&& post.spec_reqs()[r as int].rec@ == pre.spec_reqs()[r as int].rec@
    &&& post.spec_reqs()[r as int].n == 0
    &&& post.spec_reqs()[r as int].group == pre.spec_reqs()[r as int].group
    &&& post.spec_reqs()[r as int].steps@.len() == 0
    &&& spec_req_empty_cells(post.spec_reqs()[r as int], nc, ni)
    &&& forall|b: int| 0 <= b < nb ==> {
        if pre.spec_blocks()[b].spec_state() == BlockState::Private && pre.spec_holds(r as int, b) {
            spec_block_free(#[trigger] post.spec_blocks()[b], bs)
        } else {
            post.spec_blocks()[b] == pre.spec_blocks()[b]
        }
    }
}

/// `Contexts.tla` `Preempt(r)`: releases all private blocks of an idle running request `r`
/// and returns it to `Waiting` with `n == 0` while preserving its token record.
#[verifier::opaque]
pub open spec fn spec_preempt(pre: Contexts, post: Contexts, r: usize) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as nat;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& pre.spec_reqs()[r as int].state == RequestState::Running
    &&& pre.spec_reqs()[r as int].steps@.len() == 0
    &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
        (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
    &&& post.spec_reqs()[r as int].state == RequestState::Waiting
    &&& post.spec_reqs()[r as int].rec@ == pre.spec_reqs()[r as int].rec@
    &&& post.spec_reqs()[r as int].n == 0
    &&& post.spec_reqs()[r as int].group == pre.spec_reqs()[r as int].group
    &&& post.spec_reqs()[r as int].steps@.len() == 0
    &&& spec_req_empty_cells(post.spec_reqs()[r as int], nc, ni)
    &&& forall|b: int| 0 <= b < nb ==> {
        if pre.spec_blocks()[b].spec_state() == BlockState::Private && pre.spec_holds(r as int, b) {
            spec_block_free(#[trigger] post.spec_blocks()[b], bs)
        } else {
            post.spec_blocks()[b] == pre.spec_blocks()[b]
        }
    }
}

/// `Contexts.tla` `Reclaim(b)`: frees an unheld shared block `b`.
#[verifier::opaque]
pub open spec fn spec_reclaim(pre: Contexts, post: Contexts, b: usize) -> bool {
    let bs = pre.spec_block_size() as nat;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& post.spec_reqs() == pre.spec_reqs()
    &&& (b as int) < nb
    &&& pre.spec_blocks()[b as int].spec_state() == BlockState::Shared
    &&& forall|r: int| 0 <= r < pre.spec_reqs().len() ==> !pre.spec_holds(r, b as int)
    &&& spec_block_free(post.spec_blocks()[b as int], bs)
    &&& forall|i: int| 0 <= i < nb && i != b as int ==> (#[trigger] post.spec_blocks()[i]) == pre.spec_blocks()[i]
}

/// `Contexts.tla` `Replace`: at a step boundary (no active steps), drops all running requests'
/// contexts back to `Waiting`, increments `ver`, and optionally installs updated declarations.
#[verifier::opaque]
pub open spec fn spec_replace(
    pre: Contexts,
    post: Contexts,
    new_decls: Option<Seq<ContextDecl>>,
) -> bool {
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as nat;
    let nb = pre.spec_blocks().len() as int;
    let nr = pre.spec_reqs().len() as int;
    let target_decls = match new_decls {
        Some(ds) => ds,
        None => pre.spec_decls(),
    };
    &&& spec_same_config_allow_decls(pre, post)
    &&& pre.spec_ver() < usize::MAX
    &&& post.spec_ver() == pre.spec_ver() + 1
    &&& post.spec_decls() == target_decls
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& post.spec_reqs().len() == nr
    &&& forall|r: int| 0 <= r < nr ==> pre.spec_reqs()[r].steps@.len() == 0
    &&& forall|r: int| 0 <= r < nr ==> {
        let old_r = pre.spec_reqs()[r];
        let new_r = #[trigger] post.spec_reqs()[r];
        &&& new_r.state == (if old_r.state == RequestState::Running { RequestState::Waiting } else { old_r.state })
        &&& new_r.rec@ == old_r.rec@
        &&& new_r.n == 0
        &&& new_r.group == old_r.group
        &&& new_r.steps@.len() == 0
        &&& spec_req_empty_cells(new_r, target_decls.len() as int, ni)
    }
    &&& forall|b: int| 0 <= b < nb ==> {
        if pre.spec_blocks()[b].spec_state() == BlockState::Private
            && exists|r: int| 0 <= r < nr && pre.spec_reqs()[r].state == RequestState::Running && pre.spec_holds(r, b)
        {
            spec_block_free(#[trigger] post.spec_blocks()[b], bs)
        } else {
            post.spec_blocks()[b] == pre.spec_blocks()[b]
        }
    }
}

/// Whether request `r` has in-flight steps lost to `Fault` (`Contexts.tla` `lost`).
pub open spec fn spec_fault_lost(pre: Contexts, r: int) -> bool {
    pre.spec_reqs()[r].state == RequestState::Running && pre.spec_reqs()[r].steps@.len() >= 1
}

/// Whether lost request `r` must be reset because a forwarded step overwrote an `Overwrite` context (`Contexts.tla` `invalid`).
pub open spec fn spec_fault_invalid(pre: Contexts, r: int) -> bool {
    spec_fault_lost(pre, r)
        && spec_ran_count(pre.spec_reqs()[r].steps@) > 0
        && pre.has_overwritten_spec()
}

/// Whether lost request `r` keeps its committed progress across `Fault` (`Contexts.tla` `kept`).
pub open spec fn spec_fault_kept(pre: Contexts, r: int) -> bool {
    spec_fault_lost(pre, r) && !spec_fault_invalid(pre, r)
}

/// `Contexts.tla` `Fault`: discards all active steps; resets running requests whose `Overwrite` live
/// state was overwritten by a forwarded step; keeps every other running request's committed positions.
#[verifier::opaque]
pub open spec fn spec_fault(pre: Contexts, post: Contexts) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as int;
    let nb = pre.spec_blocks().len() as int;
    let nr = pre.spec_reqs().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& post.spec_reqs().len() == nr
    &&& exists|r: int| 0 <= r < nr && spec_fault_lost(pre, r)
    &&& forall|r: int| 0 <= r < nr ==> {
        let old_r = pre.spec_reqs()[r];
        let new_r = #[trigger] post.spec_reqs()[r];
        if spec_fault_invalid(pre, r) {
            &&& new_r.state == RequestState::Waiting
            &&& new_r.rec@ == old_r.rec@
            &&& new_r.n == 0
            &&& new_r.group == old_r.group
            &&& new_r.steps@.len() == 0
            &&& spec_req_empty_cells(new_r, nc, ni)
        } else if spec_fault_kept(pre, r) {
            let base = old_r.n as int;
            &&& new_r.state == RequestState::Running
            &&& new_r.rec@ == old_r.rec@
            &&& new_r.n == old_r.n
            &&& new_r.group == old_r.group
            &&& new_r.live@ == old_r.live@
            &&& new_r.steps@.len() == 0
            &&& new_r.tab@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_r.tab@[c])@.len() == ni
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                if pre.spec_decls()[c].kind == Kind::Append && k * bs >= base {
                    new_r.tab@[c]@[k].is_none()
                } else {
                    new_r.tab@[c]@[k] == old_r.tab@[c]@[k]
                }
            }
        } else {
            new_r == old_r
        }
    }
    &&& forall|b: int| 0 <= b < nb ==> {
        let ob = pre.spec_blocks()[b];
        let pb = #[trigger] post.spec_blocks()[b];
        let freed_by_invalid = ob.spec_state() == BlockState::Private
            && exists|r: int| 0 <= r < nr && spec_fault_invalid(pre, r) && pre.spec_holds(r, b);
        let freed_by_kept = exists|r: int, c: int, k: int|
            0 <= r < nr && spec_fault_kept(pre, r)
            && 0 <= c < nc && pre.spec_decls()[c].kind == Kind::Append
            && 0 <= k < ni && k * bs >= pre.spec_reqs()[r].n as int
            && pre.spec_reqs()[r].tab@[c]@[k] == Some(b as usize);
        if freed_by_invalid || freed_by_kept {
            spec_block_free(pb, bs as nat)
        } else {
            &&& pb.spec_state() == ob.spec_state()
            &&& pb.spec_group() == ob.spec_group()
            &&& pb.spec_key() == ob.spec_key()
            &&& pb.spec_val().len() == bs
            &&& forall|j: int| 0 <= j < bs ==> {
                if exists|r: int, c: int, k: int|
                    0 <= r < nr && spec_fault_kept(pre, r)
                    && 0 <= c < nc && pre.spec_decls()[c].kind == Kind::Append
                    && 0 <= k < ni
                    && pre.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                    && ob.spec_state() == BlockState::Private
                    && k * bs + j >= pre.spec_reqs()[r].n as int
                {
                    pb.spec_val()[j].is_none()
                } else {
                    pb.spec_val()[j] == ob.spec_val()[j]
                }
            }
        }
    }
}

/// Pairwise distinctness of newly allocated private blocks in `Move(r, g2)`.
#[verifier::opaque]
pub open spec fn spec_move_priv_distinct(post: Contexts, r: usize) -> bool {
    let nc = post.spec_decls().len() as int;
    let ni = post.spec_num_indices() as int;
    &&& forall|c1: int, c2: int|
        0 <= c1 < nc && 0 <= c2 < nc && c1 != c2
        && (#[trigger] post.spec_reqs()[r as int].live@[c1]).is_some() ==>
        post.spec_reqs()[r as int].live@[c1] != #[trigger] post.spec_reqs()[r as int].live@[c2]
    &&& forall|c1: int, c2: int, k1: int, k2: int|
        0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
        && (c1 != c2 || k1 != k2) ==>
        match (#[trigger] post.spec_reqs()[r as int].tab@[c1]@[k1], #[trigger] post.spec_reqs()[r as int].tab@[c2]@[k2]) {
            (Some(b1), Some(b2)) =>
                (post.spec_blocks()[b1 as int].spec_state() == BlockState::Private ==> b1 != b2),
            _ => true,
        }
    &&& forall|c1: int, c2: int, k: int|
        0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni ==>
        match #[trigger] post.spec_reqs()[r as int].live@[c1] {
            Some(lb) => #[trigger] post.spec_reqs()[r as int].tab@[c2]@[k] != Some(lb),
            None => true,
        }
}

/// `Contexts.tla` `Move(r, g2)`: moves a non-done request `r` at a step boundary to group `g2`,
/// deduplicating shared blocks already in `g2`, copying private and missing shared blocks, and
/// freeing `r`'s old private blocks while keeping `state` and `n` unchanged (C7 `HandoffKeeps`).
#[verifier::opaque]
pub open spec fn spec_move(pre: Contexts, post: Contexts, r: usize, g2: usize) -> bool {
    let nc = pre.spec_decls().len() as int;
    let ni = pre.spec_num_indices() as int;
    let bs = pre.spec_block_size() as nat;
    let nb = pre.spec_blocks().len() as int;
    &&& spec_same_config(pre, post)
    &&& post.spec_ver() == pre.spec_ver()
    &&& post.spec_ever() =~= pre.spec_ever()
    &&& spec_counters_match(post)
    &&& (r as int) < pre.spec_reqs().len()
    &&& post.spec_reqs().len() == pre.spec_reqs().len()
    &&& (g2 as int) < pre.spec_caps().len()
    &&& g2 != pre.spec_reqs()[r as int].group
    &&& pre.spec_reqs()[r as int].steps@.len() == 0
    &&& pre.spec_reqs()[r as int].state != RequestState::Done
    &&& forall|rr: int| 0 <= rr < pre.spec_reqs().len() && rr != r as int ==>
        (#[trigger] post.spec_reqs()[rr]) == pre.spec_reqs()[rr]
    &&& post.spec_reqs()[r as int].group == g2
    &&& post.spec_reqs()[r as int].state == pre.spec_reqs()[r as int].state
    &&& post.spec_reqs()[r as int].rec@ == pre.spec_reqs()[r as int].rec@
    &&& post.spec_reqs()[r as int].n == pre.spec_reqs()[r as int].n
    &&& post.spec_reqs()[r as int].steps@.len() == 0
    &&& if pre.spec_reqs()[r as int].state == RequestState::Waiting {
        &&& spec_req_empty_cells(post.spec_reqs()[r as int], nc, ni)
        &&& post.spec_blocks() == pre.spec_blocks()
    } else {
        &&& spec_room(pre, g2 as int, spec_alloc_set(pre, post).len())
        &&& post.spec_reqs()[r as int].tab@.len() == nc
        &&& post.spec_reqs()[r as int].live@.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] post.spec_reqs()[r as int].tab@[c])@.len() == ni
        // Live blocks copied into fresh `Private` blocks in `g2`.
        &&& forall|c: int| 0 <= c < nc ==> {
            let nl = #[trigger] post.spec_reqs()[r as int].live@[c];
            if pre.spec_decls()[c].kind == Kind::Overwrite {
                match (pre.spec_reqs()[r as int].live@[c], nl) {
                    (Some(olb), Some(nlb)) => {
                        &&& (nlb as int) < nb
                        &&& pre.spec_blocks()[nlb as int].spec_state() == BlockState::Free
                        &&& post.spec_blocks()[nlb as int].spec_state() == BlockState::Private
                        &&& post.spec_blocks()[nlb as int].spec_group() == Some(g2)
                        &&& post.spec_blocks()[nlb as int].spec_key().is_none()
                        &&& post.spec_blocks()[nlb as int].spec_val() == pre.spec_blocks()[olb as int].spec_val()
                    }
                    _ => false,
                }
            } else {
                nl.is_none()
            }
        }
        // Table cells mapped (`Shared` deduplicated or copied into `g2`, `Private` copied into fresh `Private` in `g2`).
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
            match (pre.spec_reqs()[r as int].tab@[c]@[k], #[trigger] post.spec_reqs()[r as int].tab@[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb_id)) => {
                    let old_blk = pre.spec_blocks()[ob as int];
                    let new_blk = post.spec_blocks()[nb_id as int];
                    &&& (nb_id as int) < nb
                    &&& new_blk.spec_state() == old_blk.spec_state()
                    &&& new_blk.spec_group() == Some(g2)
                    &&& new_blk.spec_val() == old_blk.spec_val()
                    &&& if old_blk.spec_state() == BlockState::Private {
                        &&& pre.spec_blocks()[nb_id as int].spec_state() == BlockState::Free
                        &&& new_blk.spec_key().is_none()
                    } else {
                        &&& old_blk.spec_key().is_some()
                        &&& spec_shared_matches(post, g2, nb_id, old_blk.spec_key().unwrap().spec_view())
                    }
                }
                _ => false,
            }
        }
        // Pairwise distinctness of all newly allocated private blocks in `post.reqs[r]`.
        &&& spec_move_priv_distinct(post, r)
        // Block-level transition frame.
        &&& forall|b: int| 0 <= b < nb ==> {
            let ob = pre.spec_blocks()[b];
            let pb = #[trigger] post.spec_blocks()[b];
            if ob.spec_state() == BlockState::Free {
                if pb.spec_state() == BlockState::Free {
                    pb == ob
                } else if pb.spec_state() == BlockState::Private {
                    &&& pb.spec_group() == Some(g2)
                    &&& pb.spec_key().is_none()
                    &&& pb.spec_val().len() == bs as int
                    &&& post.spec_holds(r as int, b)
                } else {
                    exists|c: int, k: int, src: usize|
                        0 <= c < nc && 0 <= k < ni
                        && pre.spec_reqs()[r as int].tab@[c]@[k] == Some(src)
                        && (src as int) < nb
                        && pre.spec_blocks()[src as int].spec_state() == BlockState::Shared
                        && pre.spec_blocks()[src as int].spec_key().is_some()
                        && !pre.has_shared_key(g2, pre.spec_blocks()[src as int].spec_key().unwrap().spec_view())
                        && spec_shared_matches(
                            post,
                            g2,
                            b as usize,
                            pre.spec_blocks()[src as int].spec_key().unwrap().spec_view(),
                        )
                        && pb.spec_val() == pre.spec_blocks()[src as int].spec_val()
                }
            } else if ob.spec_state() == BlockState::Private && pre.spec_holds(r as int, b) {
                spec_block_free(pb, bs)
            } else {
                pb == ob
            }
        }
    }
}

/// Disjunction of all eleven `Contexts.tla` actions (`Hazards = {}`, plus `AddRequest`).
pub open spec fn spec_next(pre: Contexts, post: Contexts) -> bool {
    ||| (exists|home: usize, prompt: Seq<Token>| spec_add_request(pre, post, home, prompt))
    ||| (exists|r: usize| spec_admit(pre, post, r))
    ||| (exists|r: usize, bound: usize| spec_pick(pre, post, r, bound))
    ||| (exists|r: usize, tokens: Seq<Token>| spec_forward(pre, post, r, tokens))
    ||| (exists|r: usize, take_snaps: Seq<bool>| spec_commit(pre, post, r, take_snaps))
    ||| (exists|r: usize| spec_discard(pre, post, r))
    ||| (exists|r: usize| spec_preempt(pre, post, r))
    ||| (exists|b: usize| spec_reclaim(pre, post, b))
    ||| (exists|decls: Option<Seq<ContextDecl>>| spec_replace(pre, post, decls))
    ||| spec_fault(pre, post)
    ||| (exists|r: usize, g2: usize| spec_move(pre, post, r, g2))
}

/// C7 (`ContextSafety.tla` `HandoffKeeps`): a running request that changes groups keeps its
/// `Running` state and committed position `n` without recomputing.
pub open spec fn spec_handoff_keeps(pre: Contexts, post: Contexts) -> bool {
    forall|r: int| 0 <= r < pre.spec_reqs().len() && r < post.spec_reqs().len() ==> (
        (post.spec_reqs()[r].group != pre.spec_reqs()[r].group
            && pre.spec_reqs()[r].state == RequestState::Running)
        ==> (post.spec_reqs()[r].state == RequestState::Running
            && post.spec_reqs()[r].n == pre.spec_reqs()[r].n)
    )
}

/// C8 (`ContextSafety.tla` `FaultKeeps`): a `Fault` step preserves `Running` state and `n` for
/// every running request that did not have a forwarded step overwrite an `Overwrite` context.
pub open spec fn spec_fault_keeps(pre: Contexts, post: Contexts) -> bool {
    spec_fault(pre, post) ==> forall|r: int| 0 <= r < pre.spec_reqs().len() && r < post.spec_reqs().len() ==> (
        (pre.spec_reqs()[r].state == RequestState::Running
            && (spec_ran_count(pre.spec_reqs()[r].steps@) == 0
                || !pre.has_overwritten_spec()))
        ==> (post.spec_reqs()[r].state == RequestState::Running
            && post.spec_reqs()[r].n == pre.spec_reqs()[r].n)
    )
}

/// C11 (`ContextSafety.tla` `Recorded`): a request's token record grows monotonically by appending
/// committed tokens only; existing tokens are never mutated or truncated.
pub open spec fn spec_recorded(pre: Contexts, post: Contexts) -> bool {
    forall|r: int|
        #![trigger pre.spec_reqs()[r]]
        0 <= r < pre.spec_reqs().len() && r < post.spec_reqs().len() ==> {
            let old_rec = pre.spec_reqs()[r].rec@;
            let new_rec = post.spec_reqs()[r].rec@;
            &&& new_rec.len() >= old_rec.len()
            &&& new_rec.subrange(0, old_rec.len() as int) =~= old_rec
        }
}

// ---------------------------------------------------------------------------
// Set-cardinality & count-invariant preservation lemmas for the spec layer

} // verus!
