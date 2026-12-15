//! Direct positional handover of a lent owner's committed blocks (`Request::Take`).
//!
//! Moves each committed block (shared, or a private duplicate a commit left with the lent owner)
//! directly from the lent owner's table into the continuation owner's table at the same position,
//! with zero bytes copied and no window where neither owner holds the block.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_update, seq_sum};
#[cfg(verus_keep_ghost)]
use crate::key::Key;
use crate::storage::{Cause, Completion, GroupId, OwnerId, Page};

use super::util::bytes32_eq;
use super::{
    BlockId, BufferPool, ClientId, Deferred, Encoding, Held, Memories, Owner, QueueId, Taken,
};
#[cfg(verus_keep_ghost)]
use super::{
    Block, block_refs_ok_fields, block_roles_ok_fields, block_seen_map, deferred_commits_wf,
    deferred_item_wf, f_device_refs, f_entry_device_refs, f_entry_refs, f_held_priv_refs,
    f_held_refs, f_held_shared_refs, f_owner_priv_refs, f_owner_refs, f_owner_shared_refs,
    f_owner_slot_refs, f_owner_table_priv_refs, f_owner_table_refs, f_owner_table_shared_refs,
    held_eq, keeps_outputs, lemma_device_copy_unique, lemma_host_blocks_lent,
    lemma_imported_sources_owner_same, lemma_imported_sources_owners,
    lemma_pins_visible_owner_same, lemma_pins_visible_owners, lemma_slot_copies_wf_same_slot,
    owner_names_host, owner_pins, owner_shared_refs, owner_table_priv_refs, owner_table_refs,
    owner_table_shared_refs, owner_tables_wf, owners_priv_valid_wf, roles_ok_fields,
    spec_visible_client, table_has_pos, table_lookup_spec, table_sorted,
};

verus! {

/// Precomputed class/group placement target for [`BufferPool::take_lent`], hoisted once outside
/// the per-block scan loop.
struct TakeTarget {
    region: u8,
    memory: Memories,
    paged: bool,
    wanted: Encoding,
}

/// Ghost sequence of `(at + j, taken[j])` entries transferred as a contiguous run.
spec fn taken_run_seq(at: u32, taken: Seq<Held>) -> Seq<(u32, Held)> {
    Seq::new(taken.len(), |j: int| ((at + j) as u32, taken[j]))
}

/// Binary searches a sorted owner table for the lowest index `lo` with `table[lo].0 >= pos`
/// (or `table.len()` when every entry has `.0 < pos`).
fn table_find_ge(table: &[(u32, Held)], pos: u32) -> (lo: usize)
    requires
        table_sorted(table@),
    ensures
        0 <= lo <= table@.len(),
        forall|k: int| 0 <= k < lo ==> (#[trigger] table@[k]).0 < pos,
        forall|k: int| lo <= k < table@.len() ==> pos <= (#[trigger] table@[k]).0,
{
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            table_sorted(table@),
            0 <= lo <= hi <= table@.len(),
            forall|k: int| 0 <= k < lo ==> (#[trigger] table@[k]).0 < pos,
            forall|k: int| hi <= k < table@.len() ==> pos <= (#[trigger] table@[k]).0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 < pos {
            proof {
                assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] table@[k]).0 < pos by {
                    if k < mid as int {
                        assert(table@[k].0 < table@[mid as int].0);
                    }
                };
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < table@.len() implies pos <= (#[trigger] table@[k]).0 by {
                    if k > mid as int {
                        assert(table@[mid as int].0 < table@[k].0);
                    }
                };
            }
            hi = mid;
        }
    }
    lo
}

/// Helper: in a strictly sorted owner table, an entry at index `idx` is uniquely retrieved by
/// `table_lookup_spec(table, table[idx].0)`.
proof fn lemma_sorted_lookup_at(table: Seq<(u32, Held)>, idx: int)
    requires
        table_sorted(table),
        0 <= idx < table.len(),
    ensures
        table_has_pos(table, table[idx].0),
        table_lookup_spec(table, table[idx].0) == Some(table[idx].1),
{
    let p = table[idx].0;
    assert(table[idx].0 == p);
    assert(table_has_pos(table, p));
    let chosen = choose|m: int| 0 <= m < table.len() && (#[trigger] table[m]).0 == p;
    if chosen < idx {
        assert(table[chosen].0 < table[idx].0);
    } else if idx < chosen {
        assert(table[idx].0 < table[chosen].0);
    }
    assert(chosen == idx);
}

/// Removes the contiguous run `taken_run_seq(at, taken@)` from a sorted owner table in a single
/// O(|table|) pass instead of repeated O(|table|) front-of-Vec removals.
#[verifier::spinoff_prover]
fn table_remove_run(table: &mut Vec<(u32, Held)>, at: u32, taken: &Vec<Held>)
    requires
        table_sorted(old(table)@),
        taken@.len() > 0,
        (at as int) + (taken@.len() as int) <= (u32::MAX as int) + 1,
        forall|j: int| 0 <= j < taken@.len() ==>
            table_lookup_spec(old(table)@, (at + j) as u32) == Some(#[trigger] taken@[j]),
    ensures
        table_sorted(final(table)@),
        forall|p: u32| (at as int) <= (p as int) && (p as int) < (at as int) + (taken@.len() as int)
            ==> table_lookup_spec(final(table)@, p).is_none(),
        forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + (taken@.len() as int))
            ==> table_lookup_spec(final(table)@, p) == table_lookup_spec(old(table)@, p),
        forall|bid: BlockId|
            owner_table_refs(old(table)@, bid)
                == owner_table_refs(final(table)@, bid)
                    + owner_table_refs(taken_run_seq(at, taken@), bid),
        forall|bid: BlockId|
            owner_table_priv_refs(old(table)@, bid)
                == owner_table_priv_refs(final(table)@, bid)
                    + owner_table_priv_refs(taken_run_seq(at, taken@), bid),
        forall|bid: BlockId|
            owner_table_shared_refs(old(table)@, bid)
                == owner_table_shared_refs(final(table)@, bid)
                    + owner_table_shared_refs(taken_run_seq(at, taken@), bid),
{
    let ghost pre = table@;
    let ghost run = taken_run_seq(at, taken@);
    let len = taken.len();
    let lo = table_find_ge(table.as_slice(), at);
    let old_len = table.len();

    proof {
        // Because `table` is strictly sorted and contains every consecutive position
        // `at .. at + len`, the entries sit contiguously at `lo .. lo + len`.
        assert(table_lookup_spec(pre, at) == Some(taken@[0])) by {
            let j: int = 0;
            assert(0 <= j < taken@.len());
            assert(((at + j) as u32) == at);
        };
        assert(table_has_pos(pre, at));
        let idx0 = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == at;
        assert(idx0 >= lo as int) by {
            if idx0 < lo as int {
                assert(pre[idx0].0 < at);
            }
        };
        assert(lo < old_len);
        assert(pre[lo as int].0 == at) by {
            if idx0 > lo as int {
                assert(pre[lo as int].0 < pre[idx0].0);
            }
        };
        assert(lo + len <= old_len && forall|j: int| 0 <= j < len as int ==> pre[lo as int + j] == run[j]) by {
            let mut k: int = 0;
            // Prove by induction on `k` that `pre[lo + k] == (at + k, taken[k])`.
            assert forall|j: int| 0 <= j < len as int implies (lo as int + j < old_len as int && pre[lo as int + j] == run[j]) by {
                // Use the exact index `idx_j` of `(at + j)` in `pre`.
                assert(table_lookup_spec(pre, (at + j) as u32) == Some(taken@[j]));
                assert(table_has_pos(pre, (at + j) as u32));
                let idx_j = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == (at + j) as u32;
                lemma_sorted_lookup_at(pre, idx_j);
                assert(pre[idx_j] == ((at + j) as u32, taken@[j]));
                // Lower bound: `idx_j >= lo + j` since every intermediate `at + m` sits strictly between.
                // Upper bound: `pre[lo + j].0 >= at + j` by strict monotonicity, so `idx_j <= lo + j`.
                assert(idx_j >= lo as int + j) by {
                    // Induction from `0` to `j` on `pre[lo + m].0 <= at + m` is immediate via `idx_m`.
                    lemma_contiguous_run_index_ge(pre, lo as int, at, taken@, j, idx_j);
                };
                assert(idx_j <= lo as int + j) by {
                    lemma_contiguous_run_index_le(pre, lo as int, at, j, idx_j);
                };
                assert(idx_j == lo as int + j);
            };
            let last_j = (len as int) - 1;
            assert(0 <= last_j < len as int);
            assert(run[last_j] == run[last_j]);
            assert(lo as int + last_j < old_len as int);
        };
    }

    let suffix_start = lo + len;
    let suffix_len = old_len - suffix_start;
    let mut out: Vec<(u32, Held)> = Vec::with_capacity(lo + suffix_len);
    let mut i: usize = 0;
    while i < lo
        invariant
            0 <= i <= lo,
            lo + len <= old_len,
            old_len == pre.len(),
            table@ == pre,
            out@.len() == i as int,
            forall|m: int| 0 <= m < i as int ==> out@[m] == pre[m],
        decreases lo - i,
    {
        out.push(table[i]);
        i = i + 1;
    }
    let mut s: usize = 0;
    while s < suffix_len
        invariant
            0 <= s <= suffix_len,
            suffix_start == lo + len,
            suffix_start + suffix_len == old_len,
            old_len == pre.len(),
            table@ == pre,
            out@.len() == lo as int + s as int,
            forall|m: int| 0 <= m < lo as int ==> out@[m] == pre[m],
            forall|m: int| lo as int <= m < lo as int + s as int ==> (#[trigger] out@[m]) == pre[m + len as int],
        decreases suffix_len - s,
    {
        out.push(table[suffix_start + s]);
        s = s + 1;
    }
    *table = out;

    proof {
        lemma_table_remove_run_post(pre, table@, lo as int, at, taken@);
    }
}

/// Post-loop proof for [`table_remove_run`]: splicing out `pre[lo .. lo + taken.len()] == run`
/// preserves strict ordering, removes exactly `[at, at + taken.len())`, and subtracts `run`'s
/// per-block reference sums.
#[verifier::spinoff_prover]
proof fn lemma_table_remove_run_post(
    pre: Seq<(u32, Held)>,
    post: Seq<(u32, Held)>,
    lo: int,
    at: u32,
    taken: Seq<Held>,
)
    requires
        table_sorted(pre),
        taken.len() > 0,
        (at as int) + (taken.len() as int) <= (u32::MAX as int) + 1,
        0 <= lo,
        lo + taken.len() <= pre.len(),
        forall|k: int| 0 <= k < lo ==> (#[trigger] pre[k]).0 < at,
        forall|j: int| 0 <= j < taken.len() ==> pre[lo + j] == taken_run_seq(at, taken)[j],
        post.len() == pre.len() - taken.len(),
        forall|m: int| 0 <= m < lo ==> post[m] == pre[m],
        forall|m: int| lo <= m < post.len() ==> (#[trigger] post[m]) == pre[m + taken.len()],
    ensures
        table_sorted(post),
        forall|p: u32| (at as int) <= (p as int) && (p as int) < (at as int) + (taken.len() as int)
            ==> table_lookup_spec(post, p).is_none(),
        forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + (taken.len() as int))
            ==> table_lookup_spec(post, p) == table_lookup_spec(pre, p),
        forall|bid: BlockId|
            owner_table_refs(pre, bid)
                == owner_table_refs(post, bid)
                    + owner_table_refs(taken_run_seq(at, taken), bid),
        forall|bid: BlockId|
            owner_table_priv_refs(pre, bid)
                == owner_table_priv_refs(post, bid)
                    + owner_table_priv_refs(taken_run_seq(at, taken), bid),
        forall|bid: BlockId|
            owner_table_shared_refs(pre, bid)
                == owner_table_shared_refs(post, bid)
                    + owner_table_shared_refs(taken_run_seq(at, taken), bid),
{
    let len = taken.len() as int;
    let suffix_start = lo + len;
    let run = taken_run_seq(at, taken);
    let prefix = pre.subrange(0, lo);
    let mid = pre.subrange(lo, suffix_start);
    let suffix = pre.subrange(suffix_start, pre.len() as int);
    assert(mid =~= run);
    assert(pre =~= (prefix + mid) + suffix);
    assert(post =~= prefix + suffix);

    assert(table_sorted(post)) by {
        assert forall|a: int, b: int|
            #![trigger post[a], post[b]]
            0 <= a < b < post.len() implies post[a].0 < post[b].0
        by {
            let oa = if a < lo { a } else { a + len };
            let ob = if b < lo { b } else { b + len };
            assert(post[a] == pre[oa] && post[b] == pre[ob]);
        };
    };

    assert forall|p: u32| (at as int) <= (p as int) && (p as int) < (at as int) + len
        implies table_lookup_spec(post, p).is_none()
    by {
        if table_has_pos(post, p) {
            let idx = choose|m: int| 0 <= m < post.len() && (#[trigger] post[m]).0 == p;
            if idx < lo {
                assert(post[idx] == pre[idx]);
                assert(pre[idx].0 < at);
            } else {
                let oi = idx + len;
                assert(post[idx] == pre[oi]);
                let last = lo + len - 1;
                assert(pre[last] == run[len - 1]);
                assert(pre[last].0 < pre[oi].0);
            }
        }
    };

    assert forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + len)
        implies table_lookup_spec(post, p) == table_lookup_spec(pre, p)
    by {
        assert(table_has_pos(post, p) == table_has_pos(pre, p)) by {
            if table_has_pos(post, p) {
                let idx = choose|m: int| 0 <= m < post.len() && (#[trigger] post[m]).0 == p;
                let oi = if idx < lo { idx } else { idx + len };
                assert(pre[oi] == post[idx]);
            }
            if table_has_pos(pre, p) {
                let idx = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == p;
                if idx < lo {
                    assert(post[idx] == pre[idx]);
                } else if idx >= suffix_start {
                    assert(post[idx - len] == pre[idx]);
                } else {
                    let j = idx - lo;
                    assert(pre[idx] == run[j]);
                    assert(false);
                }
            }
        };
        if table_has_pos(pre, p) {
            let i1 = choose|m: int| 0 <= m < post.len() && (#[trigger] post[m]).0 == p;
            let i2 = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == p;
            let oi = if i1 < lo { i1 } else { i1 + len };
            assert(pre[oi] == post[i1]);
            lemma_sorted_lookup_at(pre, oi);
            lemma_sorted_lookup_at(pre, i2);
            assert(pre[oi] == pre[i2]);
        }
    };

    assert forall|bid: BlockId|
        owner_table_refs(pre, bid)
            == owner_table_refs(post, bid) + owner_table_refs(run, bid)
    by {
        let f = f_held_refs(bid);
        lemma_seq_sum_concat(prefix, mid, f);
        lemma_seq_sum_concat(prefix + mid, suffix, f);
        lemma_seq_sum_concat(prefix, suffix, f);
    };
    assert forall|bid: BlockId|
        owner_table_priv_refs(pre, bid)
            == owner_table_priv_refs(post, bid) + owner_table_priv_refs(run, bid)
    by {
        let f = f_held_priv_refs(bid);
        lemma_seq_sum_concat(prefix, mid, f);
        lemma_seq_sum_concat(prefix + mid, suffix, f);
        lemma_seq_sum_concat(prefix, suffix, f);
    };
    assert forall|bid: BlockId|
        owner_table_shared_refs(pre, bid)
            == owner_table_shared_refs(post, bid) + owner_table_shared_refs(run, bid)
    by {
        let f = f_held_shared_refs(bid);
        lemma_seq_sum_concat(prefix, mid, f);
        lemma_seq_sum_concat(prefix + mid, suffix, f);
        lemma_seq_sum_concat(prefix, suffix, f);
    };
}

/// Induction helper for [`table_remove_run`]: because positions `at ..= at + j` are all present in
/// strictly sorted `pre` starting at `lo`, the index `idx_j` of `at + j` is at least `lo + j`.
proof fn lemma_contiguous_run_index_ge(
    pre: Seq<(u32, Held)>,
    lo: int,
    at: u32,
    taken: Seq<Held>,
    j: int,
    idx_j: int,
)
    requires
        table_sorted(pre),
        0 <= lo < pre.len(),
        pre[lo].0 == at,
        0 <= j < taken.len(),
        (at as int) + (taken.len() as int) <= (u32::MAX as int) + 1,
        forall|m: int| 0 <= m < taken.len() ==>
            table_lookup_spec(pre, (at + m) as u32) == Some(#[trigger] taken[m]),
        0 <= idx_j < pre.len(),
        pre[idx_j].0 == (at + j) as u32,
    ensures
        idx_j >= lo + j,
    decreases j,
{
    if j == 0 {
        if idx_j < lo {
            assert(pre[idx_j].0 < pre[lo].0);
        }
    } else {
        let prev_pos = (at + (j - 1)) as u32;
        assert(table_lookup_spec(pre, prev_pos) == Some(taken[j - 1]));
        assert(table_has_pos(pre, prev_pos));
        let idx_prev = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == prev_pos;
        lemma_contiguous_run_index_ge(pre, lo, at, taken, j - 1, idx_prev);
        if idx_j <= idx_prev {
            if idx_j < idx_prev {
                assert(pre[idx_j].0 < pre[idx_prev].0);
            }
            assert(false);
        }
    }
}

/// Induction helper for [`table_remove_run`]: in strictly sorted `pre` with `pre[lo].0 == at`,
/// any index `idx_j` holding `at + j` satisfies `idx_j <= lo + j` (strictly increasing u32 keys
/// grow by at least 1 per index).
proof fn lemma_contiguous_run_index_le(
    pre: Seq<(u32, Held)>,
    lo: int,
    at: u32,
    j: int,
    idx_j: int,
)
    requires
        table_sorted(pre),
        0 <= lo <= idx_j < pre.len(),
        pre[lo].0 == at,
        0 <= j,
        (at as int) + j <= u32::MAX as int,
        pre[idx_j].0 == (at + j) as u32,
    ensures
        idx_j <= lo + j,
    decreases idx_j - lo,
{
    if idx_j > lo {
        assert(pre[idx_j - 1].0 < pre[idx_j].0);
        let prev_j = (pre[idx_j - 1].0 as int) - (at as int);
        assert(prev_j >= 0) by {
            if idx_j - 1 > lo {
                assert(pre[lo].0 < pre[idx_j - 1].0);
            }
        };
        assert(prev_j < j);
        lemma_contiguous_run_index_le(pre, lo, at, prev_j, idx_j - 1);
    }
}

/// Inserts the contiguous run `taken_run_seq(at, taken@)` into a sorted owner table whose
/// positions `[at, at + taken.len())` are all vacant, in O(|table| + |taken|) (and O(|taken|)
/// append-only when inserting at the tail or into an empty table).
#[verifier::spinoff_prover]
fn table_insert_run(table: &mut Vec<(u32, Held)>, at: u32, taken: &Vec<Held>)
    requires
        table_sorted(old(table)@),
        taken@.len() > 0,
        (at as int) + (taken@.len() as int) <= (u32::MAX as int) + 1,
        forall|p: u32| (at as int) <= (p as int) && (p as int) < (at as int) + (taken@.len() as int)
            ==> !#[trigger] table_has_pos(old(table)@, p),
    ensures
        table_sorted(final(table)@),
        forall|j: int| 0 <= j < taken@.len() ==>
            table_lookup_spec(final(table)@, (at + j) as u32) == Some(#[trigger] taken@[j]),
        forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + (taken@.len() as int))
            ==> table_lookup_spec(final(table)@, p) == table_lookup_spec(old(table)@, p),
        forall|bid: BlockId|
            owner_table_refs(final(table)@, bid)
                == owner_table_refs(old(table)@, bid)
                    + owner_table_refs(taken_run_seq(at, taken@), bid),
        forall|bid: BlockId|
            owner_table_priv_refs(final(table)@, bid)
                == owner_table_priv_refs(old(table)@, bid)
                    + owner_table_priv_refs(taken_run_seq(at, taken@), bid),
        forall|bid: BlockId|
            owner_table_shared_refs(final(table)@, bid)
                == owner_table_shared_refs(old(table)@, bid)
                    + owner_table_shared_refs(taken_run_seq(at, taken@), bid),
{
    let ghost pre = table@;
    let ghost run = taken_run_seq(at, taken@);
    let len = taken.len();
    let old_len = table.len();
    let ins = table_find_ge(table.as_slice(), at);

    proof {
        // Every entry at `ins..old_len` must have `.0 >= at + len` because `[at, at + len)` is vacant.
        assert forall|m: int| ins as int <= m < old_len as int implies
            (#[trigger] pre[m]).0 as int >= (at as int) + (len as int)
        by {
            assert(pre[m].0 >= at);
            if (pre[m].0 as int) < (at as int) + (len as int) {
                let j = (pre[m].0 as int) - (at as int);
                assert(0 <= j < len as int);
                assert(pre[m].0 == (at + j) as u32);
                assert(table_has_pos(pre, (at + j) as u32));
                assert(false);
            }
        };
    }

    if ins == old_len {
        let mut k: usize = 0;
        while k < len
            invariant
                0 <= k <= len,
                ins == old_len,
                old_len == pre.len(),
                len == taken@.len(),
                run == taken_run_seq(at, taken@),
                (at as int) + (len as int) <= (u32::MAX as int) + 1,
                table@.len() == old_len as int + k as int,
                forall|m: int| 0 <= m < old_len as int ==> table@[m] == pre[m],
                forall|m: int| 0 <= m < k as int ==> table@[old_len as int + m] == run[m],
            decreases len - k,
        {
            proof {
                assert(run[k as int] == ((at + k as int) as u32, taken@[k as int]));
            }
            table.push((at + (k as u32), taken[k]));
            k = k + 1;
        }
    } else {
        let suffix_len = old_len - ins;
        let mut out: Vec<(u32, Held)> = Vec::with_capacity(old_len.saturating_add(len));
        let mut i: usize = 0;
        while i < ins
            invariant
                0 <= i <= ins,
                ins < old_len,
                old_len == pre.len(),
                table@ == pre,
                out@.len() == i as int,
                forall|m: int| 0 <= m < i as int ==> out@[m] == pre[m],
            decreases ins - i,
        {
            out.push(table[i]);
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < len
            invariant
                0 <= k <= len,
                ins < old_len,
                old_len == pre.len(),
                len == taken@.len(),
                run == taken_run_seq(at, taken@),
                (at as int) + (len as int) <= (u32::MAX as int) + 1,
                table@ == pre,
                out@.len() == ins as int + k as int,
                forall|m: int| 0 <= m < ins as int ==> out@[m] == pre[m],
                forall|m: int| 0 <= m < k as int ==> out@[ins as int + m] == run[m],
            decreases len - k,
        {
            proof {
                assert(run[k as int] == ((at + k as int) as u32, taken@[k as int]));
            }
            out.push((at + (k as u32), taken[k]));
            k = k + 1;
        }
        let mut s: usize = 0;
        while s < suffix_len
            invariant
                0 <= s <= suffix_len,
                ins + suffix_len == old_len,
                old_len == pre.len(),
                len == taken@.len(),
                run == taken_run_seq(at, taken@),
                table@ == pre,
                out@.len() == ins as int + len as int + s as int,
                forall|m: int| 0 <= m < ins as int ==> out@[m] == pre[m],
                forall|m: int| 0 <= m < len as int ==> out@[ins as int + m] == run[m],
                forall|m: int| (ins as int + len as int) <= m < (ins as int + len as int + s as int)
                    ==> (#[trigger] out@[m]) == pre[m - len as int],
            decreases suffix_len - s,
        {
            out.push(table[ins + s]);
            s = s + 1;
        }
        *table = out;
    }

    proof {
        lemma_table_insert_run_post(pre, table@, ins as int, at, taken@);
    }
}

/// Post-loop proof for [`table_insert_run`]: splicing `run` into vacant `[at, at + taken.len())`
/// at `ins` preserves strict ordering, maps each `at + j` to `taken[j]`, leaves every outside
/// position unchanged, and adds `run`'s per-block reference sums.
#[verifier::spinoff_prover]
proof fn lemma_table_insert_run_post(
    pre: Seq<(u32, Held)>,
    post: Seq<(u32, Held)>,
    ins: int,
    at: u32,
    taken: Seq<Held>,
)
    requires
        table_sorted(pre),
        taken.len() > 0,
        (at as int) + (taken.len() as int) <= (u32::MAX as int) + 1,
        0 <= ins <= pre.len(),
        forall|k: int| 0 <= k < ins ==> (#[trigger] pre[k]).0 < at,
        forall|k: int| ins <= k < pre.len() ==> (#[trigger] pre[k]).0 as int >= (at as int) + (taken.len() as int),
        post.len() == pre.len() + taken.len(),
        forall|m: int| 0 <= m < ins ==> post[m] == pre[m],
        forall|m: int| 0 <= m < taken.len() ==> post[ins + m] == taken_run_seq(at, taken)[m],
        forall|m: int| (ins + taken.len()) <= m < post.len() ==> (#[trigger] post[m]) == pre[m - taken.len()],
    ensures
        table_sorted(post),
        forall|j: int| 0 <= j < taken.len() ==>
            table_lookup_spec(post, (at + j) as u32) == Some(#[trigger] taken[j]),
        forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + (taken.len() as int))
            ==> table_lookup_spec(post, p) == table_lookup_spec(pre, p),
        forall|bid: BlockId|
            owner_table_refs(post, bid)
                == owner_table_refs(pre, bid)
                    + owner_table_refs(taken_run_seq(at, taken), bid),
        forall|bid: BlockId|
            owner_table_priv_refs(post, bid)
                == owner_table_priv_refs(pre, bid)
                    + owner_table_priv_refs(taken_run_seq(at, taken), bid),
        forall|bid: BlockId|
            owner_table_shared_refs(post, bid)
                == owner_table_shared_refs(pre, bid)
                    + owner_table_shared_refs(taken_run_seq(at, taken), bid),
{
    let len = taken.len() as int;
    let run = taken_run_seq(at, taken);
    let t_pre = pre.subrange(0, ins);
    let t_suf = pre.subrange(ins, pre.len() as int);
    assert(pre =~= t_pre + t_suf);
    assert(post =~= (t_pre + run) + t_suf);

    assert(table_sorted(post)) by {
        assert forall|a: int, b: int|
            #![trigger post[a], post[b]]
            0 <= a < b < post.len() implies post[a].0 < post[b].0
        by {
            if a < ins {
                assert(post[a] == pre[a]);
                if b < ins {
                    assert(post[b] == pre[b]);
                } else if b < ins + len {
                    assert(post[b] == run[b - ins]);
                } else {
                    assert(post[b] == pre[b - len]);
                }
            } else if a < ins + len {
                assert(post[a] == run[a - ins]);
                if b < ins + len {
                    assert(post[b] == run[b - ins]);
                } else {
                    assert(post[b] == pre[b - len]);
                }
            } else {
                assert(post[a] == pre[a - len]);
                assert(post[b] == pre[b - len]);
            }
        };
    };

    assert forall|j: int| 0 <= j < len implies
        table_lookup_spec(post, (at + j) as u32) == Some(#[trigger] taken[j])
    by {
        let idx = ins + j;
        assert(post[idx] == run[j]);
        lemma_sorted_lookup_at(post, idx);
    };

    assert forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + len)
        implies table_lookup_spec(post, p) == table_lookup_spec(pre, p)
    by {
        assert(table_has_pos(post, p) == table_has_pos(pre, p)) by {
            if table_has_pos(pre, p) {
                let idx = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == p;
                if idx < ins {
                    assert(post[idx] == pre[idx]);
                } else {
                    assert(post[idx + len] == pre[idx]);
                }
            }
            if table_has_pos(post, p) {
                let idx = choose|m: int| 0 <= m < post.len() && (#[trigger] post[m]).0 == p;
                if idx < ins {
                    assert(pre[idx] == post[idx]);
                } else if idx >= ins + len {
                    assert(pre[idx - len] == post[idx]);
                } else {
                    assert(post[idx] == run[idx - ins]);
                    assert(false);
                }
            }
        };
        if table_has_pos(pre, p) {
            let i1 = choose|m: int| 0 <= m < post.len() && (#[trigger] post[m]).0 == p;
            let i2 = choose|m: int| 0 <= m < pre.len() && (#[trigger] pre[m]).0 == p;
            let oi = if i1 < ins {
                i1
            } else if i1 >= ins + len {
                i1 - len
            } else {
                assert(post[i1] == run[i1 - ins]);
                assert(false);
                0
            };
            assert(pre[oi] == post[i1]);
            lemma_sorted_lookup_at(pre, oi);
            lemma_sorted_lookup_at(pre, i2);
            assert(pre[oi] == pre[i2]);
        }
    };

    assert forall|bid: BlockId|
        owner_table_refs(post, bid)
            == owner_table_refs(pre, bid) + owner_table_refs(run, bid)
    by {
        let f = f_held_refs(bid);
        lemma_seq_sum_concat(t_pre, run, f);
        lemma_seq_sum_concat(t_pre + run, t_suf, f);
        lemma_seq_sum_concat(t_pre, t_suf, f);
    };
    assert forall|bid: BlockId|
        owner_table_priv_refs(post, bid)
            == owner_table_priv_refs(pre, bid) + owner_table_priv_refs(run, bid)
    by {
        let f = f_held_priv_refs(bid);
        lemma_seq_sum_concat(t_pre, run, f);
        lemma_seq_sum_concat(t_pre + run, t_suf, f);
        lemma_seq_sum_concat(t_pre, t_suf, f);
    };
    assert forall|bid: BlockId|
        owner_table_shared_refs(post, bid)
            == owner_table_shared_refs(pre, bid) + owner_table_shared_refs(run, bid)
    by {
        let f = f_held_shared_refs(bid);
        lemma_seq_sum_concat(t_pre, run, f);
        lemma_seq_sum_concat(t_pre + run, t_suf, f);
        lemma_seq_sum_concat(t_pre, t_suf, f);
    };
}

/// If a block `bid` has a positive shared reference count in `run`, then some index of `run`
/// holds `Held::Shared(bid)`.
proof fn lemma_run_shared_refs_pos_witness(run: Seq<(u32, Held)>, bid: BlockId)
    requires
        owner_table_shared_refs(run, bid) > 0,
    ensures
        exists|j: int| 0 <= j < run.len() && run[j].1 == Held::Shared(bid),
    decreases run.len(),
{
    let f = f_held_shared_refs(bid);
    if run.len() > 0 {
        let last = (run.len() - 1) as int;
        if run[last].1 == Held::Shared(bid) {
            assert(0 <= last < run.len() && run[last].1 == Held::Shared(bid));
        } else {
            assert(f(run[last]) == 0nat);
            lemma_run_shared_refs_pos_witness(run.drop_last(), bid);
            let j = choose|j: int| 0 <= j < run.drop_last().len() && run.drop_last()[j].1 == Held::Shared(bid);
            assert(run[j] == run.drop_last()[j]);
        }
    }
}

/// [`owners_priv_valid_wf`] carries over when `owner_table_transfer_run` removes a contiguous run
/// from `lidx` and inserts those exact entries into `oidx`.
proof fn lemma_owners_priv_valid_wf_transfer_run(
    pre: Seq<Owner>,
    mid: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
    lidx: int,
    oidx: int,
    class: int,
    at: u32,
    taken: Seq<Held>,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        0 <= lidx < pre.len(),
        0 <= oidx < pre.len(),
        lidx != oidx,
        0 <= class < pre[lidx].tables@.len(),
        0 <= class < pre[oidx].tables@.len(),
        (at as int) + (taken.len() as int) <= (u32::MAX as int) + 1,
        mid =~= pre.update(lidx, mid[lidx]),
        post =~= mid.update(oidx, post[oidx]),
        mid[lidx].tables@ =~= pre[lidx].tables@.update(class, mid[lidx].tables@[class]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        table_sorted(pre[lidx].tables@[class]@),
        table_sorted(mid[lidx].tables@[class]@),
        table_sorted(pre[oidx].tables@[class]@),
        table_sorted(post[oidx].tables@[class]@),
        forall|j: int| 0 <= j < taken.len() ==>
            table_lookup_spec(pre[lidx].tables@[class]@, (at + j) as u32) == Some(#[trigger] taken[j]),
        forall|p: u32| (at as int) <= (p as int) && (p as int) < (at as int) + (taken.len() as int)
            ==> table_lookup_spec(mid[lidx].tables@[class]@, p).is_none(),
        forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + (taken.len() as int))
            ==> table_lookup_spec(mid[lidx].tables@[class]@, p)
                == table_lookup_spec(pre[lidx].tables@[class]@, p),
        forall|j: int| 0 <= j < taken.len() ==>
            table_lookup_spec(post[oidx].tables@[class]@, (at + j) as u32) == Some(#[trigger] taken[j]),
        forall|p: u32| ((p as int) < (at as int) || (p as int) >= (at as int) + (taken.len() as int))
            ==> table_lookup_spec(post[oidx].tables@[class]@, p)
                == table_lookup_spec(pre[oidx].tables@[class]@, p),
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        if oi == lidx && cls == class {
            let tbl_s = post[lidx].tables@[class]@;
            let pre_s = pre[lidx].tables@[class]@;
            assert(tbl_s == mid[lidx].tables@[class]@);
            let pair = tbl_s[j];
            lemma_sorted_lookup_at(tbl_s, j);
            assert(table_lookup_spec(pre_s, pair.0) == Some(pair.1));
            let pj = choose|m: int| 0 <= m < pre_s.len() && (#[trigger] pre_s[m]).0 == pair.0;
            lemma_sorted_lookup_at(pre_s, pj);
            assert(pre[lidx].tables@[class]@[pj] == pair);
        } else if oi == oidx && cls == class {
            let tbl_s = post[oidx].tables@[class]@;
            let pair = tbl_s[j];
            lemma_sorted_lookup_at(tbl_s, j);
            if (at as int) <= (pair.0 as int) && (pair.0 as int) < (at as int) + (taken.len() as int) {
                let k = (pair.0 as int) - (at as int);
                assert(pair.1 == taken[k]);
                let pre_l = pre[lidx].tables@[class]@;
                assert(table_lookup_spec(pre_l, pair.0) == Some(pair.1));
                let pj = choose|m: int| 0 <= m < pre_l.len() && (#[trigger] pre_l[m]).0 == pair.0;
                lemma_sorted_lookup_at(pre_l, pj);
                assert(pre[lidx].tables@[class]@[pj] == pair);
            } else {
                let pre_t = pre[oidx].tables@[class]@;
                assert(table_lookup_spec(pre_t, pair.0) == Some(pair.1));
                let pj = choose|m: int| 0 <= m < pre_t.len() && (#[trigger] pre_t[m]).0 == pair.0;
                lemma_sorted_lookup_at(pre_t, pj);
                assert(pre[oidx].tables@[class]@[pj] == pair);
            }
        } else if oi == lidx {
            assert(post[oi].tables@[cls] == pre[oi].tables@[cls]);
            assert(post[oi].tables@[cls]@[j] == pre[oi].tables@[cls]@[j]);
        } else if oi == oidx {
            assert(post[oi].tables@[cls] == pre[oi].tables@[cls]);
            assert(post[oi].tables@[cls]@[j] == pre[oi].tables@[cls]@[j]);
        } else {
            assert(post[oi] == pre[oi]);
        }
    };
}

/// Per-block owner sums after `owner_table_transfer_run` moves the contiguous run `run` at `class`
/// from owner `lidx` to distinct owner `oidx` (where those positions were vacant): every block's
/// total, slot, private, and shared owner reference sums are unchanged.
proof fn lemma_owner_table_transfer_run_sums(
    pre: Seq<Owner>,
    mid: Seq<Owner>,
    post: Seq<Owner>,
    lidx: int,
    oidx: int,
    class: int,
    run: Seq<(u32, Held)>,
)
    requires
        0 <= lidx < pre.len(),
        0 <= oidx < pre.len(),
        lidx != oidx,
        0 <= class < pre[lidx].tables@.len(),
        0 <= class < pre[oidx].tables@.len(),
        mid =~= pre.update(lidx, mid[lidx]),
        post =~= mid.update(oidx, post[oidx]),
        mid[lidx].tables@ =~= pre[lidx].tables@.update(class, mid[lidx].tables@[class]),
        mid[lidx].slot == pre[lidx].slot,
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        post[oidx].slot == pre[oidx].slot,
        forall|bid: BlockId|
            owner_table_refs(pre[lidx].tables@[class]@, bid)
                == owner_table_refs(mid[lidx].tables@[class]@, bid)
                    + owner_table_refs(run, bid),
        forall|bid: BlockId|
            owner_table_priv_refs(pre[lidx].tables@[class]@, bid)
                == owner_table_priv_refs(mid[lidx].tables@[class]@, bid)
                    + owner_table_priv_refs(run, bid),
        forall|bid: BlockId|
            owner_table_shared_refs(pre[lidx].tables@[class]@, bid)
                == owner_table_shared_refs(mid[lidx].tables@[class]@, bid)
                    + owner_table_shared_refs(run, bid),
        forall|bid: BlockId|
            owner_table_refs(post[oidx].tables@[class]@, bid)
                == owner_table_refs(pre[oidx].tables@[class]@, bid)
                    + owner_table_refs(run, bid),
        forall|bid: BlockId|
            owner_table_priv_refs(post[oidx].tables@[class]@, bid)
                == owner_table_priv_refs(pre[oidx].tables@[class]@, bid)
                    + owner_table_priv_refs(run, bid),
        forall|bid: BlockId|
            owner_table_shared_refs(post[oidx].tables@[class]@, bid)
                == owner_table_shared_refs(pre[oidx].tables@[class]@, bid)
                    + owner_table_shared_refs(run, bid),
    ensures
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_refs(b)) == seq_sum(pre, f_owner_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_priv_refs(b)) == seq_sum(pre, f_owner_priv_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_shared_refs(b)) == seq_sum(pre, f_owner_shared_refs(b)),
{
    let pre_l = pre[lidx];
    let post_l = mid[lidx];
    let pre_t = pre[oidx];
    let post_t = post[oidx];
    assert(mid[oidx] == pre_t);
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_refs(b)) == seq_sum(pre, f_owner_refs(b))
    by {
        lemma_seq_sum_update(pre_l.tables@, class, post_l.tables@[class], f_owner_table_refs(b));
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_refs(b));
        lemma_seq_sum_update(pre_t.tables@, class, post_t.tables@[class], f_owner_table_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b))
    by {
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_slot_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_slot_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_priv_refs(b)) == seq_sum(pre, f_owner_priv_refs(b))
    by {
        lemma_seq_sum_update(pre_l.tables@, class, post_l.tables@[class], f_owner_table_priv_refs(b));
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_priv_refs(b));
        lemma_seq_sum_update(pre_t.tables@, class, post_t.tables@[class], f_owner_table_priv_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_priv_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_shared_refs(b)) == seq_sum(pre, f_owner_shared_refs(b))
    by {
        lemma_seq_sum_update(pre_l.tables@, class, post_l.tables@[class], f_owner_table_shared_refs(b));
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_shared_refs(b));
        lemma_seq_sum_update(pre_t.tables@, class, post_t.tables@[class], f_owner_table_shared_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_shared_refs(b));
    };
}

impl BufferPool {
    /// Collects every block ID currently referenced by any group's deferred `Commit` into a set
    /// once (zero heap allocation when empty), letting callers query `deferred_commits.find(&bid)`
    /// in O(1) per block instead of rescanning every group's deferred queue inside block loops.
    pub(super) fn collect_deferred_commit_blocks(&self) -> (res: DenseMap<BlockId, ()>)
        requires
            self.inv(),
        ensures
            res.wf(),
            forall|gi: int, di: int|
                0 <= gi < self.workload.groups.vals_spec().len()
                    && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                    Deferred::Commit { block, .. }
                    | Deferred::Seal { block, .. } => res.dom_spec().contains(block),
                    _ => true,
                },
    {
        proof {
            self.workload.groups.lemma_wf_lens();
        }
        let mut set: DenseMap<BlockId, ()> = DenseMap::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                set.wf(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                forall|g2: int, d2: int|
                    0 <= g2 < gi
                        && 0 <= d2 < (#[trigger] self.workload.groups.vals_spec()[g2]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[g2].deferred@[d2]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => set.dom_spec().contains(block),
                        _ => true,
                    },
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let deferred = &self.workload.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    set.wf(),
                    gi < self.workload.groups.keys_spec().len(),
                    *deferred == self.workload.groups.vals_spec()[gi as int].deferred,
                    0 <= di <= deferred@.len(),
                    forall|g2: int, d2: int|
                        0 <= g2 < gi
                            && 0 <= d2 < (#[trigger] self.workload.groups.vals_spec()[g2]).deferred@.len()
                        ==> match (#[trigger] self.workload.groups.vals_spec()[g2].deferred@[d2]).1 {
                            Deferred::Commit { block, .. }
                            | Deferred::Seal { block, .. } => set.dom_spec().contains(block),
                            _ => true,
                        },
                    forall|d2: int|
                        0 <= d2 < di ==> match (#[trigger] deferred@[d2]).1 {
                            Deferred::Commit { block, .. }
                            | Deferred::Seal { block, .. } => set.dom_spec().contains(block),
                            _ => true,
                        },
                decreases deferred@.len() - di,
            {
                if let Deferred::Commit { block, .. } | Deferred::Seal { block, .. } = &deferred[di].1 {
                    let _ = set.insert(*block, ());
                }
                di = di + 1;
            }
            gi = gi + 1;
        }
        set
    }

    /// Moves the contiguous run `(at + j, taken[j])` (`0 <= j < taken.len()`) directly from owner
    /// `lidx`'s table of `class` into the vacant `[at, at + taken.len())` range of distinct owner
    /// `oidx`'s table of `class` in a single O(|lender| + |target| + |taken|) pass. Every block's
    /// total, slot, private, and shared owner counts are unchanged, so `refs_balanced` and
    /// `roles_ok` hold without moving through `ghost_held` or `ghost_priv`.
    #[verifier::spinoff_prover]
    fn owner_table_transfer_run(
        &mut self,
        lidx: usize,
        oidx: usize,
        class: u8,
        at: u32,
        taken: &Vec<Held>,
    )
        requires
            old(self).inv(),
            lidx < old(self).workload.owners.keys_spec().len(),
            oidx < old(self).workload.owners.keys_spec().len(),
            lidx != oidx,
            (class as usize) < old(self).workload.owners.vals_spec()[lidx as int].tables@.len(),
            (class as usize) < old(self).workload.owners.vals_spec()[oidx as int].tables@.len(),
            taken@.len() > 0,
            (at as int) + (taken@.len() as int) <= (u32::MAX as int) + 1,
            forall|j: int| 0 <= j < taken@.len() ==> {
                let p = (at + j) as u32;
                &&& table_lookup_spec(
                    old(self).workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                    p,
                ) == Some(#[trigger] taken@[j])
                &&& !table_has_pos(
                    old(self).workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                    p,
                )
                // Host isolation (P9): what a take moves lies on a device.
                &&& !old(self).on_host_spec(taken@[j].block_id_spec())
                &&& match taken@[j] {
                    Held::Private(bid) => forall|gi: int, di: int|
                        0 <= gi < old(self).workload.groups.vals_spec().len()
                            && 0 <= di < (#[trigger] old(self).workload.groups.vals_spec()[gi]).deferred@.len()
                        ==> match (#[trigger] old(self).workload.groups.vals_spec()[gi].deferred@[di]).1 {
                            Deferred::Commit { block, .. }
                            | Deferred::Seal { block, .. } => block != bid,
                            _ => true,
                        },
                    Held::Shared(bid) => (
                        block_seen_map(
                            old(self).store.cache.map_view(),
                            old(self).topology.sessions.map_view(),
                            bid,
                            old(self).workload.owners.keys_spec()[oidx as int].0,
                        )
                        && forall|i: int|
                            0 <= i < old(self).handoffs.imported_sources.keys_spec().len()
                                && old(self).handoffs.imported_sources.vals_spec()[i] == bid
                            ==> (#[trigger] old(self).handoffs.imported_sources.keys_spec()[i]).client
                                == old(self).workload.owners.keys_spec()[oidx as int].0
                    ),
                }
            },
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
    {
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_lender = pre_owners[lidx as int];
        let ghost pre_target = pre_owners[oidx as int];
        let ghost lkey = self.workload.owners.keys_spec()[lidx as int];
        let ghost okey = self.workload.owners.keys_spec()[oidx as int];
        let ghost run = taken_run_seq(at, taken@);
        proof {
            self.workload.owners.lemma_map_view_at(lidx as int);
            self.workload.owners.lemma_map_view_at(oidx as int);
        }

        let mut lender = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(lidx, &mut lender);
        let mut ltbl: Vec<(u32, Held)> = Vec::new();
        lender.tables.set_and_swap(class as usize, &mut ltbl);
        table_remove_run(&mut ltbl, at, taken);
        lender.tables.set_and_swap(class as usize, &mut ltbl);
        let ghost new_lender = lender;
        self.workload.owners.swap_val(lidx, &mut lender);
        let ghost mid_owners = self.workload.owners.vals_spec();
        let ghost mid_owners_map = self.workload.owners.map_view();

        let mut target = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(oidx, &mut target);
        let mut ttbl: Vec<(u32, Held)> = Vec::new();
        target.tables.set_and_swap(class as usize, &mut ttbl);
        proof {
            assert forall|p: u32|
                (at as int) <= (p as int) && (p as int) < (at as int) + (taken@.len() as int)
                implies !#[trigger] table_has_pos(ttbl@, p)
            by {
                let j = (p as int) - (at as int);
                let _h = taken@[j];
                assert(p == (at + j) as u32);
            };
        }
        table_insert_run(&mut ttbl, at, taken);
        target.tables.set_and_swap(class as usize, &mut ttbl);
        let ghost new_target = target;
        self.workload.owners.swap_val(oidx, &mut target);

        proof {
            assert(lkey != okey);
            assert(pre_owners_map[lkey] == pre_lender);
            assert(pre_owners_map[okey] == pre_target);
            assert(new_lender.tables@ =~= pre_lender.tables@.update(class as int, new_lender.tables@[class as int]));
            assert(new_target.tables@ =~= pre_target.tables@.update(class as int, new_target.tables@[class as int]));
            assert(mid_owners =~= pre_owners.update(lidx as int, new_lender));
            assert(self.workload.owners.vals_spec() =~= mid_owners.update(oidx as int, new_target));
            assert(mid_owners_map =~= pre_owners_map.insert(lkey, new_lender));
            assert(self.workload.owners.map_view() =~= mid_owners_map.insert(okey, new_target));

            assert(owner_tables_wf(self.workload.owners.map_view())) by {
                assert forall|ok: (ClientId, OwnerId), c: int|
                    self.workload.owners.map_view().dom().contains(ok)
                        && 0 <= c < (#[trigger] self.workload.owners.map_view()[ok].tables@).len()
                implies table_sorted((#[trigger] self.workload.owners.map_view()[ok].tables@[c])@) by {
                    if ok == lkey {
                        if c != class as int {
                            assert(new_lender.tables@[c] == pre_lender.tables@[c]);
                        }
                    } else if ok == okey {
                        if c != class as int {
                            assert(new_target.tables@[c] == pre_target.tables@[c]);
                        }
                    } else {
                        assert(self.workload.owners.map_view()[ok] == pre_owners_map[ok]);
                    }
                };
            };

            lemma_owner_table_transfer_run_sums(
                pre_owners,
                mid_owners,
                self.workload.owners.vals_spec(),
                lidx as int,
                oidx as int,
                class as int,
                run,
            );
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    self._ghost_held@,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        pre_owners,
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };

            assert(deferred_commits_wf(
                self.workload.groups.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
            )) by {
                assert forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                    (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                    match d {
                        Deferred::Commit { queue, owner: co, class: cc, at: ca, block: cb, .. }
                        | Deferred::Seal { queue, owner: co, class: cc, at: ca, block: cb, .. } => {
                            if seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(cb)) > 0 {
                                assert(seq_sum(pre_owners, f_owner_priv_refs(cb)) > 0);
                                let dk = (queue.0, co);
                                let in_run = (at as int) <= (ca as int)
                                    && (ca as int) < (at as int) + (taken@.len() as int);
                                if dk == lkey {
                                    if cc == class {
                                        if in_run {
                                            let j = (ca as int) - (at as int);
                                            assert(taken@[j] == Held::Private(cb));
                                            assert(false);
                                        }
                                        assert(table_lookup_spec(new_lender.tables@[class as int]@, ca)
                                            == table_lookup_spec(pre_lender.tables@[class as int]@, ca));
                                    } else {
                                        assert(new_lender.tables@[cc as int] == pre_lender.tables@[cc as int]);
                                    }
                                } else if dk == okey {
                                    if cc == class {
                                        if in_run {
                                            let j = (ca as int) - (at as int);
                                            let _h = taken@[j];
                                            assert(table_lookup_spec(pre_target.tables@[class as int]@, ca)
                                                == Some(Held::Private(cb)));
                                            assert(table_has_pos(pre_target.tables@[class as int]@, ca));
                                            assert(false);
                                        }
                                        assert(table_lookup_spec(new_target.tables@[class as int]@, ca)
                                            == table_lookup_spec(pre_target.tables@[class as int]@, ca));
                                    } else {
                                        assert(new_target.tables@[cc as int] == pre_target.tables@[cc as int]);
                                    }
                                } else {
                                    assert(self.workload.owners.map_view()[dk] == pre_owners_map[dk]);
                                }
                            }
                        }
                        _ => {}
                    }
                };
            };

            lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                pre_owners_map,
                mid_owners_map,
                lkey,
                new_lender,
            );
            lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                mid_owners_map,
                self.workload.owners.map_view(),
                okey,
                new_target,
            );

            lemma_owners_priv_valid_wf_transfer_run(
                pre_owners,
                mid_owners,
                self.workload.owners.vals_spec(),
                self.store.blocks@,
                lidx as int,
                oidx as int,
                class as int,
                at,
                taken@,
            );

            assert forall|b: BlockId| #[trigger] owner_shared_refs(new_lender, b) > 0
                implies owner_shared_refs(pre_owners_map[lkey], b) > 0
            by {
                lemma_seq_sum_update(
                    pre_lender.tables@,
                    class as int,
                    new_lender.tables@[class as int],
                    f_owner_table_shared_refs(b),
                );
            };
            lemma_pins_visible_owner_same(
                pre_owners_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                lkey,
                new_lender,
            );
            lemma_imported_sources_owner_same(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.topology.sessions.map_view(),
                lkey,
                new_lender,
            );
            let added = |b: BlockId| exists|j: int|
                0 <= j < taken@.len() && (#[trigger] taken@[j]) == Held::Shared(b);
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.workload.owners.map_view(), o, b)
                implies owner_pins(mid_owners_map, o, b) || (o.0 == okey.0 && added(b))
            by {
                if o == okey {
                    lemma_seq_sum_update(
                        pre_target.tables@,
                        class as int,
                        new_target.tables@[class as int],
                        f_owner_table_shared_refs(b),
                    );
                    if !owner_pins(mid_owners_map, o, b) {
                        assert(owner_table_shared_refs(run, b) > 0);
                        lemma_run_shared_refs_pos_witness(run, b);
                        let j = choose|j: int| 0 <= j < run.len() && run[j].1 == Held::Shared(b);
                        assert(taken@[j] == Held::Shared(b));
                    }
                } else {
                    assert(self.workload.owners.map_view()[o] == mid_owners_map[o]);
                }
            };
            lemma_pins_visible_owners(
                mid_owners_map,
                self.workload.owners.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                okey.0,
                added,
            );
            lemma_imported_sources_owners(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                mid_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                okey.0,
                added,
            );

            // The lender's table loses a contiguous run and the target's gains those device blocks:
            // every host block an owner names it named before.
            assert forall|o: (ClientId, OwnerId), c: int, p: u32|
                self.workload.owners.map_view().dom().contains(o)
                    && #[trigger] owner_names_host(self.workload.owners.map_view()[o], c, p, self.store.blocks@, self.topology.regions@)
                implies self.handoffs.lends.dom_spec().contains(o) || (
                    pre_owners_map.dom().contains(o)
                        && owner_names_host(pre_owners_map[o], c, p, self.store.blocks@, self.topology.regions@)
                        && (self.handoffs.lends.dom_spec().contains(o) ==> self.handoffs.lends.dom_spec().contains(o))
                )
            by {
                let in_run = (at as int) <= (p as int)
                    && (p as int) < (at as int) + (taken@.len() as int);
                if o == lkey {
                    if c == class as int {
                        if !in_run {
                            assert(table_lookup_spec(new_lender.tables@[class as int]@, p)
                                == table_lookup_spec(pre_lender.tables@[class as int]@, p));
                        }
                    } else {
                        assert(new_lender.tables@[c] == pre_lender.tables@[c]);
                    }
                } else if o == okey {
                    if c == class as int {
                        if !in_run {
                            assert(table_lookup_spec(new_target.tables@[class as int]@, p)
                                == table_lookup_spec(pre_target.tables@[class as int]@, p));
                        } else {
                            let j = (p as int) - (at as int);
                            assert(table_lookup_spec(new_target.tables@[class as int]@, p)
                                == Some(taken@[j]));
                            assert(!self.on_host_spec(taken@[j].block_id_spec()));
                        }
                    } else {
                        assert(new_target.tables@[c] == pre_target.tables@[c]);
                    }
                } else {
                    assert(self.workload.owners.map_view()[o] == pre_owners_map[o]);
                }
            };
            lemma_host_blocks_lent(
                pre_owners_map,
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
    }

    /// Resolves the target placement, memory, paging flag, and encoding for `(client, group, class)`
    /// once so block scans avoid repeating session/group/class lookups per block.
    fn take_target(&self, client: ClientId, group: GroupId, class: u8) -> Option<TakeTarget>
        requires
            self.inv(),
    {
        let region = match self.workload.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return None,
        };
        let memory = self.lies_in(region, self.memory(client, group));
        let paged = self.paged_class(client, class);
        let wanted = self.topology.representation(client, class);
        Some(TakeTarget { region, memory, paged, wanted })
    }

    /// Whether the shared block `bid` is a device copy (or same-session imported dedup block) of
    /// class `class` usable by `group` of `client` (in place, in `group`'s region, memory and
    /// representation, and visible to `client`).
    pub(super) fn usable_block(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        bid: BlockId,
    ) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> (
                (bid as int) < self.store.blocks@.len()
                && self.store.blocks@[bid as int].is_some()
                && block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), bid, client)
                && forall|i: int|
                    0 <= i < self.handoffs.imported_sources.keys_spec().len()
                        && self.handoffs.imported_sources.vals_spec()[i] == bid
                    ==> (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == client
            ),
    {
        match self.take_target(client, group, class) {
            Some(target) => self.usable_block_with(client, class, &target, bid),
            None => false,
        }
    }

    /// Precomputed-target form of [`BufferPool::usable_block`].
    fn usable_block_with(
        &self,
        client: ClientId,
        class: u8,
        target: &TakeTarget,
        bid: BlockId,
    ) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> (
                (bid as int) < self.store.blocks@.len()
                && self.store.blocks@[bid as int].is_some()
                && block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), bid, client)
                && forall|i: int|
                    0 <= i < self.handoffs.imported_sources.keys_spec().len()
                        && self.handoffs.imported_sources.vals_spec()[i] == bid
                    ==> (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == client
            ),
    {
        let region = target.region;
        let memory = target.memory;
        let paged = target.paged;
        let wanted = &target.wanted;
        let key = match self.store.key(bid) {
            Some(k) => k,
            None => {
                // Not in `cache`: check same-session `imported_sources` in O(1) (`key.client == client`).
                let ik = match self.handoffs.imported_source_key(bid) {
                    Some(k) => k,
                    None => return false,
                };
                let placed = if paged {
                    self.store.paged(bid)
                } else {
                    self.store.region(bid) == region
                };
                let held = self.store.encoding(bid);
                if ik.client == client
                    && ik.class == class
                    && placed
                    && bytes32_eq(&held.0, &wanted.0)
                    && bytes32_eq(&held.1, &wanted.1)
                    && self.store.valid(bid).meets(memory)
                    && !self.block_in_foreign_dual_mutable(client, bid)
                    && !self.block_in_closed_region(bid)
                    && self.block_within_client_mapped(client, bid)
                {
                    proof {
                        self.handoffs.imported_sources.lemma_wf_lens();
                        let ii = choose|i: int|
                            0 <= i < self.handoffs.imported_sources.keys_spec().len()
                                && self.handoffs.imported_sources.keys_spec()[i] == ik;
                        self.handoffs.imported_sources.lemma_map_view_at(ii);
                        assert(self.handoffs.imported_sources.vals_spec()[ii] == bid);
                        lemma_seq_sum_at(
                            self.handoffs.imported_sources.vals_spec(),
                            ii,
                            super::f_bid_count(bid),
                        );
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            bid,
                        ));
                        self.lemma_held_is_live(bid);
                        // `imp >= 1 ==> cr == 0`: absent from `cache`, so `block_seen_map` is vacuous.
                        assert forall|k: Key, d: int|
                            self.store.cache.map_view().dom().contains(k)
                                && 0 <= d < self.store.cache.map_view()[k].device@.len()
                                && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
                            implies spec_visible_client(
                                self.topology.sessions.map_view(),
                                self.store.cache.map_view()[k].device@[d].1,
                                client,
                            )
                        by {
                            self.store.cache.lemma_wf_lens();
                            let c2 = choose|c: int|
                                0 <= c < self.store.cache.keys_spec().len()
                                    && self.store.cache.keys_spec()[c] == k;
                            self.store.cache.lemma_map_view_at(c2);
                            lemma_seq_sum_at(
                                self.store.cache.vals_spec()[c2].device@,
                                d,
                                f_device_refs(bid),
                            );
                            lemma_seq_sum_at(
                                self.store.cache.vals_spec(),
                                c2,
                                f_entry_device_refs(bid),
                            );
                        };
                        // `imp <= 1`: `ii` is the unique entry in `imported_sources` for `bid`.
                        assert forall|j: int|
                            0 <= j < self.handoffs.imported_sources.keys_spec().len()
                                && self.handoffs.imported_sources.vals_spec()[j] == bid
                            implies (#[trigger] self.handoffs.imported_sources.keys_spec()[j]).client == client
                        by {
                            if j != ii {
                                if j < ii {
                                    crate::collections::lemma_seq_sum_two_at(
                                        self.handoffs.imported_sources.vals_spec(),
                                        j,
                                        ii,
                                        super::f_bid_count(bid),
                                    );
                                } else {
                                    crate::collections::lemma_seq_sum_two_at(
                                        self.handoffs.imported_sources.vals_spec(),
                                        ii,
                                        j,
                                        super::f_bid_count(bid),
                                    );
                                }
                            }
                        };
                    }
                    return true;
                }
                return false;
            }
        };
        let cidx = match self.store.cache_find(&key) {
            Some(i) => i,
            None => return false,
        };
        let entry = self.store.cache.val_at(cidx);
        if entry.class != class {
            return false;
        }
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.store.cache.keys_spec().len(),
                *entry == self.store.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (found, maker) = entry.device[i];
            if found == bid {
                let placed = if paged {
                    self.store.paged(bid)
                } else {
                    self.store.region(bid) == region
                };
                let held = self.store.encoding(bid);
                if placed
                    && bytes32_eq(&held.0, &wanted.0)
                    && bytes32_eq(&held.1, &wanted.1)
                    && self.store.valid(bid).meets(memory)
                    && self.topology.visible(maker, client)
                    && !self.block_in_foreign_dual_mutable(client, bid)
                    && !self.block_in_closed_region(bid)
                    && self.block_within_client_mapped(client, bid)
                {
                    proof {
                        self.store.cache.lemma_wf_lens();
                        lemma_seq_sum_at(entry.device@, i as int, f_device_refs(bid));
                        lemma_seq_sum_at(self.store.cache.vals_spec(), cidx as int, f_entry_refs(bid));
                        lemma_seq_sum_at(self.store.cache.vals_spec(), cidx as int, f_entry_device_refs(bid));
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            bid,
                        ));
                        self.lemma_held_is_live(bid);
                        assert forall|k: Key, d: int|
                            self.store.cache.map_view().dom().contains(k)
                                && 0 <= d < self.store.cache.map_view()[k].device@.len()
                                && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
                            implies spec_visible_client(
                                self.topology.sessions.map_view(),
                                self.store.cache.map_view()[k].device@[d].1,
                                client,
                            )
                        by {
                            let c2 = choose|c: int|
                                0 <= c < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[c] == k;
                            self.store.cache.lemma_map_view_at(c2);
                            lemma_device_copy_unique(
                                self.store.cache.vals_spec(),
                                bid,
                                cidx as int,
                                i as int,
                                c2,
                                d,
                            );
                        };
                        // `cd == 1 ==> imp == 0`: absent from `imported_sources`.
                        assert forall|j: int|
                            0 <= j < self.handoffs.imported_sources.keys_spec().len()
                                && self.handoffs.imported_sources.vals_spec()[j] == bid
                            implies (#[trigger] self.handoffs.imported_sources.keys_spec()[j]).client == client
                        by {
                            self.handoffs.imported_sources.lemma_wf_lens();
                            lemma_seq_sum_at(
                                self.handoffs.imported_sources.vals_spec(),
                                j,
                                super::f_bid_count(bid),
                            );
                        };
                    }
                    return true;
                }
                return false;
            }
            i = i + 1;
        }
        false
    }

    /// Whether a private committed block `bid` is readable in place by `group` of `client` for
    /// `class` (in `group`'s region, memory and representation).
    pub(super) fn private_usable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        bid: BlockId,
    ) -> bool
        requires
            self.inv(),
    {
        match self.take_target(client, group, class) {
            Some(target) => self.private_usable_with(client, &target, bid),
            None => false,
        }
    }

    /// Precomputed-target form of [`BufferPool::private_usable`].
    fn private_usable_with(&self, client: ClientId, target: &TakeTarget, bid: BlockId) -> bool
        requires
            self.inv(),
    {
        let placed = if target.paged {
            self.store.paged(bid)
        } else {
            self.store.region(bid) == target.region
        };
        let held = self.store.encoding(bid);
        placed
            && bytes32_eq(&held.0, &target.wanted.0)
            && bytes32_eq(&held.1, &target.wanted.1)
            && self.store.valid(bid).meets(target.memory)
            && !self.block_in_foreign_dual_mutable(client, bid)
            && !self.block_in_closed_region(bid)
            && self.block_within_client_mapped(client, bid)
    }

    /// See [`crate::storage::Request::Take`]: moves the lent owner's committed blocks of `class`
    /// from position `at` onward (up to `count`) directly into the asking owner's table at the
    /// same positions, with no byte copied, stopping at the first position not held committed,
    /// not readable in place by the asking group, or moved by another queue pair's workers.
    #[verifier::spinoff_prover]
    pub(crate) fn take_lent(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        (session, lent): (ClientId, OwnerId),
        (class, at, count): (u8, u32, u32),
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let oidx = match self.workload.settled(client, owner) {
            Ok(idx) => idx,
            Err(c) => return Err(c),
        };
        let group = self.workload.owners.val_at(oidx).group;
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        if self.handoffs.lends_find(session, lent).is_none() {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        let lidx = match self.workload.owners_find(session, lent) {
            Some(idx) => idx,
            None => return Ok(Some(Completion::Taken { blocks: Vec::new() })),
        };
        if lidx == oidx {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        let lent_group = self.workload.owners.val_at(lidx).group;
        if !self.group_reads_in_place(client, group, session, lent_group) {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        if (class as usize) >= self.workload.owners.val_at(lidx).tables.len() {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        let target = match self.take_target(client, group, class) {
            Some(t) => t,
            None => return Ok(Some(Completion::Taken { blocks: Vec::new() })),
        };

        // Locate `at` once in the lender's sorted table and walk the contiguous run linearly.
        proof {
            self.workload.owners.lemma_map_view_at(lidx as int);
        }
        let ltbl_len = self.workload.owners.val_at(lidx).tables[class as usize].len();
        let start = table_find_ge(
            self.workload.owners.val_at(lidx).tables[class as usize].as_slice(),
            at,
        );
        let rem = ltbl_len - start;
        let deferred_commits = self.collect_deferred_commit_blocks();
        let mut taken: Vec<Held> = Vec::new();
        let mut off: u32 = 0;
        while off < count
            invariant
                self.inv(),
                *self == *old(self),
                deferred_commits.wf(),
                forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                        _ => true,
                    },
                oidx < self.workload.owners.keys_spec().len(),
                self.workload.owners.keys_spec()[oidx as int] == (client, owner),
                lidx < self.workload.owners.keys_spec().len(),
                lidx != oidx,
                (class as usize) < self.workload.owners.vals_spec()[lidx as int].tables@.len(),
                ltbl_len == self.workload.owners.vals_spec()[lidx as int].tables@[class as int]@.len(),
                start <= ltbl_len,
                rem == ltbl_len - start,
                table_sorted(self.workload.owners.vals_spec()[lidx as int].tables@[class as int]@),
                0 <= off <= count,
                taken@.len() == off,
                forall|j: int| 0 <= j < taken@.len() ==> {
                    let p = (at + j) as u32;
                    &&& j <= u32::MAX as int - at as int
                    &&& table_lookup_spec(
                        self.workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                        p,
                    ) == Some(#[trigger] taken@[j])
                    &&& !self.on_host_spec(taken@[j].block_id_spec())
                    &&& match taken@[j] {
                        Held::Private(bid) => forall|gi: int, di: int|
                            0 <= gi < self.workload.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                            ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                                Deferred::Commit { block, .. }
                                | Deferred::Seal { block, .. } => block != bid,
                                _ => true,
                            },
                        Held::Shared(bid) => (
                            block_seen_map(
                                self.store.cache.map_view(),
                                self.topology.sessions.map_view(),
                                bid,
                                client,
                            )
                            && forall|i: int|
                                0 <= i < self.handoffs.imported_sources.keys_spec().len()
                                    && self.handoffs.imported_sources.vals_spec()[i] == bid
                                ==> (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == client
                        ),
                    }
                },
            decreases count - off,
        {
            if off > u32::MAX - at || (off as usize) >= rem {
                break;
            }
            let pos = at + off;
            let idx = start + (off as usize);
            let pair = self.workload.owners.val_at(lidx).tables[class as usize][idx];
            if pair.0 != pos {
                break;
            }
            let entry = pair.1;
            proof {
                lemma_sorted_lookup_at(
                    self.workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                    idx as int,
                );
            }
            let ok = match entry {
                // A block a swap moved to host memory is read by no step: it is copied back by
                // an import, never taken in place.
                Held::Shared(bid) => {
                    self.usable_block_with(client, class, &target, bid)
                        && !self.moved_elsewhere(queue, bid)
                        && !self.lies_on_host(bid)
                }
                Held::Private(bid) => {
                    self.store.committed(bid)
                        && self.private_usable_with(client, &target, bid)
                        && (deferred_commits.is_empty() || deferred_commits.find(&bid).is_none())
                        && !self.moved_elsewhere(queue, bid)
                        && !self.lies_on_host(bid)
                }
            };
            if !ok {
                break;
            }
            taken.push(entry);
            off = off + 1;
        }

        if taken.is_empty() {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        if taken.len() > (u32::MAX as usize)
            || !self.free_positions(client, owner, class, at, taken.len() as u32)
        {
            return Err(Cause::Position);
        }

        // Collect each taken block's stated places before moving the entire run in one O(|table|) pass.
        let mut stated: Vec<Vec<Page>> = Vec::with_capacity(taken.len());
        let mut k: usize = 0;
        while k < taken.len()
            invariant
                *self == *old(self),
                0 <= k <= taken@.len(),
            decreases taken@.len() - k,
        {
            stated.push(self.block_stated(taken[k].block_id()));
            k = k + 1;
        }

        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
            assert forall|j: int| 0 <= j < taken@.len() implies {
                let _h = #[trigger] taken@[j];
                !table_has_pos(
                    self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                    (at + j) as u32,
                )
            } by {
                let p = (at + j) as u32;
                let tbl = self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@;
                if table_has_pos(tbl, p) {
                    let i = choose|i: int| 0 <= i < tbl.len() && (#[trigger] tbl[i]).0 == p;
                    assert(self.workload.owners.map_view()[(client, owner)].tables@[class as int]@[i].0 == p);
                }
            };
        }
        self.owner_table_transfer_run(lidx, oidx, class, at, &taken);

        // The queue pair's tables name the taken blocks' pages from now on: a paged block is
        // moved by no allocator but its own lessee's, whose workers alone repoint tables.
        let mut pi: usize = 0;
        while pi < taken.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= pi <= taken@.len(),
            decreases taken@.len() - pi,
        {
            self.pin_pages(queue, taken[pi].block_id());
            pi = pi + 1;
        }

        Ok(Some(Completion::Taken { blocks: stated }))
    }
}

} // verus!
