//! Formally verified transfer plan checker.
//!
//! Gates every computed transfer manifest (`storage::manifest::Manifest`) and every
//! `Request::Derive` before any ledger storage is admitted or any copy executes. Proves, for
//! every accepted plan:
//! - target GPU assignments are in bounds and pairwise distinct;
//! - round boundaries are strictly increasing within the copy list;
//! - every source and target 2D strided extent has positive width and row count, non-overlapping
//!   row pitch (`rows > 1 ==> pitch >= length`), no 64-bit address overflow, and lies strictly
//!   within its storage or staging byte bound;
//! - every derived target tensor is covered by at least one span;
//! - no two operations (copies, zero fills, or read-only mapped chunks) targeting the same storage
//!   or staging space touch the same byte, handling both disjoint bounding intervals and modular
//!   column-slice disjointness (tensor-parallel resharding at arbitrary base offsets).
//!
//! Verified in place with Verus (zero `assume`, `admit`, `external_body`, or `unsafe`).

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_mod_multiples_vanish, lemma_small_mod};
use vstd::prelude::*;

verus! {

/// A 2D strided byte region within a linear storage or staging space: `rows` rows of `length`
/// bytes starting at `offset + r * pitch` for `0 <= r < rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strided {
    pub offset: u64,
    pub length: u64,
    pub rows: u64,
    pub pitch: u64,
}

/// One target-space write (a copy destination, a zero fill, a mapped chunk target, or a derive
/// span) within dense space index `space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetWrite {
    pub space: u32,
    pub region: Strided,
}

/// One copy operation in a transfer plan, reading `source` in `source_space` and writing `target`
/// in `target_space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanCopy {
    pub source_space: u32,
    pub source: Strided,
    pub target_space: u32,
    pub target: Strided,
}

/// One read-only mapped chunk in a transfer plan, binding `length` bytes from `source_offset` in
/// `source_space` directly as `target_offset` in `target_space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanMapping {
    pub source_space: u32,
    pub source_offset: u64,
    pub target_space: u32,
    pub target_offset: u64,
    pub length: u64,
}

/// Why a transfer plan or derivation was rejected by the verified checker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// A target rank was assigned a GPU index outside `0..num_gpus`.
    GpuOutOfRange,
    /// Two target ranks were assigned the same GPU index.
    DuplicateGpu,
    /// Round boundaries are not strictly increasing within `1..copies.len()`.
    InvalidRounds,
    /// A source space index is outside `0..source_spaces.len()`.
    SourceSpaceOutOfRange,
    /// A target space index is outside `0..target_spaces.len()`.
    TargetSpaceOutOfRange,
    /// A source strided extent is empty, has `pitch < length`, overflows `u64`, or exceeds its
    /// space bound.
    SourceOutOfBounds,
    /// A target strided extent is empty, has `pitch < length`, overflows `u64`, or exceeds its
    /// space bound.
    TargetOutOfBounds,
    /// The caller-supplied write ordering is not a valid sorted permutation of all target writes.
    InvalidWriteOrder,
    /// Two writes (copies, fills, or read-only mappings) to the same target space may touch the
    /// same byte.
    OverlappingWrite,
    /// A derivation has no target tensors or no spans.
    EmptyDerive,
    /// At least one derived target tensor has no span writing into it.
    UncoveredTarget,
}

/// Mathematical exclusive end of `s`: the byte immediately past the last byte of the last row.
pub open spec fn strided_end(s: Strided) -> int {
    (s.offset as int) + ((s.rows as int) - 1) * (s.pitch as int) + (s.length as int)
}

/// Specification predicate: `s` is non-empty, non-overlapping across its own rows, and every byte
/// of `s` lies in `[0, limit)`.
pub open spec fn strided_valid(s: Strided, limit: u64) -> bool {
    &&& s.length > 0
    &&& s.rows > 0
    &&& (s.rows > 1 ==> s.pitch >= s.length)
    &&& strided_end(s) <= limit as int
}

/// Specification predicate: row `r` of `s` contains byte address `byte`.
pub open spec fn strided_row_contains(s: Strided, r: int, byte: int) -> bool {
    0 <= r < s.rows as int
        && (s.offset as int) + r * (s.pitch as int) <= byte
        && byte < (s.offset as int) + r * (s.pitch as int) + (s.length as int)
}

/// Specification predicate: byte address `byte` is touched by at least one row of `s`.
pub open spec fn strided_contains(s: Strided, byte: int) -> bool {
    exists|r: int| #[trigger] strided_row_contains(s, r, byte)
}

/// Specification predicate: `a` and `b` share no byte address.
pub open spec fn strided_disjoint(a: Strided, b: Strided) -> bool {
    forall|byte: int| !(strided_contains(a, byte) && strided_contains(b, byte))
}

/// Contiguous single-row strided region of `length` bytes at `offset`.
pub open spec fn contiguous_spec(offset: u64, length: u64) -> Strided {
    Strided {
        offset,
        length,
        rows: 1,
        pitch: length,
    }
}

/// Specification predicate: every target GPU index is `< num_gpus` and pairwise distinct.
pub open spec fn gpus_valid(target_gpus: Seq<u32>, num_gpus: u32) -> bool {
    &&& forall|i: int| 0 <= i < target_gpus.len() ==> target_gpus[i] < num_gpus
    &&& forall|i: int, j: int|
        0 <= i < j < target_gpus.len() ==> target_gpus[i] != target_gpus[j]
}

/// Specification predicate: at least one span in `spans` targets space `t`.
pub open spec fn target_covered(spans: Seq<TargetWrite>, t: int) -> bool {
    exists|i: int| 0 <= i < spans.len() && (#[trigger] spans[i]).space as int == t
}

/// Specification predicate: round start indices are strictly increasing within `1..num_copies`.
pub open spec fn rounds_valid(rounds: Seq<u32>, num_copies: int) -> bool {
    &&& forall|i: int|
        0 <= i < rounds.len() ==> 0 < rounds[i] as int && (rounds[i] as int) < num_copies
    &&& forall|i: int, j: int| 0 <= i < j < rounds.len() ==> rounds[i] < rounds[j]
}

/// Every byte contained in a valid strided region lies inside `[s.offset, strided_end(s))` and
/// `[0, limit)`.
proof fn lemma_strided_contains_bounds(s: Strided, limit: u64, byte: int)
    requires
        strided_valid(s, limit),
        strided_contains(s, byte),
    ensures
        s.offset as int <= byte,
        byte < strided_end(s),
        0 <= byte < limit as int,
{
    let r = choose|r: int| strided_row_contains(s, r, byte);
    if s.rows == 1 {
        assert(r == 0);
        assert(r * (s.pitch as int) == 0);
    } else {
        assert(r * (s.pitch as int) >= 0) by (nonlinear_arith)
            requires
                r >= 0,
                s.pitch as int >= 0,
        ;
        assert(r * (s.pitch as int) <= ((s.rows as int) - 1) * (s.pitch as int)) by (nonlinear_arith)
            requires
                r <= (s.rows as int) - 1,
                s.pitch as int >= 0,
        ;
    }
}

/// Non-overlapping bounding boxes imply byte-level disjointness.
proof fn lemma_box_disjoint(a: Strided, b: Strided, limit: u64)
    requires
        strided_valid(a, limit),
        strided_valid(b, limit),
        strided_end(a) <= b.offset as int || strided_end(b) <= a.offset as int,
    ensures
        strided_disjoint(a, b),
{
    assert forall|byte: int| !(strided_contains(a, byte) && strided_contains(b, byte)) by {
        if strided_contains(a, byte) && strided_contains(b, byte) {
            lemma_strided_contains_bounds(a, limit, byte);
            lemma_strided_contains_bounds(b, limit, byte);
        }
    };
}

/// Symmetry of byte-level disjointness.
proof fn lemma_disjoint_sym(a: Strided, b: Strided)
    requires
        strided_disjoint(a, b),
    ensures
        strided_disjoint(b, a),
{
    assert forall|byte: int| !(strided_contains(b, byte) && strided_contains(a, byte)) by {
        assert(!(strided_contains(a, byte) && strided_contains(b, byte)));
    };
}

/// Every byte of `first` has `(byte - first.offset) % p` in `[0, first.length)` when `first`'s
/// pitch is a multiple of `p` (or `first.rows == 1`) and `first.length < p`.
proof fn lemma_rel_mod_first(first: Strided, p: int, byte: int)
    requires
        p > 0,
        first.length > 0,
        first.rows > 0,
        (first.length as int) < p,
        first.rows == 1 || (first.pitch as int) % p == 0,
        strided_contains(first, byte),
    ensures
        0 <= (byte - (first.offset as int)) % p < first.length as int,
{
    let r = choose|r: int| strided_row_contains(first, r, byte);
    let d = byte - ((first.offset as int) + r * (first.pitch as int));
    assert(0 <= d && d < first.length as int);
    let rel = byte - (first.offset as int);
    if first.rows == 1 {
        assert(r == 0);
        assert(rel == d);
        lemma_small_mod(d as nat, p as nat);
    } else {
        let qp = (first.pitch as int) / p;
        assert(first.pitch as int == qp * p) by (nonlinear_arith)
            requires
                p > 0,
                (first.pitch as int) % p == 0,
                qp == (first.pitch as int) / p,
        ;
        let k = r * qp;
        assert(rel == k * p + d) by (nonlinear_arith)
            requires
                rel == r * (first.pitch as int) + d,
                first.pitch as int == qp * p,
                k == r * qp,
        ;
        lemma_mod_multiples_vanish(k, d, p);
        lemma_small_mod(d as nat, p as nat);
    }
}

/// Every byte of `second` has `(byte - base) % p` in `[delta, delta + second.length)` where
/// `delta = (second.offset - base) % p` and `delta + second.length <= p`.
proof fn lemma_rel_mod_second(second: Strided, base: int, p: int, delta: int, byte: int)
    requires
        p > 0,
        base <= second.offset as int,
        second.length > 0,
        second.rows > 0,
        second.rows == 1 || (second.pitch as int) % p == 0,
        delta == ((second.offset as int) - base) % p,
        delta + (second.length as int) <= p,
        strided_contains(second, byte),
    ensures
        delta <= (byte - base) % p < delta + (second.length as int),
{
    let r = choose|r: int| strided_row_contains(second, r, byte);
    let d = byte - ((second.offset as int) + r * (second.pitch as int));
    assert(0 <= d && d < second.length as int);
    let diff = (second.offset as int) - base;
    let q_off = diff / p;
    assert(0 <= delta && delta < p) by (nonlinear_arith)
        requires
            p > 0,
            diff >= 0,
            delta == diff % p,
    ;
    assert(diff == q_off * p + delta) by (nonlinear_arith)
        requires
            p > 0,
            diff >= 0,
            q_off == diff / p,
            delta == diff % p,
    ;
    let rel = byte - base;
    let rem = delta + d;
    assert(0 <= rem && rem < p);
    if second.rows == 1 {
        assert(r == 0);
        assert(rel == q_off * p + rem) by (nonlinear_arith)
            requires
                rel == diff + d,
                diff == q_off * p + delta,
                rem == delta + d,
        ;
        lemma_mod_multiples_vanish(q_off, rem, p);
        lemma_small_mod(rem as nat, p as nat);
    } else {
        let qp = (second.pitch as int) / p;
        assert(second.pitch as int == qp * p) by (nonlinear_arith)
            requires
                p > 0,
                (second.pitch as int) % p == 0,
                qp == (second.pitch as int) / p,
        ;
        let k = q_off + r * qp;
        assert(rel == k * p + rem) by (nonlinear_arith)
            requires
                rel == diff + r * (second.pitch as int) + d,
                diff == q_off * p + delta,
                second.pitch as int == qp * p,
                k == q_off + r * qp,
                rem == delta + d,
        ;
        lemma_mod_multiples_vanish(k, rem, p);
        lemma_small_mod(rem as nat, p as nat);
    }
}

/// Modular column-slice disjointness at arbitrary base offsets.
proof fn lemma_rel_mod_disjoint(first: Strided, second: Strided, p: int)
    requires
        p > 0,
        first.offset <= second.offset,
        first.length > 0,
        first.rows > 0,
        second.length > 0,
        second.rows > 0,
        first.rows == 1 || (first.pitch as int) % p == 0,
        second.rows == 1 || (second.pitch as int) % p == 0,
        (first.length as int) <= ((second.offset as int) - (first.offset as int)) % p,
        ((second.offset as int) - (first.offset as int)) % p + (second.length as int) <= p,
    ensures
        strided_disjoint(first, second),
{
    let delta = ((second.offset as int) - (first.offset as int)) % p;
    assert(delta < p) by (nonlinear_arith)
        requires
            p > 0,
            (second.offset as int) - (first.offset as int) >= 0,
            delta == ((second.offset as int) - (first.offset as int)) % p,
    ;
    assert forall|byte: int| !(strided_contains(first, byte) && strided_contains(second, byte)) by {
        if strided_contains(first, byte) && strided_contains(second, byte) {
            lemma_rel_mod_first(first, p, byte);
            lemma_rel_mod_second(second, first.offset as int, p, delta, byte);
        }
    };
}

/// Checks `strided_valid(s, limit)` in exact 128-bit arithmetic and returns `strided_end(s)`.
pub fn strided_checked_end(s: Strided, limit: u64) -> (res: Option<u64>)
    ensures
        res.is_some() <==> strided_valid(s, limit),
        res.is_some() ==> res.unwrap() as int == strided_end(s),
{
    if s.length == 0 || s.rows == 0 {
        return None;
    }
    if s.rows > 1 && s.pitch < s.length {
        return None;
    }
    let rows_m1: u128 = (s.rows - 1) as u128;
    let pitch: u128 = s.pitch as u128;
    let length: u128 = s.length as u128;
    let offset: u128 = s.offset as u128;
    assert(rows_m1 * pitch <= (u64::MAX as u128) * (u64::MAX as u128)) by (nonlinear_arith)
        requires
            rows_m1 < u64::MAX as u128,
            pitch <= u64::MAX as u128,
    ;
    let span: u128 = rows_m1 * pitch;
    assert(span + length <= (u64::MAX as u128) * (u64::MAX as u128)) by (nonlinear_arith)
        requires
            rows_m1 <= (u64::MAX as u128) - 1,
            pitch <= u64::MAX as u128,
            length <= u64::MAX as u128,
            span == rows_m1 * pitch,
    ;
    let reach: u128 = span + length;
    let end: u128 = offset + reach;
    if end <= limit as u128 {
        Some(end as u64)
    } else {
        None
    }
}

/// Executable check for modular column-slice disjointness modulo `p`.
fn check_mod_disjoint(a: Strided, b: Strided, p: u64) -> (res: bool)
    requires
        p > 0,
        a.length > 0,
        a.rows > 0,
        b.length > 0,
        b.rows > 0,
    ensures
        res ==> strided_disjoint(a, b),
{
    if (a.rows > 1 && a.pitch % p != 0) || (b.rows > 1 && b.pitch % p != 0) {
        return false;
    }
    if a.offset <= b.offset {
        let delta = (b.offset - a.offset) % p;
        if a.length <= delta && b.length <= p && delta <= p - b.length {
            proof {
                lemma_rel_mod_disjoint(a, b, p as int);
            }
            return true;
        }
    } else {
        let delta = (a.offset - b.offset) % p;
        if b.length <= delta && a.length <= p && delta <= p - a.length {
            proof {
                lemma_rel_mod_disjoint(b, a, p as int);
                lemma_disjoint_sym(b, a);
            }
            return true;
        }
    }
    false
}

/// Sound executable disjointness check for two valid strided regions in the same space.
fn check_pair_disjoint(
    a: Strided,
    a_end: u64,
    b: Strided,
    b_end: u64,
    _limit: Ghost<u64>,
) -> (res: bool)
    requires
        strided_valid(a, _limit@),
        strided_valid(b, _limit@),
        a_end as int == strided_end(a),
        b_end as int == strided_end(b),
    ensures
        res ==> strided_disjoint(a, b),
{
    if a_end <= b.offset || b_end <= a.offset {
        proof {
            lemma_box_disjoint(a, b, _limit@);
        }
        return true;
    }
    if a.rows > 1 && a.pitch > 0 && check_mod_disjoint(a, b, a.pitch) {
        return true;
    }
    if b.rows > 1 && b.pitch > 0 && check_mod_disjoint(a, b, b.pitch) {
        return true;
    }
    false
}

/// Checks that every target rank's GPU index is in `0..num_gpus` and pairwise distinct.
pub fn check_gpus(target_gpus: &[u32], num_gpus: u32) -> (res: Result<(), PlanError>)
    ensures
        res.is_ok() <==> gpus_valid(target_gpus@, num_gpus),
{
    let n = target_gpus.len();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == target_gpus@.len(),
            forall|k: int| 0 <= k < i as int ==> target_gpus@[k] < num_gpus,
            forall|a: int, b: int|
                0 <= a < b < i as int ==> target_gpus@[a] != target_gpus@[b],
        decreases n - i,
    {
        if target_gpus[i] >= num_gpus {
            return Err(PlanError::GpuOutOfRange);
        }
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i,
                i < n,
                n == target_gpus@.len(),
                target_gpus@[i as int] < num_gpus,
                forall|k: int| 0 <= k < i as int ==> target_gpus@[k] < num_gpus,
                forall|a: int, b: int|
                    0 <= a < b < i as int ==> target_gpus@[a] != target_gpus@[b],
                forall|k: int| 0 <= k < j as int ==> target_gpus@[k] != target_gpus@[i as int],
            decreases i - j,
        {
            if target_gpus[j] == target_gpus[i] {
                return Err(PlanError::DuplicateGpu);
            }
            j = j + 1;
        }
        i = i + 1;
    }
    Ok(())
}

/// Checks that `rounds` holds strictly increasing boundary indices in `1..num_copies`.
pub fn check_rounds(rounds: &[u32], num_copies: usize) -> (res: Result<(), PlanError>)
    ensures
        res.is_ok() <==> rounds_valid(rounds@, num_copies as int),
{
    let n = rounds.len();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == rounds@.len(),
            forall|k: int|
                0 <= k < i as int ==> 0 < rounds@[k] as int && (rounds@[k] as int) < num_copies as int,
            forall|a: int, b: int| 0 <= a < b < i as int ==> rounds@[a] < rounds@[b],
        decreases n - i,
    {
        let start = rounds[i];
        if start == 0 || (start as usize) >= num_copies {
            return Err(PlanError::InvalidRounds);
        }
        if i > 0 && rounds[i - 1] >= start {
            return Err(PlanError::InvalidRounds);
        }
        proof {
            if i > 0 {
                let prev = (i as int) - 1;
                assert(rounds@[prev] < rounds@[i as int]);
                assert forall|a: int| 0 <= a < i as int implies rounds@[a] < rounds@[i as int] by {
                    if a < prev {
                        assert(rounds@[a] < rounds@[prev]);
                    }
                };
            }
        }
        i = i + 1;
    }
    Ok(())
}

/// Sweep-line verifier proving bounds validity and pairwise byte-disjointness for all `writes`
/// using the untrusted permutation witness `order` (verified as a bijection sorted by
/// `(space, region.offset)`).
pub fn check_writes_disjoint(
    spaces: &[u64],
    writes: &[TargetWrite],
    order: &[usize],
) -> (res: Result<(), PlanError>)
    ensures
        res.is_ok() ==> (
            (forall|i: int|
                0 <= i < writes@.len() ==> (
                    (writes@[i].space as int) < spaces@.len()
                        && strided_valid(writes@[i].region, spaces@[writes@[i].space as int])
                ))
            && (forall|i: int, j: int|
                0 <= i < writes@.len() && 0 <= j < writes@.len() && i != j
                    && writes@[i].space == writes@[j].space
                    ==> strided_disjoint(writes@[i].region, writes@[j].region))
        ),
{
    let n = writes.len();
    if order.len() != n {
        return Err(PlanError::InvalidWriteOrder);
    }

    // Step 1: verify `order` is a bijection on `0..n` and build its ghost inverse `inv`.
    let mut seen: Vec<bool> = Vec::with_capacity(n);
    let mut init: usize = 0;
    while init < n
        invariant
            init <= n,
            seen@.len() == init as int,
            forall|t: int| 0 <= t < init as int ==> !seen@[t],
        decreases n - init,
    {
        seen.push(false);
        init = init + 1;
    }

    let ghost mut inv: Map<int, int> = Map::empty();
    let mut p: usize = 0;
    while p < n
        invariant
            p <= n,
            n == writes@.len(),
            n == order@.len(),
            seen@.len() == n as int,
            forall|q: int| 0 <= q < p as int ==> (#[trigger] order@[q]) < n && seen@[order@[q] as int],
            forall|q1: int, q2: int| 0 <= q1 < q2 < p as int ==> order@[q1] != order@[q2],
            forall|idx: int|
                0 <= idx < n as int ==> (
                    #[trigger] seen@[idx] <==> (
                        inv.dom().contains(idx)
                            && 0 <= inv[idx] < p as int
                            && order@[inv[idx]] == idx
                    )
                ),
        decreases n - p,
    {
        let idx = order[p];
        if idx >= n || seen[idx] {
            return Err(PlanError::InvalidWriteOrder);
        }
        proof {
            assert forall|q: int| 0 <= q < p as int implies order@[q] != idx by {
                assert(seen@[order@[q] as int]);
            };
        }
        seen.set(idx, true);
        proof {
            inv = inv.insert(idx as int, p as int);
        }
        p = p + 1;
    }

    let mut check_idx: usize = 0;
    while check_idx < n
        invariant
            check_idx <= n,
            seen@.len() == n as int,
            forall|t: int| 0 <= t < check_idx as int ==> seen@[t],
        decreases n - check_idx,
    {
        if !seen[check_idx] {
            return Err(PlanError::InvalidWriteOrder);
        }
        check_idx = check_idx + 1;
    }

    // Step 2: sweep in `order`, verifying bounds, sorted `(space, offset)` order, and active-set
    // disjointness within each space.
    let mut active: Vec<(Strided, u64)> = Vec::new();
    let mut next_active: Vec<(Strided, u64)> = Vec::new();
    let mut step: usize = 0;
    while step < n
        invariant
            step <= n,
            n == writes@.len(),
            n == order@.len(),
            forall|q: int| 0 <= q < n as int ==> (#[trigger] order@[q]) < n,
            forall|q: int|
                0 <= q < step as int ==> (
                    (writes@[(#[trigger] order@[q]) as int].space as int) < spaces@.len()
                        && strided_valid(
                            writes@[order@[q] as int].region,
                            spaces@[writes@[order@[q] as int].space as int],
                        )
                ),
            forall|q1: int, q2: int|
                0 <= q1 < q2 < step as int ==> (
                    writes@[(#[trigger] order@[q1]) as int].space
                        < writes@[(#[trigger] order@[q2]) as int].space
                        || (writes@[order@[q1] as int].space == writes@[order@[q2] as int].space
                            && writes@[order@[q1] as int].region.offset
                                <= writes@[order@[q2] as int].region.offset)
                ),
            forall|q1: int, q2: int|
                0 <= q1 < q2 < step as int
                    && writes@[(#[trigger] order@[q1]) as int].space
                        == writes@[(#[trigger] order@[q2]) as int].space
                    ==> strided_disjoint(
                        writes@[order@[q1] as int].region,
                        writes@[order@[q2] as int].region,
                    ),
            step > 0 ==> (
                (forall|a: int|
                    0 <= a < active@.len() ==> (
                        strided_valid(
                            (#[trigger] active@[a]).0,
                            spaces@[writes@[order@[(step as int) - 1] as int].space as int],
                        )
                            && active@[a].1 as int == strided_end(active@[a].0)
                    ))
                && (forall|q: int|
                    0 <= q < step as int
                        && writes@[(#[trigger] order@[q]) as int].space
                            == writes@[order@[(step as int) - 1] as int].space
                        && strided_end(writes@[order@[q] as int].region)
                            > writes@[order@[(step as int) - 1] as int].region.offset as int
                        ==> exists|a: int|
                            0 <= a < active@.len()
                                && (#[trigger] active@[a]).0 == writes@[order@[q] as int].region)
            ),
        decreases n - step,
    {
        let w = writes[order[step]];
        if (w.space as usize) >= spaces.len() {
            return Err(PlanError::TargetSpaceOutOfRange);
        }
        let limit = spaces[w.space as usize];
        let end = match strided_checked_end(w.region, limit) {
            Some(end) => end,
            None => return Err(PlanError::TargetOutOfBounds),
        };

        let same_space = if step == 0 {
            false
        } else {
            let prev = writes[order[step - 1]];
            if w.space < prev.space {
                return Err(PlanError::InvalidWriteOrder);
            }
            if w.space == prev.space {
                if w.region.offset < prev.region.offset {
                    return Err(PlanError::InvalidWriteOrder);
                }
                true
            } else {
                false
            }
        };

        if same_space {
            next_active.clear();
            let active_len = active.len();
            let mut a: usize = 0;
            while a < active_len
                invariant
                    a <= active_len,
                    active_len == active@.len(),
                    step > 0,
                    step < n,
                    n == writes@.len(),
                    n == order@.len(),
                    order@[step as int] < n,
                    order@[(step as int) - 1] < n,
                    (w.space as int) < spaces@.len(),
                    limit == spaces@[w.space as int],
                    w == writes@[order@[step as int] as int],
                    w.space == writes@[order@[(step as int) - 1] as int].space,
                    strided_valid(w.region, limit),
                    end as int == strided_end(w.region),
                    forall|k: int|
                        0 <= k < active_len as int ==> (
                            strided_valid((#[trigger] active@[k]).0, limit)
                                && active@[k].1 as int == strided_end(active@[k].0)
                        ),
                    forall|k: int|
                        0 <= k < next_active@.len() ==> (
                            strided_valid((#[trigger] next_active@[k]).0, limit)
                                && next_active@[k].1 as int == strided_end(next_active@[k].0)
                        ),
                    forall|k: int|
                        0 <= k < a as int && (#[trigger] active@[k]).1 > w.region.offset ==> (
                            strided_disjoint(active@[k].0, w.region)
                                && exists|m: int|
                                    0 <= m < next_active@.len()
                                        && (#[trigger] next_active@[m]).0 == active@[k].0
                        ),
                decreases active_len - a,
            {
                let entry = active[a];
                if entry.1 > w.region.offset {
                    if !check_pair_disjoint(entry.0, entry.1, w.region, end, Ghost(limit)) {
                        return Err(PlanError::OverlappingWrite);
                    }
                    let ghost prev_next_inner = next_active@;
                    next_active.push(entry);
                    proof {
                        assert forall|k: int|
                            0 <= k < (a as int) + 1 && (#[trigger] active@[k]).1 > w.region.offset
                            implies (
                                strided_disjoint(active@[k].0, w.region)
                                    && exists|m: int|
                                        0 <= m < next_active@.len()
                                            && (#[trigger] next_active@[m]).0 == active@[k].0
                            ) by {
                            if k == a as int {
                                let last = (next_active@.len() - 1) as int;
                                assert(0 <= last < next_active@.len()
                                    && next_active@[last].0 == active@[k].0);
                            } else {
                                let m = choose|m: int|
                                    0 <= m < prev_next_inner.len()
                                        && (#[trigger] prev_next_inner[m]).0 == active@[k].0;
                                assert(next_active@[m] == prev_next_inner[m]);
                                assert(0 <= m < next_active@.len()
                                    && next_active@[m].0 == active@[k].0);
                            }
                        };
                    }
                }
                a = a + 1;
            }
            proof {
                let prev_w = writes@[order@[(step as int) - 1] as int];
                assert forall|q: int|
                    0 <= q < step as int && writes@[order@[q] as int].space == w.space
                    implies strided_disjoint(writes@[order@[q] as int].region, w.region) by {
                    let prev_r = writes@[order@[q] as int].region;
                    if strided_end(prev_r) <= w.region.offset as int {
                        lemma_box_disjoint(prev_r, w.region, limit);
                    } else {
                        assert(strided_end(prev_r) > prev_w.region.offset as int);
                        let k = choose|k: int| 0 <= k < active@.len() && active@[k].0 == prev_r;
                        assert(active@[k].1 as int == strided_end(prev_r));
                        assert(active@[k].1 > w.region.offset);
                        assert(strided_disjoint(active@[k].0, w.region));
                    }
                };
            }
            let ghost old_active = active@;
            let ghost prev_next = next_active@;
            next_active.push((w.region, end));
            core::mem::swap(&mut active, &mut next_active);
            proof {
                let prev_w = writes@[order@[(step as int) - 1] as int];
                assert forall|q: int|
                    0 <= q < (step as int) + 1
                        && writes@[order@[q] as int].space == w.space
                        && strided_end(writes@[order@[q] as int].region) > w.region.offset as int
                    implies exists|m: int|
                        0 <= m < active@.len()
                            && active@[m].0 == writes@[order@[q] as int].region by {
                    if q == step as int {
                        let last = (active@.len() - 1) as int;
                        assert(0 <= last < active@.len() && active@[last].0 == w.region);
                    } else {
                        let prev_r = writes@[order@[q] as int].region;
                        assert(strided_end(prev_r) > prev_w.region.offset as int);
                        let k = choose|k: int| 0 <= k < old_active.len() && old_active[k].0 == prev_r;
                        assert(old_active[k].1 as int == strided_end(prev_r));
                        assert(old_active[k].1 > w.region.offset);
                        let m = choose|m: int|
                            0 <= m < prev_next.len() && prev_next[m].0 == old_active[k].0;
                        assert(active@[m] == prev_next[m]);
                        assert(0 <= m < active@.len() && active@[m].0 == prev_r);
                    }
                };
            }
        } else {
            active = Vec::new();
            active.push((w.region, end));
            proof {
                assert(active@.len() == 1 && active@[0].0 == w.region && active@[0].1 == end);
                if step > 0 {
                    let prev_idx = (step as int) - 1;
                    assert forall|q: int|
                        0 <= q < step as int implies writes@[order@[q] as int].space < w.space by {
                        if q < prev_idx {
                            assert(
                                writes@[order@[q] as int].space
                                    <= writes@[order@[prev_idx] as int].space
                            );
                        }
                    };
                }
            }
        }

        step = step + 1;
    }

    proof {
        assert forall|i: int| 0 <= i < writes@.len() implies (
            (writes@[i].space as int) < spaces@.len()
                && strided_valid(writes@[i].region, spaces@[writes@[i].space as int])
        ) by {
            assert(seen@[i]);
            let qi = inv[i];
            assert(0 <= qi < n as int && order@[qi] == i);
        };
        assert forall|i: int, j: int|
            0 <= i < writes@.len() && 0 <= j < writes@.len() && i != j
                && writes@[i].space == writes@[j].space
            implies strided_disjoint(writes@[i].region, writes@[j].region) by {
            assert(seen@[i] && seen@[j]);
            let qi = inv[i];
            let qj = inv[j];
            assert(0 <= qi < n as int && order@[qi] == i);
            assert(0 <= qj < n as int && order@[qj] == j);
            assert(qi != qj);
            if qi < qj {
                assert(strided_disjoint(writes@[i].region, writes@[j].region));
            } else {
                assert(strided_disjoint(writes@[j].region, writes@[i].region));
                lemma_disjoint_sym(writes@[j].region, writes@[i].region);
            }
        };
    }

    Ok(())
}

/// One full transfer manifest plan presented to [`check_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferPlan<'a> {
    pub num_gpus: u32,
    pub target_gpus: &'a [u32],
    pub source_spaces: &'a [u64],
    pub target_spaces: &'a [u64],
    pub copies: &'a [PlanCopy],
    pub fills: &'a [TargetWrite],
    pub mappings: &'a [PlanMapping],
    pub rounds: &'a [u32],
    pub write_order: &'a [usize],
}

/// Verifies a full transfer manifest plan: target GPUs, copy rounds, source bounds, and
/// target-space bounds + pairwise byte-disjointness across all copies, zero fills, and read-only
/// mapped chunks.
///
/// `plan.write_order` is a permutation of `0..(copies.len() + fills.len() + mappings.len())`
/// sorting the concatenated target writes `[copies..., fills..., mappings...]` by
/// `(target_space, offset)`.
pub fn check_plan(plan: &TransferPlan<'_>) -> (res: Result<(), PlanError>)
    ensures
        res.is_ok() ==> (
            gpus_valid(plan.target_gpus@, plan.num_gpus)
            && rounds_valid(plan.rounds@, plan.copies@.len() as int)
            && (forall|i: int|
                0 <= i < plan.copies@.len() ==> (
                    (plan.copies@[i].source_space as int) < plan.source_spaces@.len()
                        && strided_valid(
                            plan.copies@[i].source,
                            plan.source_spaces@[plan.copies@[i].source_space as int],
                        )
                        && (plan.copies@[i].target_space as int) < plan.target_spaces@.len()
                        && strided_valid(
                            plan.copies@[i].target,
                            plan.target_spaces@[plan.copies@[i].target_space as int],
                        )
                ))
            && (forall|i: int|
                0 <= i < plan.fills@.len() ==> (
                    (plan.fills@[i].space as int) < plan.target_spaces@.len()
                        && strided_valid(
                            plan.fills@[i].region,
                            plan.target_spaces@[plan.fills@[i].space as int],
                        )
                ))
            && (forall|i: int|
                0 <= i < plan.mappings@.len() ==> (
                    (plan.mappings@[i].source_space as int) < plan.source_spaces@.len()
                        && strided_valid(
                            contiguous_spec(plan.mappings@[i].source_offset, plan.mappings@[i].length),
                            plan.source_spaces@[plan.mappings@[i].source_space as int],
                        )
                        && (plan.mappings@[i].target_space as int) < plan.target_spaces@.len()
                        && strided_valid(
                            contiguous_spec(plan.mappings@[i].target_offset, plan.mappings@[i].length),
                            plan.target_spaces@[plan.mappings@[i].target_space as int],
                        )
                ))
            && (forall|i: int, j: int|
                0 <= i < plan.copies@.len() && 0 <= j < plan.copies@.len() && i != j
                    && plan.copies@[i].target_space == plan.copies@[j].target_space
                    ==> strided_disjoint(plan.copies@[i].target, plan.copies@[j].target))
            && (forall|i: int, j: int|
                0 <= i < plan.copies@.len() && 0 <= j < plan.fills@.len()
                    && plan.copies@[i].target_space == plan.fills@[j].space
                    ==> strided_disjoint(plan.copies@[i].target, plan.fills@[j].region))
            && (forall|i: int, j: int|
                0 <= i < plan.copies@.len() && 0 <= j < plan.mappings@.len()
                    && plan.copies@[i].target_space == plan.mappings@[j].target_space
                    ==> strided_disjoint(
                        plan.copies@[i].target,
                        contiguous_spec(plan.mappings@[j].target_offset, plan.mappings@[j].length),
                    ))
            && (forall|i: int, j: int|
                0 <= i < plan.fills@.len() && 0 <= j < plan.mappings@.len()
                    && plan.fills@[i].space == plan.mappings@[j].target_space
                    ==> strided_disjoint(
                        plan.fills@[i].region,
                        contiguous_spec(plan.mappings@[j].target_offset, plan.mappings@[j].length),
                    ))
            && (forall|i: int, j: int|
                0 <= i < plan.fills@.len() && 0 <= j < plan.fills@.len() && i != j
                    && plan.fills@[i].space == plan.fills@[j].space
                    ==> strided_disjoint(plan.fills@[i].region, plan.fills@[j].region))
            && (forall|i: int, j: int|
                0 <= i < plan.mappings@.len() && 0 <= j < plan.mappings@.len() && i != j
                    && plan.mappings@[i].target_space == plan.mappings@[j].target_space
                    ==> strided_disjoint(
                        contiguous_spec(plan.mappings@[i].target_offset, plan.mappings@[i].length),
                        contiguous_spec(plan.mappings@[j].target_offset, plan.mappings@[j].length),
                    ))
        ),
{
    let num_gpus = plan.num_gpus;
    let target_gpus = plan.target_gpus;
    let source_spaces = plan.source_spaces;
    let target_spaces = plan.target_spaces;
    let copies = plan.copies;
    let fills = plan.fills;
    let mappings = plan.mappings;
    let rounds = plan.rounds;
    let write_order = plan.write_order;
    if let Err(err) = check_gpus(target_gpus, num_gpus) {
        return Err(err);
    }
    if let Err(err) = check_rounds(rounds, copies.len()) {
        return Err(err);
    }

    let num_copies = copies.len();
    let num_fills = fills.len();
    let num_mappings = mappings.len();
    if num_fills > usize::MAX - num_copies {
        return Err(PlanError::InvalidWriteOrder);
    }
    let cf = num_copies + num_fills;
    if num_mappings > usize::MAX - cf {
        return Err(PlanError::InvalidWriteOrder);
    }
    let total = cf + num_mappings;
    let mut writes: Vec<TargetWrite> = Vec::with_capacity(total);

    let mut i: usize = 0;
    while i < num_copies
        invariant
            i <= num_copies,
            num_copies == copies@.len(),
            writes@.len() == i as int,
            forall|k: int|
                0 <= k < i as int ==> (
                    ((#[trigger] copies@[k]).source_space as int) < source_spaces@.len()
                        && strided_valid(
                            copies@[k].source,
                            source_spaces@[copies@[k].source_space as int],
                        )
                        && writes@[k] == (TargetWrite {
                            space: copies@[k].target_space,
                            region: copies@[k].target,
                        })
                ),
        decreases num_copies - i,
    {
        let copy = copies[i];
        if (copy.source_space as usize) >= source_spaces.len() {
            return Err(PlanError::SourceSpaceOutOfRange);
        }
        if strided_checked_end(copy.source, source_spaces[copy.source_space as usize]).is_none() {
            return Err(PlanError::SourceOutOfBounds);
        }
        let ghost prev_writes = writes@;
        writes.push(TargetWrite {
            space: copy.target_space,
            region: copy.target,
        });
        proof {
            assert forall|k: int| 0 <= k < (i as int) + 1 implies (
                ((#[trigger] copies@[k]).source_space as int) < source_spaces@.len()
                    && strided_valid(
                        copies@[k].source,
                        source_spaces@[copies@[k].source_space as int],
                    )
                    && writes@[k] == (TargetWrite {
                        space: copies@[k].target_space,
                        region: copies@[k].target,
                    })
            ) by {
                if k < i as int {
                    assert(writes@[k] == prev_writes[k]);
                } else {
                    assert(copies@[k] == copy);
                    assert(writes@[k] == (TargetWrite {
                        space: copy.target_space,
                        region: copy.target,
                    }));
                }
            };
        }
        i = i + 1;
    }

    let mut f: usize = 0;
    while f < num_fills
        invariant
            f <= num_fills,
            num_copies == copies@.len(),
            num_fills == fills@.len(),
            writes@.len() == (num_copies as int) + (f as int),
            forall|k: int|
                0 <= k < num_copies as int ==> writes@[k] == (TargetWrite {
                    space: copies@[k].target_space,
                    region: copies@[k].target,
                }),
            forall|k: int|
                0 <= k < f as int ==> writes@[(num_copies as int) + k] == #[trigger] fills@[k],
        decreases num_fills - f,
    {
        writes.push(fills[f]);
        f = f + 1;
    }

    let mut m: usize = 0;
    while m < num_mappings
        invariant
            m <= num_mappings,
            num_copies == copies@.len(),
            num_fills == fills@.len(),
            num_mappings == mappings@.len(),
            writes@.len() == (num_copies as int) + (num_fills as int) + (m as int),
            forall|k: int|
                0 <= k < num_copies as int ==> writes@[k] == (TargetWrite {
                    space: copies@[k].target_space,
                    region: copies@[k].target,
                }),
            forall|k: int|
                0 <= k < num_fills as int ==> writes@[(num_copies as int) + k] == #[trigger] fills@[k],
            forall|k: int|
                0 <= k < m as int ==> (
                    ((#[trigger] mappings@[k]).source_space as int) < source_spaces@.len()
                        && strided_valid(
                            contiguous_spec(mappings@[k].source_offset, mappings@[k].length),
                            source_spaces@[mappings@[k].source_space as int],
                        )
                        && writes@[(num_copies as int) + (num_fills as int) + k] == (TargetWrite {
                            space: mappings@[k].target_space,
                            region: contiguous_spec(mappings@[k].target_offset, mappings@[k].length),
                        })
                ),
        decreases num_mappings - m,
    {
        let mapping = mappings[m];
        if (mapping.source_space as usize) >= source_spaces.len() {
            return Err(PlanError::SourceSpaceOutOfRange);
        }
        let src_region = Strided {
            offset: mapping.source_offset,
            length: mapping.length,
            rows: 1,
            pitch: mapping.length,
        };
        if strided_checked_end(src_region, source_spaces[mapping.source_space as usize]).is_none() {
            return Err(PlanError::SourceOutOfBounds);
        }
        writes.push(TargetWrite {
            space: mapping.target_space,
            region: Strided {
                offset: mapping.target_offset,
                length: mapping.length,
                rows: 1,
                pitch: mapping.length,
            },
        });
        m = m + 1;
    }

    if let Err(err) = check_writes_disjoint(target_spaces, writes.as_slice(), write_order) {
        return Err(err);
    }

    proof {
        let nc = copies@.len() as int;
        let nf = fills@.len() as int;
        let nm = mappings@.len() as int;
        assert forall|a: int| 0 <= a < nc implies (
            (copies@[a].target_space as int) < target_spaces@.len()
                && strided_valid(copies@[a].target, target_spaces@[copies@[a].target_space as int])
        ) by {
            assert(writes@[a].space == copies@[a].target_space);
            assert(writes@[a].region == copies@[a].target);
        };
        assert forall|a: int| 0 <= a < nf implies (
            (fills@[a].space as int) < target_spaces@.len()
                && strided_valid(fills@[a].region, target_spaces@[fills@[a].space as int])
        ) by {
            assert(writes@[nc + a] == fills@[a]);
        };
        assert forall|a: int| 0 <= a < nm implies (
            (mappings@[a].target_space as int) < target_spaces@.len()
                && strided_valid(
                    contiguous_spec(mappings@[a].target_offset, mappings@[a].length),
                    target_spaces@[mappings@[a].target_space as int],
                )
        ) by {
            assert(writes@[nc + nf + a].space == mappings@[a].target_space);
            assert(writes@[nc + nf + a].region
                == contiguous_spec(mappings@[a].target_offset, mappings@[a].length));
        };
        assert forall|a: int, b: int|
            0 <= a < nc && 0 <= b < nc && a != b
                && copies@[a].target_space == copies@[b].target_space
            implies strided_disjoint(copies@[a].target, copies@[b].target) by {
            assert(writes@[a].space == copies@[a].target_space);
            assert(writes@[b].space == copies@[b].target_space);
            assert(writes@[a].region == copies@[a].target);
            assert(writes@[b].region == copies@[b].target);
            assert(strided_disjoint(writes@[a].region, writes@[b].region));
        };
        assert forall|a: int, b: int|
            0 <= a < nc && 0 <= b < nf && copies@[a].target_space == fills@[b].space
            implies strided_disjoint(copies@[a].target, fills@[b].region) by {
            assert(writes@[a].space == copies@[a].target_space);
            assert(writes@[nc + b] == fills@[b]);
            assert(writes@[a].region == copies@[a].target);
            assert(a != nc + b);
            assert(strided_disjoint(writes@[a].region, writes@[nc + b].region));
        };
        assert forall|a: int, b: int|
            0 <= a < nc && 0 <= b < nm && copies@[a].target_space == mappings@[b].target_space
            implies strided_disjoint(
                copies@[a].target,
                contiguous_spec(mappings@[b].target_offset, mappings@[b].length),
            ) by {
            assert(writes@[a].space == copies@[a].target_space);
            assert(writes@[nc + nf + b].space == mappings@[b].target_space);
            assert(writes@[a].region == copies@[a].target);
            assert(writes@[nc + nf + b].region
                == contiguous_spec(mappings@[b].target_offset, mappings@[b].length));
            assert(a != nc + nf + b);
            assert(strided_disjoint(writes@[a].region, writes@[nc + nf + b].region));
        };
        assert forall|a: int, b: int|
            0 <= a < nf && 0 <= b < nm && fills@[a].space == mappings@[b].target_space
            implies strided_disjoint(
                fills@[a].region,
                contiguous_spec(mappings@[b].target_offset, mappings@[b].length),
            ) by {
            assert(writes@[nc + a] == fills@[a]);
            assert(writes@[nc + nf + b].space == mappings@[b].target_space);
            assert(writes@[nc + nf + b].region
                == contiguous_spec(mappings@[b].target_offset, mappings@[b].length));
            assert(nc + a != nc + nf + b);
            assert(strided_disjoint(writes@[nc + a].region, writes@[nc + nf + b].region));
        };
        assert forall|a: int, b: int|
            0 <= a < nf && 0 <= b < nf && a != b && fills@[a].space == fills@[b].space
            implies strided_disjoint(fills@[a].region, fills@[b].region) by {
            assert(writes@[nc + a] == fills@[a]);
            assert(writes@[nc + b] == fills@[b]);
            assert(nc + a != nc + b);
            assert(strided_disjoint(writes@[nc + a].region, writes@[nc + b].region));
        };
        assert forall|a: int, b: int|
            0 <= a < nm && 0 <= b < nm && a != b
                && mappings@[a].target_space == mappings@[b].target_space
            implies strided_disjoint(
                contiguous_spec(mappings@[a].target_offset, mappings@[a].length),
                contiguous_spec(mappings@[b].target_offset, mappings@[b].length),
            ) by {
            assert(writes@[nc + nf + a].space == mappings@[a].target_space);
            assert(writes@[nc + nf + b].space == mappings@[b].target_space);
            assert(writes@[nc + nf + a].region
                == contiguous_spec(mappings@[a].target_offset, mappings@[a].length));
            assert(writes@[nc + nf + b].region
                == contiguous_spec(mappings@[b].target_offset, mappings@[b].length));
            assert(nc + nf + a != nc + nf + b);
            assert(strided_disjoint(writes@[nc + nf + a].region, writes@[nc + nf + b].region));
        };
    }

    Ok(())
}

/// Verifies a `Request::Derive` plan before admitting any storage in the ledger: non-empty
/// targets and spans, valid rounds, every span within its target tensor's byte bound, every
/// target tensor covered by at least one span, and pairwise byte-disjoint target writes.
pub fn check_derive(
    target_bytes: &[u64],
    spans: &[TargetWrite],
    rounds: &[u32],
    order: &[usize],
) -> (res: Result<(), PlanError>)
    ensures
        res.is_ok() ==> (
            target_bytes@.len() > 0
            && spans@.len() > 0
            && rounds_valid(rounds@, spans@.len() as int)
            && (forall|i: int|
                0 <= i < spans@.len() ==> (
                    (spans@[i].space as int) < target_bytes@.len()
                        && strided_valid(spans@[i].region, target_bytes@[spans@[i].space as int])
                ))
            && (forall|t: int|
                0 <= t < target_bytes@.len() ==> #[trigger] target_covered(spans@, t))
            && (forall|i: int, j: int|
                0 <= i < spans@.len() && 0 <= j < spans@.len() && i != j
                    && spans@[i].space == spans@[j].space
                    ==> strided_disjoint(spans@[i].region, spans@[j].region))
        ),
{
    if target_bytes.is_empty() || spans.is_empty() {
        return Err(PlanError::EmptyDerive);
    }
    if let Err(err) = check_rounds(rounds, spans.len()) {
        return Err(err);
    }
    if let Err(err) = check_writes_disjoint(target_bytes, spans, order) {
        return Err(err);
    }

    let num_targets = target_bytes.len();
    let mut covered: Vec<bool> = Vec::with_capacity(num_targets);
    let mut init: usize = 0;
    while init < num_targets
        invariant
            init <= num_targets,
            covered@.len() == init as int,
            forall|t: int| 0 <= t < init as int ==> !covered@[t],
        decreases num_targets - init,
    {
        covered.push(false);
        init = init + 1;
    }

    let num_spans = spans.len();
    let mut s: usize = 0;
    while s < num_spans
        invariant
            s <= num_spans,
            num_spans == spans@.len(),
            num_targets == target_bytes@.len(),
            covered@.len() == num_targets as int,
            forall|i: int| 0 <= i < num_spans as int ==> (spans@[i].space as int) < num_targets as int,
            forall|t: int|
                0 <= t < num_targets as int && #[trigger] covered@[t] ==> target_covered(spans@, t),
        decreases num_spans - s,
    {
        let target = spans[s].space as usize;
        proof {
            assert(0 <= (s as int) < spans@.len() && spans@[s as int].space as int == target as int);
            assert(target_covered(spans@, target as int));
        }
        covered.set(target, true);
        s = s + 1;
    }

    let mut t: usize = 0;
    while t < num_targets
        invariant
            t <= num_targets,
            num_targets == target_bytes@.len(),
            covered@.len() == num_targets as int,
            forall|k: int|
                0 <= k < num_targets as int && #[trigger] covered@[k] ==> target_covered(spans@, k),
            forall|k: int| 0 <= k < t as int ==> #[trigger] covered@[k],
        decreases num_targets - t,
    {
        if !covered[t] {
            return Err(PlanError::UncoveredTarget);
        }
        t = t + 1;
    }

    proof {
        assert forall|k: int| 0 <= k < target_bytes@.len() implies #[trigger] target_covered(spans@, k) by {
            assert(covered@[k]);
        };
    }

    Ok(())
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn sort_order(writes: &[TargetWrite]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..writes.len()).collect();
        order.sort_by_key(|&i| (writes[i].space, writes[i].region.offset));
        order
    }

    fn plan_order(
        copies: &[PlanCopy],
        fills: &[TargetWrite],
        mappings: &[PlanMapping],
    ) -> Vec<usize> {
        let mut writes = Vec::with_capacity(copies.len() + fills.len() + mappings.len());
        for c in copies {
            writes.push(TargetWrite {
                space: c.target_space,
                region: c.target,
            });
        }
        writes.extend_from_slice(fills);
        for m in mappings {
            writes.push(TargetWrite {
                space: m.target_space,
                region: Strided {
                    offset: m.target_offset,
                    length: m.length,
                    rows: 1,
                    pitch: m.length,
                },
            });
        }
        sort_order(&writes)
    }

    #[test]
    fn accepts_column_sharded_strided_copies_at_unaligned_base_with_fills_and_mappings() {
        // Two 2D column shards starting at base offset 12 (not a multiple of pitch 32), plus a
        // trailing zero fill and a mapped chunk in another space.
        let copies = vec![
            PlanCopy {
                source_space: 0,
                source: Strided {
                    offset: 0,
                    length: 16,
                    rows: 4,
                    pitch: 16,
                },
                target_space: 0,
                target: Strided {
                    offset: 12,
                    length: 16,
                    rows: 4,
                    pitch: 32,
                },
            },
            PlanCopy {
                source_space: 1,
                source: Strided {
                    offset: 0,
                    length: 16,
                    rows: 4,
                    pitch: 16,
                },
                target_space: 0,
                target: Strided {
                    offset: 28,
                    length: 16,
                    rows: 4,
                    pitch: 32,
                },
            },
        ];
        let fills = vec![TargetWrite {
            space: 0,
            region: Strided {
                offset: 140,
                length: 12,
                rows: 1,
                pitch: 0,
            },
        }];
        let mappings = vec![PlanMapping {
            source_space: 0,
            source_offset: 64,
            target_space: 1,
            target_offset: 0,
            length: 64,
        }];
        let order = plan_order(&copies, &fills, &mappings);
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 4,
                target_gpus: &[0, 1],
                source_spaces: &[128, 64],
                target_spaces: &[152, 64],
                copies: &copies,
                fills: &fills,
                mappings: &mappings,
                rounds: &[1],
                write_order: &order,
            }),
            Ok(())
        );
    }

    #[test]
    fn rejects_invalid_gpus_rounds_bounds_and_overlaps() {
        let valid_copy = PlanCopy {
            source_space: 0,
            source: Strided {
                offset: 0,
                length: 16,
                rows: 2,
                pitch: 16,
            },
            target_space: 0,
            target: Strided {
                offset: 0,
                length: 16,
                rows: 2,
                pitch: 32,
            },
        };

        // Out-of-range GPU and duplicate GPU.
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[0, 2],
                source_spaces: &[64],
                target_spaces: &[64],
                copies: &[],
                fills: &[],
                mappings: &[],
                rounds: &[],
                write_order: &[],
            }),
            Err(PlanError::GpuOutOfRange)
        );
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[1, 1],
                source_spaces: &[64],
                target_spaces: &[64],
                copies: &[],
                fills: &[],
                mappings: &[],
                rounds: &[],
                write_order: &[],
            }),
            Err(PlanError::DuplicateGpu)
        );

        // Non-monotonic or out-of-range rounds.
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[0],
                source_spaces: &[64],
                target_spaces: &[64],
                copies: &[valid_copy],
                fills: &[],
                mappings: &[],
                rounds: &[1],
                write_order: &[0],
            }),
            Err(PlanError::InvalidRounds)
        );

        // Pitch shorter than row width.
        let bad_pitch = PlanCopy {
            target: Strided {
                offset: 0,
                length: 16,
                rows: 2,
                pitch: 8,
            },
            ..valid_copy
        };
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[0],
                source_spaces: &[64],
                target_spaces: &[64],
                copies: &[bad_pitch],
                fills: &[],
                mappings: &[],
                rounds: &[],
                write_order: &[0],
            }),
            Err(PlanError::TargetOutOfBounds)
        );

        // Target out of bounds.
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[0],
                source_spaces: &[64],
                target_spaces: &[47],
                copies: &[valid_copy],
                fills: &[],
                mappings: &[],
                rounds: &[],
                write_order: &[0],
            }),
            Err(PlanError::TargetOutOfBounds)
        );

        // Overlapping 2D strided column writes.
        let overlap = PlanCopy {
            target: Strided {
                offset: 12,
                length: 16,
                rows: 2,
                pitch: 32,
            },
            ..valid_copy
        };
        let copies = vec![valid_copy, overlap];
        let order = plan_order(&copies, &[], &[]);
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[0],
                source_spaces: &[64],
                target_spaces: &[64],
                copies: &copies,
                fills: &[],
                mappings: &[],
                rounds: &[],
                write_order: &order,
            }),
            Err(PlanError::OverlappingWrite)
        );

        // Copy colliding with a read-only mapped chunk.
        let mapped = vec![PlanMapping {
            source_space: 0,
            source_offset: 0,
            target_space: 0,
            target_offset: 32,
            length: 16,
        }];
        let order = plan_order(&[valid_copy], &[], &mapped);
        assert_eq!(
            check_plan(&TransferPlan {
                num_gpus: 2,
                target_gpus: &[0],
                source_spaces: &[64],
                target_spaces: &[64],
                copies: &[valid_copy],
                fills: &[],
                mappings: &mapped,
                rounds: &[],
                write_order: &order,
            }),
            Err(PlanError::OverlappingWrite)
        );
    }

    #[test]
    fn check_derive_verifies_coverage_bounds_and_disjointness() {
        let spans = vec![
            TargetWrite {
                space: 0,
                region: Strided {
                    offset: 0,
                    length: 32,
                    rows: 4,
                    pitch: 64,
                },
            },
            TargetWrite {
                space: 0,
                region: Strided {
                    offset: 32,
                    length: 32,
                    rows: 4,
                    pitch: 64,
                },
            },
            TargetWrite {
                space: 1,
                region: Strided {
                    offset: 0,
                    length: 128,
                    rows: 1,
                    pitch: 128,
                },
            },
        ];
        let order = sort_order(&spans);
        assert_eq!(check_derive(&[256, 128], &spans, &[2], &order), Ok(()));

        // Uncovered target tensor is rejected.
        assert_eq!(
            check_derive(&[256, 128, 64], &spans, &[2], &order),
            Err(PlanError::UncoveredTarget)
        );

        // Overlapping derive span is rejected.
        let bad = vec![
            spans[0],
            TargetWrite {
                space: 0,
                region: Strided {
                    offset: 16,
                    length: 32,
                    rows: 4,
                    pitch: 64,
                },
            },
        ];
        let bad_order = sort_order(&bad);
        assert_eq!(
            check_derive(&[256], &bad, &[], &bad_order),
            Err(PlanError::OverlappingWrite)
        );
    }
}
