//! Verified pure helpers, key ordering, byte-range quota arithmetic, and formatting
//! primitives for [`super::BufferPool`].
//!
//! Zero `assume`, zero `admit`, zero `external_body`, zero `unsafe`.

use core::cmp::Ordering;
use vstd::prelude::*;

use crate::key::Key;
use crate::storage::{
    BlockState, Class, GroupId, Groups, Lender, Medium, Segment, Segments, Stamps, VERSIONS,
};

verus! {

/// Byte-wise equality on [`Key`].
pub(crate) open spec fn key_eq_spec(a: Key, b: Key) -> bool {
    a.0@ =~= b.0@
}

/// Lexicographic comparison on 32-byte keys at index `idx`.
pub(crate) open spec fn bytes32_cmp_from(a: Seq<u8>, b: Seq<u8>, idx: int) -> Ordering
    decreases 32 - idx,
{
    if idx < 0 || idx >= 32 {
        Ordering::Equal
    } else if a[idx] < b[idx] {
        Ordering::Less
    } else if a[idx] > b[idx] {
        Ordering::Greater
    } else {
        bytes32_cmp_from(a, b, idx + 1)
    }
}

/// Lexicographic ordering on [`Key`], matching `[u8; 32]::cmp`.
pub(crate) open spec fn key_cmp_spec(a: Key, b: Key) -> Ordering {
    bytes32_cmp_from(a.0@, b.0@, 0)
}

/// Strict less-than on [`Key`].
pub(crate) open spec fn key_lt_spec(a: Key, b: Key) -> bool {
    key_cmp_spec(a, b) == Ordering::Less
}

/// Proof that `bytes32_cmp_from` is reflexive.
pub(crate) proof fn lemma_bytes32_cmp_refl(a: Seq<u8>, idx: int)
    requires
        a.len() == 32,
        0 <= idx <= 32,
    ensures
        bytes32_cmp_from(a, a, idx) == Ordering::Equal,
    decreases 32 - idx,
{
    if idx < 32 {
        lemma_bytes32_cmp_refl(a, idx + 1);
    }
}

/// Proof that `bytes32_cmp_from(a, b, idx) == Equal` iff `a` and `b` agree on `[idx, 32)`.
pub(crate) proof fn lemma_bytes32_cmp_eq(a: Seq<u8>, b: Seq<u8>, idx: int)
    requires
        a.len() == 32,
        b.len() == 32,
        0 <= idx <= 32,
    ensures
        (bytes32_cmp_from(a, b, idx) == Ordering::Equal)
            <==> (forall|j: int| idx <= j < 32 ==> a[j] == b[j]),
    decreases 32 - idx,
{
    if idx < 32 {
        lemma_bytes32_cmp_eq(a, b, idx + 1);
    }
}

/// Proof that `bytes32_cmp_from` is antisymmetric.
pub(crate) proof fn lemma_bytes32_cmp_antisym(a: Seq<u8>, b: Seq<u8>, idx: int)
    requires
        a.len() == 32,
        b.len() == 32,
        0 <= idx <= 32,
    ensures
        bytes32_cmp_from(a, b, idx) == Ordering::Less
            <==> bytes32_cmp_from(b, a, idx) == Ordering::Greater,
        bytes32_cmp_from(a, b, idx) == Ordering::Equal
            <==> bytes32_cmp_from(b, a, idx) == Ordering::Equal,
    decreases 32 - idx,
{
    if idx < 32 {
        lemma_bytes32_cmp_antisym(a, b, idx + 1);
    }
}

/// Proof that `bytes32_cmp_from` is transitive for `Less`.
pub(crate) proof fn lemma_bytes32_cmp_trans(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>, idx: int)
    requires
        a.len() == 32,
        b.len() == 32,
        c.len() == 32,
        0 <= idx <= 32,
        bytes32_cmp_from(a, b, idx) == Ordering::Less,
        bytes32_cmp_from(b, c, idx) == Ordering::Less,
    ensures
        bytes32_cmp_from(a, c, idx) == Ordering::Less,
    decreases 32 - idx,
{
    if idx < 32 {
        if a[idx] == b[idx] && b[idx] == c[idx] {
            lemma_bytes32_cmp_trans(a, b, c, idx + 1);
        }
    }
}

/// Proof that `key_cmp_spec` is a strict total order compatible with `Key` equality.
pub(crate) proof fn lemma_key_cmp_total_order(a: Key, b: Key, c: Key)
    ensures
        key_cmp_spec(a, a) == Ordering::Equal,
        (key_cmp_spec(a, b) == Ordering::Equal) <==> (a == b),
        (key_cmp_spec(a, b) == Ordering::Less) <==> (key_cmp_spec(b, a) == Ordering::Greater),
        (key_cmp_spec(a, b) == Ordering::Less && key_cmp_spec(b, c) == Ordering::Less)
            ==> key_cmp_spec(a, c) == Ordering::Less,
{
    lemma_bytes32_cmp_refl(a.0@, 0);
    lemma_bytes32_cmp_eq(a.0@, b.0@, 0);
    lemma_bytes32_cmp_antisym(a.0@, b.0@, 0);
    if key_cmp_spec(a, b) == Ordering::Equal {
        assert(a.0@ =~= b.0@);
        assert(a.0 == b.0);
    }
    if key_cmp_spec(a, b) == Ordering::Less && key_cmp_spec(b, c) == Ordering::Less {
        lemma_bytes32_cmp_trans(a.0@, b.0@, c.0@, 0);
    }
}

/// Compares two 32-byte digests lexicographically.
pub(crate) fn bytes32_cmp(a: &[u8; 32], b: &[u8; 32]) -> (res: Ordering)
    ensures
        res == bytes32_cmp_from(a@, b@, 0),
        (res == Ordering::Equal) <==> (*a == *b),
{
    let mut i: usize = 0;
    while i < 32
        invariant
            0 <= i <= 32,
            bytes32_cmp_from(a@, b@, 0) == bytes32_cmp_from(a@, b@, i as int),
            forall|j: int| 0 <= j < i as int ==> a@[j] == b@[j],
        decreases 32 - i,
    {
        if a[i] < b[i] {
            return Ordering::Less;
        }
        if a[i] > b[i] {
            return Ordering::Greater;
        }
        i = i + 1;
    }
    proof {
        assert(a@ =~= b@);
        assert(*a == *b);
    }
    Ordering::Equal
}

/// Compares two [`Key`]s lexicographically.
pub(crate) fn key_cmp(a: &Key, b: &Key) -> (res: Ordering)
    ensures
        res == key_cmp_spec(*a, *b),
        (res == Ordering::Equal) <==> (*a == *b),
{
    let res = bytes32_cmp(&a.0, &b.0);
    proof {
        lemma_key_cmp_total_order(*a, *b, *b);
    }
    res
}

/// Tests whether two [`Key`]s are equal.
pub(crate) fn key_eq(a: &Key, b: &Key) -> (res: bool)
    ensures
        res <==> (*a == *b),
{
    match key_cmp(a, b) {
        Ordering::Equal => true,
        Ordering::Less | Ordering::Greater => false,
    }
}

/// Tests whether `a < b` lexicographically.
#[allow(dead_code)]
pub(crate) fn key_lt(a: &Key, b: &Key) -> (res: bool)
    ensures
        res <==> key_lt_spec(*a, *b),
{
    match key_cmp(a, b) {
        Ordering::Less => true,
        Ordering::Equal | Ordering::Greater => false,
    }
}

/// Tests equality of two 32-byte arrays.
pub(crate) fn bytes32_eq(a: &[u8; 32], b: &[u8; 32]) -> (res: bool)
    ensures
        res <==> (*a == *b),
{
    match bytes32_cmp(a, b) {
        Ordering::Equal => true,
        Ordering::Less | Ordering::Greater => false,
    }
}

/// Tests equality of two `Medium` values.
pub(crate) fn medium_eq(a: Medium, b: Medium) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (Medium::Device, Medium::Device) => true,
        (Medium::Host, Medium::Host) => true,
        (Medium::Remote, Medium::Remote) => true,
        _ => false,
    }
}

/// Tests equality of two `Segment` values.
pub(crate) fn segment_eq(a: Segment, b: Segment) -> (res: bool)
    ensures
        res <==> (a == b),
{
    a.epoch == b.epoch && a.ordinal == b.ordinal
}

/// Tests equality of two `BlockState` values.
pub(crate) fn block_state_eq(a: BlockState, b: BlockState) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (BlockState::Shared, BlockState::Shared) => true,
        (BlockState::Private, BlockState::Private) => true,
        (BlockState::Retired, BlockState::Retired) => true,
        _ => false,
    }
}

/// Numeric rank of `BlockState` matching `Ord` (`Shared < Private < Retired`).
pub(crate) open spec fn block_state_rank_spec(s: BlockState) -> int {
    match s {
        BlockState::Shared => 0,
        BlockState::Private => 1,
        BlockState::Retired => 2,
    }
}

/// Numeric rank of `BlockState`.
pub(crate) fn block_state_rank(s: BlockState) -> (res: u8)
    ensures
        res as int == block_state_rank_spec(s),
{
    match s {
        BlockState::Shared => 0,
        BlockState::Private => 1,
        BlockState::Retired => 2,
    }
}

/// Minimum of two `BlockState` values (`Shared < Private < Retired`).
pub(crate) fn block_state_min(a: BlockState, b: BlockState) -> (res: BlockState)
    ensures
        block_state_rank_spec(res) <= block_state_rank_spec(a),
        block_state_rank_spec(res) <= block_state_rank_spec(b),
        res == a || res == b,
{
    if block_state_rank(a) <= block_state_rank(b) { a } else { b }
}

/// Computes `GroupId::bit` without calling external code.
pub(crate) open spec fn group_bit_spec(group: GroupId) -> Groups {
    if group.0 < 64 {
        (1u64 << (group.0 as u64))
    } else {
        0u64
    }
}

/// Computes `GroupId::bit`.
pub(crate) fn group_bit(group: GroupId) -> (res: Groups)
    ensures
        res == group_bit_spec(group),
{
    if group.0 < 64 {
        1u64 << (group.0 as u32)
    } else {
        0u64
    }
}

/// Clones a `Class` without invoking external `Clone`.
pub(crate) fn clone_class(c: &Class) -> (res: Class)
    ensures
        res.units == c.units,
        res.host == c.host,
        res.tensors == c.tensors,
        res.encoding == c.encoding,
        res.context == c.context,
        res.pages@ == c.pages@,
{
    Class {
        units: c.units,
        host: c.host,
        tensors: c.tensors,
        encoding: c.encoding,
        context: c.context,
        pages: clone_shapes(&c.pages),
    }
}

/// A copy of a class's page shapes.
pub(crate) fn clone_shapes(pages: &Vec<(u64, u64)>) -> (res: Vec<(u64, u64)>)
    ensures
        res@ == pages@,
{
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(pages.len());
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            0 <= i <= pages@.len(),
            out@ == pages@.subrange(0, i as int),
        decreases pages@.len() - i,
    {
        out.push(pages[i]);
        proof {
            assert(out@ =~= pages@.subrange(0, i as int + 1));
        }
        i = i + 1;
    }
    proof {
        assert(pages@.subrange(0, pages@.len() as int) =~= pages@);
    }
    out
}

/// Clones a `Lender` without invoking external `Clone`.
pub(crate) fn clone_lender(l: &Lender) -> (res: Lender)
    ensures
        res.session == l.session,
        res.owner == l.owner,
        res.endpoint.is_some() == l.endpoint.is_some(),
{
    let endpoint = match &l.endpoint {
        Some(s) => Some(s.clone()),
        None => None,
    };
    Lender {
        endpoint,
        session: l.session,
        owner: l.owner,
    }
}

/// Clones a `Vec<u8>`.
pub(crate) fn clone_vec_u8(src: &Vec<u8>) -> (res: Vec<u8>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u8> = Vec::with_capacity(src.len());
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i as int,
            forall|j: int| 0 <= j < i as int ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

/// Clones a `Vec<Vec<u8>>`.
#[allow(dead_code)]
pub(crate) fn clone_vec_vec_u8(src: &Vec<Vec<u8>>) -> (res: Vec<Vec<u8>>)
    ensures
        res@.len() == src@.len(),
        forall|j: int| 0 <= j < src@.len() ==> res@[j]@ =~= src@[j]@,
{
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(src.len());
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i as int,
            forall|j: int| 0 <= j < i as int ==> out@[j]@ =~= src@[j]@,
        decreases src@.len() - i,
    {
        out.push(clone_vec_u8(&src[i]));
        i = i + 1;
    }
    out
}

/// Clones `Stamps` (`Vec<(GroupId, u64)>`).
pub(crate) fn clone_stamps(src: &Stamps) -> (res: Stamps)
    ensures
        res@ =~= src@,
{
    let mut out: Stamps = Vec::with_capacity(src.len());
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i as int,
            forall|j: int| 0 <= j < i as int ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

/// Clones `Segments` (`Vec<(Segment, u32, u32)>`).
pub(crate) fn clone_segments(src: &Segments) -> (res: Segments)
    ensures
        res@ =~= src@,
{
    let mut out: Segments = Vec::with_capacity(src.len());
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i as int,
            forall|j: int| 0 <= j < i as int ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

/// Appends decimal digits of `value` to `out`.
pub(crate) fn push_u64(out: &mut String, value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut digits: Vec<char> = Vec::new();
    let mut n = value;
    while n > 0
        decreases n,
    {
        let d = (n % 10) as u8;
        let ch = match d {
            0 => '0',
            1 => '1',
            2 => '2',
            3 => '3',
            4 => '4',
            5 => '5',
            6 => '6',
            7 => '7',
            8 => '8',
            _ => '9',
        };
        digits.push(ch);
        n = n / 10;
    }
    while digits.len() > 0
        decreases digits.len(),
    {
        if let Some(ch) = digits.pop() {
            out.push(ch);
        }
    }
}

/// Ceiling division `ceil(a / b)` for `b > 0`, without overflow.
pub(crate) open spec fn div_ceil_u64_spec(a: u64, b: u64) -> int {
    if b == 0 {
        0
    } else if a % b == 0 {
        (a / b) as int
    } else {
        (a / b) as int + 1
    }
}

/// Ceiling division `ceil(a / b)` for `b > 0`.
pub(crate) fn div_ceil_u64(a: u64, b: u64) -> (res: u64)
    requires
        b > 0,
    ensures
        res as int == div_ceil_u64_spec(a, b),
{
    let q = a / b;
    let r = a % b;
    if r == 0 {
        q
    } else {
        // Since r > 0 and b >= 2 (if b == 1 then r == 0), q <= u64::MAX / 2 < u64::MAX.
        proof {
            assert(b >= 2);
            assert(q < u64::MAX) by (nonlinear_arith)
                requires
                    b >= 2,
                    q == a / b,
                    a <= u64::MAX;
        }
        q + 1
    }
}

/// Saturating addition on `u64`.
pub(crate) fn sat_add_u64(a: u64, b: u64) -> (res: u64)
    ensures
        res as int == if a as int + b as int > u64::MAX as int { u64::MAX as int } else { a as int + b as int },
{
    if b > u64::MAX - a {
        u64::MAX
    } else {
        a + b
    }
}

/// Saturating addition on `u32`.
pub(crate) fn sat_add_u32(a: u32, b: u32) -> (res: u32)
    ensures
        res as int == if a as int + b as int > u32::MAX as int { u32::MAX as int } else { a as int + b as int },
{
    if b > u32::MAX - a {
        u32::MAX
    } else {
        a + b
    }
}

/// Checked addition on `u32`.
pub(crate) fn checked_add_u32(a: u32, b: u32) -> (res: Option<u32>)
    ensures
        match res {
            Some(v) => v as int == a as int + b as int,
            None => a as int + b as int > u32::MAX as int,
        },
{
    if b > u32::MAX - a {
        None
    } else {
        Some(a + b)
    }
}

/// Saturating subtraction on `u32`.
pub(crate) fn sat_sub_u32(a: u32, b: u32) -> (res: u32)
    ensures
        res as int == if a >= b { a as int - b as int } else { 0 },
{
    if a >= b { a - b } else { 0 }
}

/// Saturating subtraction on `usize`.
pub(crate) fn sat_sub_usize(a: usize, b: usize) -> (res: usize)
    ensures
        res as int == if a >= b { a as int - b as int } else { 0 },
{
    if a >= b { a - b } else { 0 }
}

/// End offset of a byte range `(offset, bytes)`.
pub(crate) open spec fn range_end_spec(r: (u64, u64)) -> int {
    r.0 as int + r.1 as int
}

/// Well-formedness of a sorted, disjoint, non-adjacent list of positive byte ranges `(offset, bytes)`.
pub(crate) open spec fn ranges_wf(s: Seq<(u64, u64)>) -> bool {
    &&& forall|i: int| 0 <= i < s.len() ==> {
        &&& (#[trigger] s[i]).1 > 0
        &&& range_end_spec(s[i]) <= u64::MAX as int
    }
    &&& forall|i: int, j: int|
        #![trigger s[i], s[j]]
        0 <= i < j < s.len() ==>
            range_end_spec(s[i]) < s[j].0 as int
}

/// Whether byte `b` lies in some range of `s`.
pub(crate) open spec fn ranges_contains_byte(s: Seq<(u64, u64)>, b: int) -> bool {
    exists|i: int| 0 <= i < s.len()
        && (#[trigger] s[i]).0 as int <= b < s[i].0 as int + s[i].1 as int
}

/// Set of bytes covered by `s`.
pub(crate) open spec fn ranges_byte_set(s: Seq<(u64, u64)>) -> ISet<int> {
    ISet::new(|b: int| ranges_contains_byte(s, b))
}

/// Interval `[start, start + len)` as a set of bytes.
pub(crate) open spec fn byte_interval(start: int, len: int) -> ISet<int> {
    ISet::new(|b: int| start <= b < start + len)
}

/// Proof helper 1 for [`insert_range`]: output ranges are well-formed.
proof fn lemma_insert_range_wf(
    old_r: Seq<(u64, u64)>,
    out_r: Seq<(u64, u64)>,
    offset: u64,
    bytes: u64,
    lo: int,
    hi: int,
    start: u64,
    end: u64,
)
    requires
        bytes > 0,
        offset as int + bytes as int <= u64::MAX as int,
        ranges_wf(old_r),
        0 <= lo <= hi <= old_r.len(),
        forall|k: int| 0 <= k < lo ==> range_end_spec(old_r[k]) < offset as int,
        forall|k: int| lo <= k < hi ==> old_r[k].0 as int <= offset as int + bytes as int
            && range_end_spec(old_r[k]) >= offset as int,
        hi < old_r.len() ==> old_r[hi].0 as int > offset as int + bytes as int,
        start <= offset,
        end as int >= offset as int + bytes as int,
        lo < hi ==> start == (if old_r[lo].0 < offset { old_r[lo].0 } else { offset }),
        lo < hi ==> end as int == (if range_end_spec(old_r[hi - 1]) > offset as int + bytes as int {
            range_end_spec(old_r[hi - 1])
        } else {
            offset as int + bytes as int
        }),
        lo == hi ==> start == offset && end as int == offset as int + bytes as int,
        out_r.len() == lo + 1 + (old_r.len() - hi),
        forall|k: int| 0 <= k < lo ==> out_r[k] == old_r[k],
        out_r[lo] == (start, (end - start) as u64),
        forall|k: int| hi <= k < old_r.len() ==> out_r[lo + 1 + (k - hi)] == old_r[k],
    ensures
        ranges_wf(out_r),
{
    assert forall|a: int| 0 <= a < out_r.len() implies {
        &&& (#[trigger] out_r[a]).1 > 0
        &&& range_end_spec(out_r[a]) <= u64::MAX as int
    } by {
        if a < lo {
            assert(out_r[a] == old_r[a]);
        } else if a > lo {
            let ridx = hi + (a - lo - 1);
            assert(out_r[a] == old_r[ridx]);
        }
    };
    assert forall|a: int, b: int|
        #![trigger out_r[a], out_r[b]]
        0 <= a < b < out_r.len() implies
            range_end_spec(out_r[a]) < out_r[b].0 as int
    by {
        if b < lo {
            assert(out_r[a] == old_r[a] && out_r[b] == old_r[b]);
        } else if a > lo {
            let ra = hi + (a - lo - 1);
            let rb = hi + (b - lo - 1);
            assert(out_r[a] == old_r[ra] && out_r[b] == old_r[rb]);
        } else if b == lo {
            assert(out_r[a] == old_r[a]);
            assert(range_end_spec(old_r[a]) < offset as int);
            if lo < hi {
                assert(range_end_spec(old_r[a]) < old_r[lo].0 as int);
            }
        } else if a == lo {
            let rb = hi + (b - lo - 1);
            assert(out_r[b] == old_r[rb]);
            if rb > hi {
                assert(range_end_spec(old_r[hi]) < old_r[rb].0 as int);
            }
            assert((old_r[rb].0 as int) > offset as int + bytes as int);
            if lo < hi {
                assert(range_end_spec(old_r[hi - 1]) < old_r[rb].0 as int);
            }
        } else {
            let rb = hi + (b - lo - 1);
            assert(out_r[a] == old_r[a] && out_r[b] == old_r[rb]);
            assert(a < rb);
        }
    };
}

/// Proof helper 2 for [`insert_range`]: byte-set equality.
proof fn lemma_insert_range_bytes(
    old_r: Seq<(u64, u64)>,
    out_r: Seq<(u64, u64)>,
    offset: u64,
    bytes: u64,
    lo: int,
    hi: int,
    start: u64,
    end: u64,
)
    requires
        bytes > 0,
        offset as int + bytes as int <= u64::MAX as int,
        ranges_wf(old_r),
        0 <= lo <= hi <= old_r.len(),
        forall|k: int| lo <= k < hi ==> old_r[k].0 as int <= offset as int + bytes as int
            && range_end_spec(old_r[k]) >= offset as int,
        start <= offset,
        end as int >= offset as int + bytes as int,
        lo < hi ==> start == (if old_r[lo].0 < offset { old_r[lo].0 } else { offset }),
        lo < hi ==> end as int == (if range_end_spec(old_r[hi - 1]) > offset as int + bytes as int {
            range_end_spec(old_r[hi - 1])
        } else {
            offset as int + bytes as int
        }),
        lo == hi ==> start == offset && end as int == offset as int + bytes as int,
        out_r.len() == lo + 1 + (old_r.len() - hi),
        forall|k: int| 0 <= k < lo ==> out_r[k] == old_r[k],
        out_r[lo] == (start, (end - start) as u64),
        forall|k: int| hi <= k < old_r.len() ==> out_r[lo + 1 + (k - hi)] == old_r[k],
    ensures
        ranges_byte_set(out_r) =~= ranges_byte_set(old_r).union(byte_interval(offset as int, bytes as int)),
{
    assert forall|b: int|
        ranges_byte_set(out_r).contains(b)
            <==> ranges_byte_set(old_r).union(byte_interval(offset as int, bytes as int)).contains(b)
    by {
        if ranges_byte_set(out_r).contains(b) {
            let idx = choose|idx: int| 0 <= idx < out_r.len()
                && (#[trigger] out_r[idx]).0 as int <= b < out_r[idx].0 as int + out_r[idx].1 as int;
            if idx < lo {
                assert(old_r[idx] == out_r[idx]);
            } else if idx > lo {
                let ridx = hi + (idx - lo - 1);
                assert(old_r[ridx] == out_r[idx]);
            } else {
                if offset as int <= b < offset as int + bytes as int {
                    assert(byte_interval(offset as int, bytes as int).contains(b));
                } else if b < offset as int {
                    assert(lo < hi);
                    assert(old_r[lo].0 as int <= b);
                    assert(old_r[lo].0 as int + old_r[lo].1 as int >= offset as int);
                    assert(ranges_contains_byte(old_r, b));
                } else {
                    assert(b >= offset as int + bytes as int);
                    assert(lo < hi);
                    assert(old_r[hi - 1].0 as int <= offset as int + bytes as int);
                    assert(b < old_r[hi - 1].0 as int + old_r[hi - 1].1 as int);
                    assert(ranges_contains_byte(old_r, b));
                }
            }
        }
        if ranges_byte_set(old_r).union(byte_interval(offset as int, bytes as int)).contains(b) {
            if byte_interval(offset as int, bytes as int).contains(b) {
                assert(out_r[lo].0 as int <= b < out_r[lo].0 as int + out_r[lo].1 as int);
                assert(ranges_contains_byte(out_r, b));
            } else {
                let idx = choose|idx: int| 0 <= idx < old_r.len()
                    && (#[trigger] old_r[idx]).0 as int <= b < old_r[idx].0 as int + old_r[idx].1 as int;
                if idx < lo {
                    assert(out_r[idx] == old_r[idx]);
                    assert(ranges_contains_byte(out_r, b));
                } else if idx >= hi {
                    let oidx = lo + 1 + (idx - hi);
                    assert(out_r[oidx] == old_r[idx]);
                    assert(ranges_contains_byte(out_r, b));
                } else {
                    assert(lo < hi);
                    if idx > lo {
                        assert(range_end_spec(old_r[lo]) < old_r[idx].0 as int);
                    }
                    if idx < hi - 1 {
                        assert(range_end_spec(old_r[idx]) < old_r[hi - 1].0 as int);
                    }
                    assert(out_r[lo].0 as int <= b < out_r[lo].0 as int + out_r[lo].1 as int);
                    assert(ranges_contains_byte(out_r, b));
                }
            }
        }
    };
}

/// Adds a byte range `[offset, offset + bytes)` to a sorted, non-adjacent list of free byte
/// ranges, joining neighbours.
pub(crate) fn insert_range(ranges: &mut Vec<(u64, u64)>, offset: u64, bytes: u64)
    requires
        ranges_wf(old(ranges)@),
        offset as int + bytes as int <= u64::MAX as int,
    ensures
        ranges_wf(final(ranges)@),
        ranges_byte_set(final(ranges)@) =~= ranges_byte_set(old(ranges)@).union(byte_interval(offset as int, bytes as int)),
{
    if bytes == 0 {
        proof {
            assert(byte_interval(offset as int, 0) =~= ISet::empty());
        }
        return;
    }
    let mut start = offset;
    let mut end = offset + bytes;

    // Find first index `lo` where existing range ends >= `start` (can merge or follows).
    let mut lo: usize = 0;
    while lo < ranges.len() && ranges[lo].0 + ranges[lo].1 < start
        invariant
            ranges_wf(ranges@),
            0 <= lo <= ranges@.len(),
            forall|k: int| 0 <= k < lo as int ==> range_end_spec(ranges@[k]) < start as int,
        decreases ranges@.len() - lo,
    {
        lo = lo + 1;
    }

    // Find first index `hi >= lo` where existing range starts > `end`.
    let mut hi: usize = lo;
    while hi < ranges.len() && ranges[hi].0 <= end
        invariant
            ranges_wf(ranges@),
            0 <= lo <= hi <= ranges@.len(),
            lo < ranges@.len() ==> range_end_spec(ranges@[lo as int]) >= start as int,
            forall|k: int| 0 <= k < lo as int ==> range_end_spec(ranges@[k]) < start as int,
            forall|k: int| lo as int <= k < hi as int ==>
                ranges@[k].0 as int <= end as int
                && range_end_spec(ranges@[k]) >= start as int,
        decreases ranges@.len() - hi,
    {
        proof {
            if hi > lo {
                assert(range_end_spec(ranges@[lo as int]) < ranges@[hi as int].0 as int);
            }
        }
        hi = hi + 1;
    }

    if lo < hi {
        if ranges[lo].0 < start {
            start = ranges[lo].0;
        }
        let last_end = ranges[hi - 1].0 + ranges[hi - 1].1;
        if last_end > end {
            end = last_end;
        }
    }

    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < lo
        invariant
            0 <= i <= lo <= hi <= ranges@.len(),
            out@.len() == i as int,
            forall|k: int| 0 <= k < i as int ==> out@[k] == ranges@[k],
        decreases lo - i,
    {
        out.push(ranges[i]);
        i = i + 1;
    }
    out.push((start, end - start));
    let mut j: usize = hi;
    while j < ranges.len()
        invariant
            0 <= lo <= hi <= j <= ranges@.len(),
            out@.len() == lo as int + 1 + (j as int - hi as int),
            forall|k: int| 0 <= k < lo as int ==> out@[k] == ranges@[k],
            out@[lo as int] == (start, (end - start) as u64),
            forall|k: int| hi as int <= k < j as int ==> out@[lo as int + 1 + (k - hi as int)] == ranges@[k],
        decreases ranges@.len() - j,
    {
        out.push(ranges[j]);
        j = j + 1;
    }

    proof {
        lemma_insert_range_wf(ranges@, out@, offset, bytes, lo as int, hi as int, start, end);
        lemma_insert_range_bytes(ranges@, out@, offset, bytes, lo as int, hi as int, start, end);
    }

    *ranges = out;
}

/// Proof helper 1 for [`remove_range`]: well-formedness after splitting `old_r[idx]`.
proof fn lemma_remove_range_wf(
    old_r: Seq<(u64, u64)>,
    new_r: Seq<(u64, u64)>,
    idx: int,
    offset: u64,
    bytes: u64,
)
    requires
        bytes > 0,
        offset as int + bytes as int <= u64::MAX as int,
        ranges_wf(old_r),
        0 <= idx < old_r.len(),
        old_r[idx].0 <= offset,
        old_r[idx].0 as int + old_r[idx].1 as int >= offset as int + bytes as int,
        ({
            let first = old_r[idx].0;
            let range_end = (old_r[idx].0 + old_r[idx].1) as u64;
            let end = (offset + bytes) as u64;
            let has_left = first < offset;
            let has_right = range_end > end;
            let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
            &&& new_r.len() == old_r.len() - 1 + added
            &&& forall|k: int| 0 <= k < idx ==> new_r[k] == old_r[k]
            &&& forall|k: int| idx + 1 <= k < old_r.len() ==> new_r[k - 1 + added] == old_r[k]
            &&& (has_left ==> new_r[idx] == (first, (offset - first) as u64))
            &&& (has_right ==> new_r[idx + (if has_left { 1int } else { 0int })] == (end, (range_end - end) as u64))
        }),
    ensures
        ranges_wf(new_r),
{
    let first = old_r[idx].0;
    let range_end = (old_r[idx].0 + old_r[idx].1) as u64;
    let end = (offset + bytes) as u64;
    let has_left = first < offset;
    let has_right = range_end > end;
    let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
    assert forall|a: int| 0 <= a < new_r.len() implies {
        &&& (#[trigger] new_r[a]).1 > 0
        &&& range_end_spec(new_r[a]) <= u64::MAX as int
    } by {
        if a < idx {
            assert(new_r[a] == old_r[a]);
        } else if a >= idx + added {
            assert(new_r[a] == old_r[a + 1 - added]);
        }
    };
    assert forall|a: int, b: int|
        #![trigger new_r[a], new_r[b]]
        0 <= a < b < new_r.len() implies
            range_end_spec(new_r[a]) < new_r[b].0 as int
    by {
        if b < idx {
            assert(new_r[a] == old_r[a] && new_r[b] == old_r[b]);
        } else if a >= idx + added {
            assert(new_r[a] == old_r[a + 1 - added] && new_r[b] == old_r[b + 1 - added]);
        } else if a < idx && b >= idx + added {
            assert(new_r[a] == old_r[a] && new_r[b] == old_r[b + 1 - added]);
        } else if a < idx {
            assert(new_r[a] == old_r[a]);
            assert(range_end_spec(old_r[a]) < old_r[idx].0 as int);
        } else if b >= idx + added {
            assert(new_r[b] == old_r[b + 1 - added]);
            assert(range_end_spec(old_r[idx]) < old_r[b + 1 - added].0 as int);
        } else {
            assert(has_left && has_right && a == idx && b == idx + 1);
            assert(offset < end);
        }
    };
}

/// Proof helper 2 for [`remove_range`]: byte-set difference after splitting `old_r[idx]`.
proof fn lemma_remove_range_bytes(
    old_r: Seq<(u64, u64)>,
    new_r: Seq<(u64, u64)>,
    idx: int,
    offset: u64,
    bytes: u64,
)
    requires
        bytes > 0,
        offset as int + bytes as int <= u64::MAX as int,
        ranges_wf(old_r),
        0 <= idx < old_r.len(),
        old_r[idx].0 <= offset,
        old_r[idx].0 as int + old_r[idx].1 as int >= offset as int + bytes as int,
        ({
            let first = old_r[idx].0;
            let range_end = (old_r[idx].0 + old_r[idx].1) as u64;
            let end = (offset + bytes) as u64;
            let has_left = first < offset;
            let has_right = range_end > end;
            let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
            &&& new_r.len() == old_r.len() - 1 + added
            &&& forall|k: int| 0 <= k < idx ==> new_r[k] == old_r[k]
            &&& forall|k: int| idx + 1 <= k < old_r.len() ==> new_r[k - 1 + added] == old_r[k]
            &&& (has_left ==> new_r[idx] == (first, (offset - first) as u64))
            &&& (has_right ==> new_r[idx + (if has_left { 1int } else { 0int })] == (end, (range_end - end) as u64))
        }),
    ensures
        ranges_byte_set(new_r) =~= ranges_byte_set(old_r).difference(byte_interval(offset as int, bytes as int)),
{
    let first = old_r[idx].0;
    let range_end = (old_r[idx].0 + old_r[idx].1) as u64;
    let end = (offset + bytes) as u64;
    let has_left = first < offset;
    let has_right = range_end > end;
    let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
    assert forall|b: int|
        ranges_byte_set(new_r).contains(b)
            <==> ranges_byte_set(old_r).difference(byte_interval(offset as int, bytes as int)).contains(b)
    by {
        if ranges_byte_set(new_r).contains(b) {
            let k = choose|k: int| 0 <= k < new_r.len()
                && (#[trigger] new_r[k]).0 as int <= b < range_end_spec(new_r[k]);
            if k < idx {
                assert(old_r[k] == new_r[k]);
                assert(range_end_spec(old_r[k]) < first as int);
                assert(!byte_interval(offset as int, bytes as int).contains(b));
            } else if k >= idx + added {
                let ok_idx = k + 1 - added;
                assert(old_r[ok_idx] == new_r[k]);
                assert((range_end as int) < old_r[ok_idx].0 as int);
                assert(!byte_interval(offset as int, bytes as int).contains(b));
            } else {
                assert(old_r[idx].0 as int <= b < range_end_spec(old_r[idx]));
                assert(!byte_interval(offset as int, bytes as int).contains(b));
            }
        }
        if ranges_byte_set(old_r).difference(byte_interval(offset as int, bytes as int)).contains(b) {
            let k = choose|k: int| 0 <= k < old_r.len()
                && (#[trigger] old_r[k]).0 as int <= b < old_r[k].0 as int + old_r[k].1 as int;
            if k < idx {
                assert(new_r[k] == old_r[k]);
                assert(ranges_contains_byte(new_r, b));
            } else if k > idx {
                assert(new_r[k - 1 + added] == old_r[k]);
                assert(ranges_contains_byte(new_r, b));
            } else {
                if b < offset as int {
                    assert(has_left);
                    assert(new_r[idx].0 as int <= b < new_r[idx].0 as int + new_r[idx].1 as int);
                    assert(ranges_contains_byte(new_r, b));
                } else {
                    assert(b >= end as int);
                    assert(has_right);
                    let rpos = idx + (if has_left { 1int } else { 0int });
                    assert(new_r[rpos].0 as int <= b < new_r[rpos].0 as int + new_r[rpos].1 as int);
                    assert(ranges_contains_byte(new_r, b));
                }
            }
        }
    };
}

/// Removes `[offset, offset + bytes)` from `ranges` if a single range contains it whole.
pub(crate) fn remove_range(ranges: &mut Vec<(u64, u64)>, offset: u64, bytes: u64) -> (ok: bool)
    requires
        ranges_wf(old(ranges)@),
        offset as int + bytes as int <= u64::MAX as int,
    ensures
        ranges_wf(final(ranges)@),
        ok <==> (bytes == 0 || exists|i: int| 0 <= i < old(ranges)@.len()
            && (#[trigger] old(ranges)@[i]).0 <= offset
            && old(ranges)@[i].0 as int + old(ranges)@[i].1 as int >= offset as int + bytes as int),
        !ok ==> final(ranges)@ =~= old(ranges)@,
        ok ==> ranges_byte_set(final(ranges)@) =~= ranges_byte_set(old(ranges)@).difference(byte_interval(offset as int, bytes as int)),
{
    if bytes == 0 {
        proof {
            assert(byte_interval(offset as int, 0) =~= ISet::empty());
        }
        return true;
    }
    let end = offset + bytes;
    let mut found: Option<usize> = None;
    let mut i: usize = 0;
    while i < ranges.len()
        invariant_except_break
            found.is_none(),
        invariant
            ranges_wf(ranges@),
            0 <= i <= ranges@.len(),
            forall|k: int| 0 <= k < i as int ==>
                !(ranges@[k].0 <= offset && ranges@[k].0 as int + ranges@[k].1 as int >= end as int),
        ensures
            match found {
                Some(idx) => idx < ranges@.len()
                    && ranges@[idx as int].0 <= offset
                    && ranges@[idx as int].0 as int + ranges@[idx as int].1 as int >= end as int,
                None => forall|k: int| 0 <= k < ranges@.len() ==>
                    !(ranges@[k].0 <= offset && ranges@[k].0 as int + ranges@[k].1 as int >= end as int),
            },
        decreases ranges@.len() - i,
    {
        let (first, length) = ranges[i];
        if first <= offset && first + length >= end {
            found = Some(i);
            break;
        }
        i = i + 1;
    }
    let idx = match found {
        Some(idx) => idx,
        None => return false,
    };
    let (first, length) = ranges[idx];
    let range_end = first + length;
    let old_len = ranges.len();
    let _ = old_len;
    let ghost old_r = ranges@;
    ranges.remove(idx);
    let mut insert_at = idx;
    if first < offset {
        ranges.insert(insert_at, (first, offset - first));
        proof {
            assert(insert_at < old_len);
        }
        insert_at = insert_at + 1;
    }
    if range_end > end {
        ranges.insert(insert_at, (end, range_end - end));
    }

    proof {
        let new_r = final(ranges)@;
        let has_left = first < offset;
        let has_right = range_end > end;
        let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
        assert(new_r.len() == old_r.len() - 1 + added);
        assert forall|k: int| 0 <= k < idx as int implies new_r[k] == old_r[k] by {};
        assert forall|k: int| idx as int + 1 <= k < old_r.len() implies new_r[k - 1 + added] == old_r[k] by {};
        if has_left {
            assert(new_r[idx as int] == (first, (offset - first) as u64));
        }
        if has_right {
            let rpos = idx as int + (if has_left { 1int } else { 0int });
            assert(new_r[rpos] == (end, (range_end - end) as u64));
        }
        lemma_remove_range_wf(old_r, new_r, idx as int, offset, bytes);
        lemma_remove_range_bytes(old_r, new_r, idx as int, offset, bytes);
    }

    true
}

/// Takes from `ranges` the leading units of `units` consecutive units of `unit_bytes` bytes
/// from `offset` that the free range holding `offset` holds whole.
pub(crate) fn take_units(
    ranges: &mut Vec<(u64, u64)>,
    offset: u64,
    unit_bytes: u64,
    units: u32,
) -> (taken: u32)
    requires
        ranges_wf(old(ranges)@),
    ensures
        ranges_wf(final(ranges)@),
        taken <= units,
        taken == 0 ==> final(ranges)@ =~= old(ranges)@,
        taken > 0 ==> {
            &&& unit_bytes > 0
            &&& offset as int + (taken as int) * (unit_bytes as int) <= u64::MAX as int
            &&& byte_interval(offset as int, (taken as int) * (unit_bytes as int)).subset_of(ranges_byte_set(old(ranges)@))
            &&& ranges_byte_set(final(ranges)@) =~= ranges_byte_set(old(ranges)@).difference(
                    byte_interval(offset as int, (taken as int) * (unit_bytes as int))
                )
        },
{
    if unit_bytes == 0 || units == 0 {
        return 0;
    }
    let mut holder_end: Option<u64> = None;
    let mut i: usize = 0;
    while i < ranges.len()
        invariant_except_break
            holder_end.is_none(),
        invariant
            ranges_wf(ranges@),
            0 <= i <= ranges@.len(),
        ensures
            match holder_end {
                Some(e) => i < ranges@.len()
                    && ranges@[i as int].0 <= offset
                    && ranges@[i as int].0 as int + ranges@[i as int].1 as int == e as int
                    && e > offset,
                None => true,
            },
        decreases ranges@.len() - i,
    {
        let (first, length) = ranges[i];
        if first <= offset && first + length > offset {
            holder_end = Some(first + length);
            break;
        }
        i = i + 1;
    }
    let end = match holder_end {
        Some(end) => end,
        None => return 0,
    };
    let avail = end - offset;
    let whole = avail / unit_bytes;
    let units_u64 = units as u64;
    let taken_u64 = if whole < units_u64 { whole } else { units_u64 };
    let taken = taken_u64 as u32;
    if taken == 0 {
        return 0;
    }
    proof {
        assert(taken_u64 <= whole);
        assert(whole * unit_bytes <= avail) by (nonlinear_arith)
            requires
                unit_bytes > 0,
                whole == avail / unit_bytes;
        assert(taken_u64 * unit_bytes <= whole * unit_bytes) by (nonlinear_arith)
            requires
                taken_u64 <= whole,
                unit_bytes > 0;
        assert(offset as int + (taken_u64 as int) * (unit_bytes as int) <= end as int);
    }
    let bytes = taken_u64 * unit_bytes;
    let ghost old_r = ranges@;
    let removed = remove_range(ranges, offset, bytes);
    let _ = removed;
    proof {
        assert(ranges_wf(old_r));
        assert(old_r[i as int].0 <= offset && old_r[i as int].0 as int + old_r[i as int].1 as int >= offset as int + bytes as int);
        assert(removed);
        assert forall|b: int|
            byte_interval(offset as int, bytes as int).contains(b)
                implies ranges_byte_set(old_r).contains(b)
        by {
            assert(old_r[i as int].0 as int <= b < old_r[i as int].0 as int + old_r[i as int].1 as int);
        };
    }
    taken
}

/// Takes up to `max_units` whole units of `unit_bytes` bytes from the high end of `ranges`,
/// returning `(taken_units, taken_ranges)` where each returned range is an exact `(offset, bytes)`
/// interval removed from `ranges` (highest first so LIFO return restores the lowest frontier first).
pub(crate) fn take_quota_from_high(
    ranges: &mut Vec<(u64, u64)>,
    unit_bytes: u64,
    max_units: u32,
) -> (res: (u32, Vec<(u64, u64)>))
    requires
        ranges_wf(old(ranges)@),
    ensures
        ranges_wf(final(ranges)@),
        res.0 <= max_units,
        ranges_byte_set(final(ranges)@).subset_of(ranges_byte_set(old(ranges)@)),
        res.0 > 0 ==> unit_bytes > 0,
        forall|k: int| 0 <= k < res.1@.len() ==>
            res.1@[k].0 as int + res.1@[k].1 as int <= u64::MAX as int,
{
    let mut out: Vec<(u64, u64)> = Vec::new();
    if unit_bytes == 0 || max_units == 0 {
        return (0, out);
    }
    let mut taken: u32 = 0;
    while taken < max_units
        invariant
            unit_bytes > 0,
            ranges_wf(ranges@),
            taken <= max_units,
            ranges_byte_set(ranges@).subset_of(ranges_byte_set(old(ranges)@)),
            forall|k: int| 0 <= k < out@.len() ==>
                out@[k].0 as int + out@[k].1 as int <= u64::MAX as int,
        decreases max_units - taken,
    {
        let mut found: Option<usize> = None;
        let mut idx = ranges.len();
        while idx > 0
            invariant_except_break
                found.is_none(),
            invariant
                0 <= idx <= ranges@.len(),
                ranges_wf(ranges@),
            ensures
                match found {
                    Some(p) => p < ranges@.len() && ranges@[p as int].1 >= unit_bytes,
                    None => true,
                },
            decreases idx,
        {
            idx = idx - 1;
            if ranges[idx].1 >= unit_bytes {
                found = Some(idx);
                break;
            }
        }
        let p = match found {
            Some(p) => p,
            None => break,
        };
        let (start, len) = ranges[p];
        let avail = len / unit_bytes;
        let rem = (max_units - taken) as u64;
        let chunk_u64 = if avail < rem { avail } else { rem };
        let chunk_u32 = chunk_u64 as u32;
        proof {
            assert(avail >= 1) by (nonlinear_arith)
                requires
                    len >= unit_bytes,
                    unit_bytes > 0,
                    avail == len / unit_bytes;
            assert(chunk_u64 >= 1 && chunk_u64 <= avail && chunk_u64 <= rem);
            assert(chunk_u64 * unit_bytes <= len && chunk_u64 * unit_bytes > 0) by (nonlinear_arith)
                requires
                    unit_bytes > 0,
                    avail == len / unit_bytes,
                    1 <= chunk_u64 <= avail;
            assert(start as int + len as int <= u64::MAX as int);
        }
        let chunk_bytes = chunk_u64 * unit_bytes;
        let take_off = start + (len - chunk_bytes);
        proof {
            assert(take_off as int + chunk_bytes as int == start as int + len as int);
        }
        let ok = remove_range(ranges, take_off, chunk_bytes);
        if !ok {
            break;
        }
        out.push((take_off, chunk_bytes));
        taken = taken + chunk_u32;
    }
    (taken, out)
}

/// Checks whether a session's `Open` version window shares a version with [`VERSIONS`], the
/// window of the buffer pool's interface this build speaks; returns the newest version both
/// speak, or the refusal naming both windows.
pub(crate) fn versions_agree(oldest: u32, newest: Option<u32>) -> (res: Result<u32, String>) {
    let hi = match newest {
        Some(0) | None => oldest,
        Some(v) => v,
    };
    let (pool_oldest, pool_newest) = (VERSIONS.oldest(), VERSIONS.newest());
    if oldest > 0 && oldest <= hi && oldest <= pool_newest && pool_oldest <= hi {
        return Ok(if hi < pool_newest { hi } else { pool_newest });
    }
    let mut msg = "the engine speaks versions ".to_owned();
    push_u64(&mut msg, oldest as u64);
    if oldest != hi || oldest == 0 || oldest > hi {
        msg.push_str(" to ");
        let shown = match newest {
            Some(v) => v,
            None => 0,
        };
        if oldest > 0 && oldest <= hi {
            push_u64(&mut msg, hi as u64);
        } else {
            push_u64(&mut msg, shown as u64);
        }
    }
    msg.push_str(" of the buffer pool's interface and the buffer pool ");
    push_u64(&mut msg, pool_oldest as u64);
    if pool_oldest != pool_newest {
        msg.push_str(" to ");
        push_u64(&mut msg, pool_newest as u64);
    }
    msg.push_str(", which share none");
    Err(msg)
}

/// Amortized O(1) FIFO queue with `&self` read access (for serialization and snapshots).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Queue<T> {
    slots: Vec<Option<T>>,
    head: usize,
}

impl<T> Queue<T> {
    /// Structural invariant: slots before `head` are `None`; slots at or after `head` are `Some`.
    pub(crate) closed spec fn wf(&self) -> bool {
        &&& self.head <= self.slots@.len()
        &&& forall|i: int| 0 <= i < self.head ==> self.slots@[i].is_none()
        &&& forall|i: int| self.head <= i < self.slots@.len() ==> self.slots@[i].is_some()
    }

    /// Logical sequence of queued elements in FIFO order.
    pub(crate) closed spec fn view(&self) -> Seq<T> {
        if self.head <= self.slots@.len() {
            Seq::new(
                (self.slots@.len() - self.head) as nat,
                |i: int| self.slots@[self.head as int + i].unwrap(),
            )
        } else {
            Seq::empty()
        }
    }

    /// Creates an empty queue.
    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view() =~= Seq::empty(),
    {
        Self {
            slots: Vec::new(),
            head: 0,
        }
    }

    /// Number of queued elements.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.view().len(),
    {
        self.slots.len() - self.head
    }

    /// Whether the queue is empty.
    pub(crate) fn is_empty(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.view().len() == 0,
    {
        self.head == self.slots.len()
    }

    /// Borrows the active tail slice of `Option<T>` slots (every element is `Some` when `wf`).
    pub(crate) fn active_slice(&self) -> (res: &[Option<T>])
        requires
            self.wf(),
        ensures
            res@.len() == self.view().len(),
            forall|i: int| 0 <= i < res@.len() ==> (#[trigger] res@[i]).is_some()
                && res@[i].unwrap() == self.view()[i],
    {
        let full = self.slots.as_slice();
        vstd::slice::slice_subrange(full, self.head, full.len())
    }

    /// Pushes `value` onto the back in O(1).
    pub(crate) fn push_back(&mut self, value: T)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() =~= old(self).view().push(value),
    {
        self.slots.push(Some(value));
        proof {
            let old_v = old(self).view();
            let new_v = final(self).view();
            assert(new_v.len() == old_v.len() + 1);
            assert forall|i: int| 0 <= i < new_v.len() implies new_v[i] == old_v.push(value)[i] by {
                if i < old_v.len() {
                    assert(final(self).slots@[final(self).head as int + i]
                        == old(self).slots@[old(self).head as int + i]);
                } else {
                    assert(final(self).slots@[final(self).head as int + i] == Some(value));
                }
            };
        }
    }

    /// Pops the oldest element from the front in amortized O(1).
    pub(crate) fn pop_front(&mut self) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).view().len() == 0 ==> res.is_none() && final(self).view() =~= Seq::empty(),
            old(self).view().len() > 0 ==> res == Some(old(self).view()[0])
                && final(self).view() =~= old(self).view().subrange(1, old(self).view().len() as int),
    {
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            return None;
        }
        let idx = self.head;
        let taken = self.slots[idx].take();
        self.head = idx + 1;
        let ghost post_seq = old(self).view().subrange(1, old(self).view().len() as int);
        proof {
            assert(taken == Some(old(self).view()[0]));
            assert(self.wf());
            assert(self.view() =~= post_seq);
        }
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            proof {
                assert(self.wf());
                assert(self.view() =~= post_seq);
            }
        } else if self.head >= 64 && self.head >= self.slots.len() - self.head {
            let remaining = self.slots.len() - self.head;
            let mut compacted: Vec<Option<T>> = Vec::with_capacity(remaining);
            let mut i = self.head;
            let ghost n = self.slots@.len();
            while i < self.slots.len()
                invariant
                    self.head <= i <= n,
                    self.slots@.len() == n,
                    compacted@.len() == i - self.head,
                    post_seq.len() == n - self.head,
                    forall|j: int| i <= j < n ==> (#[trigger] self.slots@[j]).is_some()
                        && self.slots@[j].unwrap() == post_seq[j - self.head],
                    forall|k: int| 0 <= k < compacted@.len() ==> (#[trigger] compacted@[k]).is_some()
                        && compacted@[k].unwrap() == post_seq[k],
                decreases n - i,
            {
                let ghost elem = self.slots@[i as int];
                let v = self.slots[i].take();
                compacted.push(v);
                proof {
                    assert(v == elem);
                    assert(v.is_some() && v.unwrap() == post_seq[i - self.head]);
                    assert forall|k: int| 0 <= k < compacted@.len() implies
                        (#[trigger] compacted@[k]).is_some() && compacted@[k].unwrap() == post_seq[k]
                    by {
                        if k == compacted@.len() - 1 {
                            assert(compacted@[k] == v);
                        }
                    };
                }
                i = i + 1;
            }
            self.slots = compacted;
            self.head = 0;
            proof {
                assert forall|k: int| 0 <= k < self.slots@.len() implies (#[trigger] self.slots@[k]).is_some() by {};
                assert(self.wf());
                assert(self.view() =~= post_seq);
            }
        }
        taken
    }

    /// Clears the queue.
    #[allow(dead_code)]
    pub(crate) fn clear(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() =~= Seq::empty(),
    {
        self.slots.clear();
        self.head = 0;
    }
}

/// Lexicographic comparison on UTF-8 byte slices.
pub(crate) fn bytes_cmp(a: &[u8], b: &[u8]) -> Ordering {
    let min_len = if a.len() < b.len() { a.len() } else { b.len() };
    let mut i: usize = 0;
    while i < min_len
        invariant
            0 <= i <= min_len,
            min_len <= a@.len(),
            min_len <= b@.len(),
        decreases min_len - i,
    {
        if a[i] < b[i] {
            return Ordering::Less;
        }
        if a[i] > b[i] {
            return Ordering::Greater;
        }
        i = i + 1;
    }
    if a.len() < b.len() {
        Ordering::Less
    } else if a.len() > b.len() {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Lexicographic comparison on `&str`.
pub(crate) fn str_cmp(a: &str, b: &str) -> Ordering {
    bytes_cmp(a.as_bytes(), b.as_bytes())
}

/// Equality test on `&str`.
pub(crate) fn str_eq(a: &str, b: &str) -> bool {
    match str_cmp(a, b) {
        Ordering::Equal => true,
        Ordering::Less | Ordering::Greater => false,
    }
}

/// Whether the bytes `a[a_from..a_to]` equal `b[b_from..b_to]`.
fn bytes_range_eq(
    a: &[u8],
    a_from: usize,
    a_to: usize,
    b: &[u8],
    b_from: usize,
    b_to: usize,
) -> bool
    requires
        a_from <= a_to <= a@.len(),
        b_from <= b_to <= b@.len(),
{
    if a_to - a_from != b_to - b_from {
        return false;
    }
    let mut i: usize = 0;
    while i < a_to - a_from
        invariant
            a_from <= a_to <= a@.len(),
            b_from <= b_to <= b@.len(),
            a_to - a_from == b_to - b_from,
            0 <= i <= a_to - a_from,
        decreases a_to - a_from - i,
    {
        if a[a_from + i] != b[b_from + i] {
            return false;
        }
        i = i + 1;
    }
    true
}

/// The end of the entry of a comma-separated list `s` that starts at `from`: the index of the
/// next comma at or after `from`, or the list's length.
fn entry_end(s: &[u8], from: usize) -> (end: usize)
    requires
        from <= s@.len(),
    ensures
        from <= end <= s@.len(),
{
    let mut end = from;
    while end < s.len() && s[end] != b','
        invariant
            from <= end <= s@.len(),
        decreases s@.len() - end,
    {
        end = end + 1;
    }
    end
}

/// Whether two device memories share a device. A device memory is named by the devices its
/// group's ranks address, as a comma-separated list of `host/device` entries (the engine's
/// worker group); two memories of different parallel configurations over the same GPUs (a TP4
/// group and a TP2 group on two of its four GPUs) have different names and share devices.
/// Empty entries name no device.
pub(crate) fn devices_meet(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        let i_end = entry_end(a, i);
        if i_end > i {
            let mut k: usize = 0;
            while k < b.len()
                invariant
                    0 <= k <= b@.len(),
                    i < i_end <= a@.len(),
                decreases b@.len() - k,
            {
                let k_end = entry_end(b, k);
                if k_end > k && bytes_range_eq(a, i, i_end, b, k, k_end) {
                    return true;
                }
                // Past the entry and its comma; the last entry ends the list.
                k = if k_end < b.len() { k_end + 1 } else { k_end };
            }
        }
        i = if i_end < a.len() { i_end + 1 } else { i_end };
    }
    false
}

/// Equality test on memory descriptor `(name, Option<part>)`.
pub(crate) fn memory_desc_eq(a: &(String, Option<u32>), b: &(String, Option<u32>)) -> bool {
    str_eq(a.0.as_str(), b.0.as_str()) && a.1 == b.1
}

/// Lexicographic comparison on memory descriptor `(name, Option<part>)`.
pub(crate) fn memory_desc_lt(a: &(String, Option<u32>), b: &(String, Option<u32>)) -> bool {
    match str_cmp(a.0.as_str(), b.0.as_str()) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match (a.1, b.1) {
            (None, Some(_)) => true,
            (Some(x), Some(y)) => x < y,
            _ => false,
        },
    }
}

/// Tests membership of a `u8` in a slice.
pub(crate) fn contains_u8(slice: &[u8], value: u8) -> bool {
    let mut i: usize = 0;
    while i < slice.len()
        invariant
            0 <= i <= slice@.len(),
        decreases slice@.len() - i,
    {
        if slice[i] == value {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Clones a `Vec<usize>`.
pub(crate) fn clone_vec_usize(src: &Vec<usize>) -> (res: Vec<usize>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<usize> = Vec::with_capacity(src.len());
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i as int,
            forall|j: int| 0 <= j < i as int ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

/// Bottom-up O(N log N) merge sort on `Vec<Key>` in ascending key order.
#[allow(dead_code)]
pub(crate) fn sort_keys_vec(items: &mut Vec<Key>) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            width >= 1,
        decreases if n > width { n - width } else { 0 },
    {
        let mut out: Vec<Key> = Vec::with_capacity(n);
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                out@.len() == left,
                0 <= left <= n,
                width >= 1,
            decreases n - left,
        {
            let mid = if width < n - left { left + width } else { n };
            let right = if width < n - mid { mid + width } else { n };
            let mut a = left;
            let mut b = mid;
            while a < mid && b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                decreases (mid - a) + (right - b),
            {
                match key_cmp(&items[a], &items[b]) {
                    Ordering::Greater => {
                        out.push(items[b]);
                        b = b + 1;
                    }
                    Ordering::Less | Ordering::Equal => {
                        out.push(items[a]);
                        a = a + 1;
                    }
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                decreases mid - a,
            {
                out.push(items[a]);
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                decreases right - b,
            {
                out.push(items[b]);
                b = b + 1;
            }
            left = right;
        }
        *items = out;
        if width > n - width {
            break;
        }
        width = width + width;
    }
}

/// Bottom-up O(N log N) merge sort on `Vec<(u32, u32)>` lexicographically.
/// Spec helper: whether `p` occurs in `s`.
#[cfg(verus_keep_ghost)]
pub(crate) open spec fn pair_in_seq(s: Seq<(u32, u32)>, p: (u32, u32)) -> bool {
    exists|j: int| 0 <= j < s.len() && s[j] == p
}

pub(crate) fn sort_u32_pairs(items: &mut Vec<(u32, u32)>)
    ensures
        final(items)@.len() == old(items)@.len(),
        forall|k: int| 0 <= k < final(items)@.len() ==> pair_in_seq(old(items)@, #[trigger] final(items)@[k]),
{
    let n = items.len();
    if n <= 1 {
        proof {
            assert forall|k: int| 0 <= k < items@.len() implies pair_in_seq(old(items)@, #[trigger] items@[k]) by {
                assert(old(items)@[k] == items@[k]);
            };
        }
        return;
    }
    proof {
        assert forall|k: int| 0 <= k < items@.len() implies pair_in_seq(old(items)@, #[trigger] items@[k]) by {
            assert(old(items)@[k] == items@[k]);
        };
    }
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            n == old(items)@.len(),
            width >= 1,
            forall|k: int| 0 <= k < items@.len() ==> pair_in_seq(old(items)@, #[trigger] items@[k]),
        decreases if n > width { n - width } else { 0 },
    {
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(n);
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                n == old(items)@.len(),
                out@.len() == left,
                0 <= left <= n,
                width >= 1,
                forall|k: int| 0 <= k < items@.len() ==> pair_in_seq(old(items)@, #[trigger] items@[k]),
                forall|k: int| 0 <= k < out@.len() ==> pair_in_seq(old(items)@, #[trigger] out@[k]),
            decreases n - left,
        {
            let mid = if width < n - left { left + width } else { n };
            let right = if width < n - mid { mid + width } else { n };
            let mut a = left;
            let mut b = mid;
            while a < mid && b < right
                invariant
                    items@.len() == n,
                    n == old(items)@.len(),
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                    forall|k: int| 0 <= k < items@.len() ==> pair_in_seq(old(items)@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < out@.len() ==> pair_in_seq(old(items)@, #[trigger] out@[k]),
                decreases (mid - a) + (right - b),
            {
                let x = items[a];
                let y = items[b];
                if x.0 > y.0 || (x.0 == y.0 && x.1 > y.1) {
                    out.push(y);
                    b = b + 1;
                } else {
                    out.push(x);
                    a = a + 1;
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    n == old(items)@.len(),
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                    forall|k: int| 0 <= k < items@.len() ==> pair_in_seq(old(items)@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < out@.len() ==> pair_in_seq(old(items)@, #[trigger] out@[k]),
                decreases mid - a,
            {
                out.push(items[a]);
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    n == old(items)@.len(),
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                    forall|k: int| 0 <= k < items@.len() ==> pair_in_seq(old(items)@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < out@.len() ==> pair_in_seq(old(items)@, #[trigger] out@[k]),
                decreases right - b,
            {
                out.push(items[b]);
                b = b + 1;
            }
            left = right;
        }
        *items = out;
        if width > n - width {
            break;
        }
        width = width + width;
    }
}

/// Bottom-up O(N log N) merge sort on `Vec<(u64, u64)>` lexicographically.
pub(crate) fn sort_u64_pairs(items: &mut Vec<(u64, u64)>) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            width >= 1,
        decreases if n > width { n - width } else { 0 },
    {
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(n);
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                out@.len() == left,
                0 <= left <= n,
                width >= 1,
            decreases n - left,
        {
            let mid = if width < n - left { left + width } else { n };
            let right = if width < n - mid { mid + width } else { n };
            let mut a = left;
            let mut b = mid;
            while a < mid && b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                decreases (mid - a) + (right - b),
            {
                let x = items[a];
                let y = items[b];
                if x.0 > y.0 || (x.0 == y.0 && x.1 > y.1) {
                    out.push(y);
                    b = b + 1;
                } else {
                    out.push(x);
                    a = a + 1;
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                decreases mid - a,
            {
                out.push(items[a]);
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                decreases right - b,
            {
                out.push(items[b]);
                b = b + 1;
            }
            left = right;
        }
        *items = out;
        if width > n - width {
            break;
        }
        width = width + width;
    }
}

/// Comparison on task keys `((ClientId, u16), u64)`.
pub(crate) fn task_key_lt(a: ((u32, u16), u64), b: ((u32, u16), u64)) -> bool {
    if a.0.0 != b.0.0 {
        a.0.0 < b.0.0
    } else if a.0.1 != b.0.1 {
        a.0.1 < b.0.1
    } else {
        a.1 < b.1
    }
}

/// Comparison on `(u64, ((u32, u16), u64))` (`(deadline, task)`).
pub(crate) fn deadline_task_lt(a: (u64, ((u32, u16), u64)), b: (u64, ((u32, u16), u64))) -> bool {
    if a.0 != b.0 {
        a.0 < b.0
    } else {
        task_key_lt(a.1, b.1)
    }
}

/// Insertion sort on `Vec<((u32, u16), u64)>` (tasks of one closing session).
pub(crate) fn sort_task_keys(items: &mut Vec<((u32, u16), u64)>)
    ensures
        final(items)@.len() == old(items)@.len(),
        forall|x: ((u32, u16), u64)| old(items)@.contains(x) <==> final(items)@.contains(x),
{
    let n = items.len();
    let mut i: usize = 1;
    while i < n
        invariant
            items@.len() == n,
            1 <= i <= n || n == 0,
            forall|x: ((u32, u16), u64)| old(items)@.contains(x) <==> items@.contains(x),
        decreases if n > i { n - i } else { 0 },
    {
        let mut j = i;
        while j > 0 && task_key_lt(items[j], items[j - 1])
            invariant
                items@.len() == n,
                0 <= j <= i < n,
                forall|x: ((u32, u16), u64)| old(items)@.contains(x) <==> items@.contains(x),
            decreases j,
        {
            let ghost pre = items@;
            let tmp = items[j - 1];
            let cur = items[j];
            items[j - 1] = cur;
            items[j] = tmp;
            proof {
                assert forall|x: ((u32, u16), u64)| pre.contains(x) <==> items@.contains(x) by {
                    if pre.contains(x) {
                        let k = choose|k: int| 0 <= k < pre.len() && pre[k] == x;
                        if k == j - 1 {
                            assert(items@[j as int] == x);
                        } else if k == j as int {
                            assert(items@[j - 1] == x);
                        } else {
                            assert(items@[k] == x);
                        }
                    }
                    if items@.contains(x) {
                        let k = choose|k: int| 0 <= k < items@.len() && items@[k] == x;
                        if k == j - 1 {
                            assert(pre[j as int] == x);
                        } else if k == j as int {
                            assert(pre[j - 1] == x);
                        } else {
                            assert(pre[k] == x);
                        }
                    }
                };
            }
            j = j - 1;
        }
        i = i + 1;
    }
}

/// Insertion sort on `Vec<(u64, ((u32, u16), u64))>` (`(deadline, task)`).
pub(crate) fn sort_deadline_tasks(items: &mut Vec<(u64, ((u32, u16), u64))>) {
    let n = items.len();
    let mut i: usize = 1;
    while i < n
        invariant
            items@.len() == n,
            1 <= i <= n || n == 0,
        decreases if n > i { n - i } else { 0 },
    {
        let mut j = i;
        while j > 0 && deadline_task_lt(items[j], items[j - 1])
            invariant
                items@.len() == n,
                0 <= j <= i < n,
            decreases j,
        {
            let tmp = items[j - 1];
            let cur = items[j];
            items[j - 1] = cur;
            items[j] = tmp;
            j = j - 1;
        }
        i = i + 1;
    }
}

/// Reverses a vector in O(n) using native verified `pop`/`push`.
pub(crate) fn vec_reverse<T>(v: &mut Vec<T>)
    ensures
        final(v)@.len() == old(v)@.len(),
        forall|i: int| 0 <= i < final(v)@.len() ==>
            final(v)@[i] == old(v)@[old(v)@.len() - 1 - i],
{
    let mut out: Vec<T> = Vec::with_capacity(v.len());
    while v.len() > 0
        invariant
            out@.len() + v@.len() == old(v)@.len(),
            forall|i: int| 0 <= i < v@.len() ==> v@[i] == old(v)@[i],
            forall|i: int| 0 <= i < out@.len() ==> out@[i] == old(v)@[old(v)@.len() - 1 - i],
        decreases v@.len(),
    {
        if let Some(x) = v.pop() {
            out.push(x);
        }
    }
    *v = out;
}

/// Verified overflow-checked multiplication for `u64`.
pub(crate) fn checked_mul_u64(a: u64, b: u64) -> (res: Option<u64>)
    ensures
        match res {
            Some(p) => p as int == (a as int) * (b as int),
            None => (a as int) * (b as int) > u64::MAX as int,
        },
{
    if b == 0 {
        Some(0)
    } else if a <= u64::MAX / b {
        proof {
            assert((a as int) * (b as int) <= u64::MAX as int) by (nonlinear_arith)
                requires
                    b > 0,
                    a <= u64::MAX / b;
        }
        Some(a * b)
    } else {
        proof {
            assert((a as int) * (b as int) > u64::MAX as int) by (nonlinear_arith)
                requires
                    b > 0,
                    a > u64::MAX / b;
        }
        None
    }
}

/// Verified saturating multiplication for `u64`.
pub(crate) fn sat_mul_u64(a: u64, b: u64) -> (res: u64)
    ensures
        (a as int) * (b as int) <= u64::MAX as int ==> res as int == (a as int) * (b as int),
        (a as int) * (b as int) > u64::MAX as int ==> res == u64::MAX,
{
    match checked_mul_u64(a, b) {
        Some(p) => p,
        None => u64::MAX,
    }
}

} // verus!
