//! Verified pure helpers, key ordering, byte-range quota arithmetic, and formatting
//! primitives for [`super::BufferPool`].
//!
//! Zero `assume`, zero `admit`, zero `external_body`, zero `unsafe`.

use core::cmp::Ordering;
use vstd::prelude::*;

use crate::key::Key;
use crate::storage::{
    BlockState, Class, GroupId, Groups, Lender, Medium, Segment, Segments, Stamps,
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
        res == *c,
{
    Class {
        units: c.units,
        host: c.host,
        tensors: c.tensors,
        encoding: c.encoding,
    }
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

/// Clones a `Vec<Key>`.
pub(crate) fn clone_vec_key(src: &Vec<Key>) -> (res: Vec<Key>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<Key> = Vec::with_capacity(src.len());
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

/// Strictly sorted `Seq<Key>`.
pub(crate) open spec fn keys_strictly_sorted(s: Seq<Key>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < s.len() ==> key_lt_spec(s[i], s[j])
}

/// Binary search on a strictly sorted slice of `Key`s.
pub(crate) fn binary_search_key(keys: &[Key], target: &Key) -> (res: Result<usize, usize>)
    requires
        keys_strictly_sorted(keys@),
    ensures
        match res {
            Ok(idx) => idx < keys@.len() && keys@[idx as int] == *target,
            Err(pos) => {
                &&& pos <= keys@.len()
                &&& forall|i: int| 0 <= i < keys@.len() ==> keys@[i] != *target
                &&& forall|i: int| 0 <= i < pos as int ==> key_lt_spec(keys@[i], *target)
                &&& forall|i: int| pos as int <= i < keys@.len() ==> key_lt_spec(*target, keys@[i])
            }
        },
{
    let mut lo: usize = 0;
    let mut hi: usize = keys.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= keys@.len(),
            keys_strictly_sorted(keys@),
            forall|i: int| 0 <= i < lo as int ==> key_lt_spec(keys@[i], *target),
            forall|i: int| hi as int <= i < keys@.len() ==> key_lt_spec(*target, keys@[i]),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        match key_cmp(&keys[mid], target) {
            Ordering::Equal => {
                return Ok(mid);
            }
            Ordering::Less => {
                proof {
                    assert(key_lt_spec(keys@[mid as int], *target));
                    assert forall|i: int| 0 <= i <= mid as int implies key_lt_spec(keys@[i], *target) by {
                        if i < mid as int {
                            assert(key_lt_spec(keys@[i], keys@[mid as int]));
                            lemma_key_cmp_total_order(keys@[i], keys@[mid as int], *target);
                        }
                    };
                }
                lo = mid + 1;
            }
            Ordering::Greater => {
                proof {
                    lemma_key_cmp_total_order(*target, keys@[mid as int], *target);
                    assert(key_lt_spec(*target, keys@[mid as int]));
                    assert forall|i: int| mid as int <= i < keys@.len() implies key_lt_spec(*target, keys@[i]) by {
                        if i > mid as int {
                            assert(key_lt_spec(keys@[mid as int], keys@[i]));
                            lemma_key_cmp_total_order(*target, keys@[mid as int], keys@[i]);
                        }
                    };
                }
                hi = mid;
            }
        }
    }
    proof {
        assert forall|i: int| 0 <= i < keys@.len() implies keys@[i] != *target by {
            if i < lo as int {
                lemma_key_cmp_total_order(keys@[i], *target, *target);
            } else {
                lemma_key_cmp_total_order(*target, keys@[i], *target);
            }
        };
    }
    Err(lo)
}

/// Inserts `key` into a strictly sorted `Vec<Key>` if not already present.
/// Returns `true` if inserted, `false` if already present.
pub(crate) fn insert_sorted_unique_key(keys: &mut Vec<Key>, key: Key) -> (inserted: bool)
    requires
        keys_strictly_sorted(old(keys)@),
    ensures
        keys_strictly_sorted(final(keys)@),
        inserted <==> !old(keys)@.contains(key),
        final(keys)@.to_set() =~= old(keys)@.to_set().insert(key),
{
    match binary_search_key(keys.as_slice(), &key) {
        Ok(idx) => {
            let _ = idx;
            proof {
                assert(old(keys)@[idx as int] == key);
                assert(old(keys)@.contains(key));
            }
            false
        }
        Err(pos) => {
            keys.insert(pos, key);
            proof {
                assert forall|i: int, j: int|
                    0 <= i < j < final(keys)@.len() implies key_lt_spec(final(keys)@[i], final(keys)@[j])
                by {
                    if j < pos as int {
                        assert(final(keys)@[i] == old(keys)@[i]);
                        assert(final(keys)@[j] == old(keys)@[j]);
                    } else if j == pos as int {
                        assert(final(keys)@[i] == old(keys)@[i]);
                        assert(final(keys)@[j] == key);
                    } else if i == pos as int {
                        assert(final(keys)@[i] == key);
                        assert(final(keys)@[j] == old(keys)@[j - 1]);
                    } else if i > pos as int {
                        assert(final(keys)@[i] == old(keys)@[i - 1]);
                        assert(final(keys)@[j] == old(keys)@[j - 1]);
                    } else {
                        assert(i < pos as int && j > pos as int);
                        assert(final(keys)@[i] == old(keys)@[i]);
                        assert(final(keys)@[j] == old(keys)@[j - 1]);
                    }
                };
                assert forall|k: Key|
                    final(keys)@.to_set().contains(k) <==> old(keys)@.to_set().insert(key).contains(k)
                by {
                    if final(keys)@.to_set().contains(k) {
                        let idx = choose|idx: int| 0 <= idx < final(keys)@.len() && final(keys)@[idx] == k;
                        if idx < pos as int {
                            assert(old(keys)@[idx] == k);
                        } else if idx == pos as int {
                            assert(k == key);
                        } else {
                            assert(old(keys)@[idx - 1] == k);
                        }
                    }
                    if old(keys)@.to_set().insert(key).contains(k) {
                        if k == key {
                            assert(final(keys)@[pos as int] == key);
                        } else {
                            let idx = choose|idx: int| 0 <= idx < old(keys)@.len() && old(keys)@[idx] == k;
                            if idx < pos as int {
                                assert(final(keys)@[idx] == k);
                            } else {
                                assert(final(keys)@[idx + 1] == k);
                            }
                        }
                    }
                };
            }
            true
        }
    }
}

/// Builds a strictly sorted deduplicated `Vec<Key>` from a slice of keys.
pub(crate) fn sort_dedup_keys(keys: &[Key]) -> (res: Vec<Key>)
    ensures
        keys_strictly_sorted(res@),
        res@.to_set() =~= keys@.to_set(),
{
    let mut out: Vec<Key> = Vec::new();
    let mut i: usize = 0;
    while i < keys.len()
        invariant
            0 <= i <= keys@.len(),
            keys_strictly_sorted(out@),
            out@.to_set() =~= keys@.subrange(0, i as int).to_set(),
        decreases keys@.len() - i,
    {
        let k = keys[i];
        let _ = insert_sorted_unique_key(&mut out, k);
        proof {
            let sub1 = keys@.subrange(0, (i + 1) as int);
            let sub0 = keys@.subrange(0, i as int);
            assert(sub1 =~= sub0.push(k));
            assert forall|x: Key|
                sub1.to_set().contains(x) <==> sub0.to_set().insert(k).contains(x)
            by {
                if sub1.to_set().contains(x) {
                    let j = choose|j: int| 0 <= j < i + 1 && #[trigger] sub1[j] == x;
                    if j == i as int {
                        assert(x == k);
                    } else {
                        assert(sub0[j] == x);
                    }
                }
                if sub0.to_set().insert(k).contains(x) {
                    if x == k {
                        assert(sub1[i as int] == k);
                    } else {
                        let j = choose|j: int| 0 <= j < i && #[trigger] sub0[j] == x;
                        assert(sub1[j] == x);
                    }
                }
            };
        }
        i = i + 1;
    }
    proof {
        assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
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

/// Checks whether a session's `Open` version window agrees with `VERSIONS` (`13`).
pub(crate) fn versions_agree(oldest: u32, newest: Option<u32>) -> (res: Result<u32, String>) {
    let hi = match newest {
        Some(0) | None => oldest,
        Some(v) => v,
    };
    if oldest > 0 && oldest <= hi && oldest <= 13 && 13 <= hi {
        return Ok(13);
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
    msg.push_str(" of the buffer pool's interface and the buffer pool 13, which share none");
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

/// Strictly sorted `(Key, usize)` sequence by `Key`.
pub(crate) open spec fn key_pairs_strictly_sorted(s: Seq<(Key, usize)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < s.len() ==> key_lt_spec(s[i].0, s[j].0)
}

/// Binary search on a strictly sorted `&[(Key, usize)]`.
pub(crate) fn binary_search_key_pair(pairs: &[(Key, usize)], target: &Key) -> (res: Result<usize, usize>)
    requires
        key_pairs_strictly_sorted(pairs@),
    ensures
        match res {
            Ok(idx) => idx < pairs@.len() && pairs@[idx as int].0 == *target,
            Err(pos) => {
                &&& pos <= pairs@.len()
                &&& forall|i: int| 0 <= i < pairs@.len() ==> pairs@[i].0 != *target
                &&& forall|i: int| 0 <= i < pos as int ==> key_lt_spec(pairs@[i].0, *target)
                &&& forall|i: int| pos as int <= i < pairs@.len() ==> key_lt_spec(*target, pairs@[i].0)
            }
        },
{
    let mut lo: usize = 0;
    let mut hi: usize = pairs.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= pairs@.len(),
            key_pairs_strictly_sorted(pairs@),
            forall|i: int| 0 <= i < lo as int ==> key_lt_spec(pairs@[i].0, *target),
            forall|i: int| hi as int <= i < pairs@.len() ==> key_lt_spec(*target, pairs@[i].0),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        match key_cmp(&pairs[mid].0, target) {
            Ordering::Equal => return Ok(mid),
            Ordering::Less => {
                proof {
                    assert(key_lt_spec(pairs@[mid as int].0, *target));
                    assert forall|i: int| 0 <= i <= mid as int implies key_lt_spec(pairs@[i].0, *target) by {
                        if i < mid as int {
                            assert(key_lt_spec(pairs@[i].0, pairs@[mid as int].0));
                            lemma_key_cmp_total_order(pairs@[i].0, pairs@[mid as int].0, *target);
                        }
                    };
                }
                lo = mid + 1;
            }
            Ordering::Greater => {
                proof {
                    lemma_key_cmp_total_order(*target, pairs@[mid as int].0, *target);
                    assert forall|i: int| mid as int <= i < pairs@.len() implies key_lt_spec(*target, pairs@[i].0) by {
                        if i > mid as int {
                            assert(key_lt_spec(pairs@[mid as int].0, pairs@[i].0));
                            lemma_key_cmp_total_order(*target, pairs@[mid as int].0, pairs@[i].0);
                        }
                    };
                }
                hi = mid;
            }
        }
    }
    proof {
        assert forall|i: int| 0 <= i < pairs@.len() implies pairs@[i].0 != *target by {
            if i < lo as int {
                lemma_key_cmp_total_order(pairs@[i].0, *target, *target);
            } else {
                lemma_key_cmp_total_order(*target, pairs@[i].0, *target);
            }
        };
    }
    Err(lo)
}

/// Inserts or updates `(key, min(existing, idx))` in a strictly sorted `Vec<(Key, usize)>`.
pub(crate) fn record_place_sorted(place: &mut Vec<(Key, usize)>, key: Key, idx: usize)
    requires
        key_pairs_strictly_sorted(old(place)@),
    ensures
        key_pairs_strictly_sorted(final(place)@),
{
    match binary_search_key_pair(place.as_slice(), &key) {
        Ok(pos) => {
            if idx < place[pos].1 {
                let ghost old_p = place@;
                place[pos] = (key, idx);
                proof {
                    assert forall|i: int, j: int| 0 <= i < j < place@.len() implies key_lt_spec(place@[i].0, place@[j].0) by {
                        assert(place@[i].0 == old_p[i].0 && place@[j].0 == old_p[j].0);
                    };
                }
            }
        }
        Err(pos) => {
            let ghost old_p = place@;
            place.insert(pos, (key, idx));
            proof {
                assert forall|i: int, j: int| 0 <= i < j < place@.len() implies key_lt_spec(place@[i].0, place@[j].0) by {
                    if j < pos as int {
                        assert(place@[i] == old_p[i] && place@[j] == old_p[j]);
                    } else if i > pos as int {
                        assert(place@[i] == old_p[i - 1] && place@[j] == old_p[j - 1]);
                    } else if j == pos as int {
                        assert(place@[i] == old_p[i] && place@[j].0 == key);
                    } else if i == pos as int {
                        assert(place@[i].0 == key && place@[j] == old_p[j - 1]);
                    } else {
                        assert(place@[i] == old_p[i] && place@[j] == old_p[j - 1]);
                        assert(i < j - 1);
                    }
                };
            }
        }
    }
}

/// Bottom-up O(N log N) double-buffered merge sort on `(Key, usize)` pairs by `(key, idx)`,
/// reusing a single scratch buffer across passes instead of allocating per merge width.
fn sort_key_pairs(mut items: Vec<(Key, usize)>) -> Vec<(Key, usize)> {
    let n = items.len();
    if n <= 1 {
        return items;
    }
    let mut scratch: Vec<(Key, usize)> = Vec::with_capacity(n);
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            width >= 1,
        decreases if n > width { n - width } else { 0 },
    {
        scratch.clear();
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                scratch@.len() == left,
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
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases (mid - a) + (right - b),
            {
                let take_b = match key_cmp(&items[a].0, &items[b].0) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => items[a].1 > items[b].1,
                };
                if take_b {
                    scratch.push(items[b]);
                    b = b + 1;
                } else {
                    scratch.push(items[a]);
                    a = a + 1;
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases mid - a,
            {
                scratch.push(items[a]);
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases right - b,
            {
                scratch.push(items[b]);
                b = b + 1;
            }
            left = right;
        }
        let tmp = items;
        items = scratch;
        scratch = tmp;
        if width > n - width {
            break;
        }
        width = width + width;
    }
    items
}

/// Turns unsorted `(Key, idx)` eviction-order entries into a strictly sorted `Vec<(Key, usize)>`
/// keeping the minimum `idx` per key, in O(N log N) time with a single scratch allocation.
pub(crate) fn sort_and_dedup_place(raw: Vec<(Key, usize)>) -> (res: Vec<(Key, usize)>)
    ensures
        key_pairs_strictly_sorted(res@),
{
    let sorted = sort_key_pairs(raw);
    let mut res: Vec<(Key, usize)> = Vec::with_capacity(sorted.len());
    let mut i: usize = 0;
    while i < sorted.len()
        invariant
            0 <= i <= sorted@.len(),
            key_pairs_strictly_sorted(res@),
        decreases sorted@.len() - i,
    {
        let key = sorted[i].0;
        let idx = sorted[i].1;
        if res.len() == 0 {
            res.push((key, idx));
        } else {
            let last = res.len() - 1;
            match key_cmp(&res[last].0, &key) {
                Ordering::Less => {
                    let ghost old_r = res@;
                    res.push((key, idx));
                    proof {
                        assert forall|a: int, b: int| 0 <= a < b < res@.len() implies key_lt_spec(res@[a].0, res@[b].0) by {
                            if b < old_r.len() {
                                assert(res@[a] == old_r[a] && res@[b] == old_r[b]);
                            } else if a < last as int {
                                assert(key_lt_spec(old_r[a].0, old_r[last as int].0));
                                lemma_key_cmp_total_order(old_r[a].0, old_r[last as int].0, key);
                            }
                        };
                    }
                }
                Ordering::Equal => {
                    if idx < res[last].1 {
                        let ghost old_r = res@;
                        res[last] = (key, idx);
                        proof {
                            assert forall|a: int, b: int| 0 <= a < b < res@.len() implies key_lt_spec(res@[a].0, res@[b].0) by {
                                assert(res@[a].0 == old_r[a].0 && res@[b].0 == old_r[b].0);
                            };
                        }
                    }
                }
                Ordering::Greater => {
                    // Unreachable when `sorted` is ordered; keeps the postcondition unconditional.
                    record_place_sorted(&mut res, key, idx);
                }
            }
        }
        i = i + 1;
    }
    res
}

/// Looks up `key`'s earliest eviction position, or `usize::MAX` if absent.
pub(crate) fn lookup_place_sorted(place: &[(Key, usize)], key: &Key) -> usize
    requires
        key_pairs_strictly_sorted(place@),
{
    match binary_search_key_pair(place, key) {
        Ok(pos) => place[pos].1,
        Err(_) => usize::MAX,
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

/// Tests membership of a `usize` (`BlockId`) in a slice.
pub(crate) fn contains_usize(slice: &[usize], value: usize) -> bool {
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

/// Bottom-up O(N log N) double-buffered merge sort on `Vec<(usize, Key)>` by `(place, key)`.
pub(crate) fn sort_place_keys(mut items: Vec<(usize, Key)>) -> Vec<(usize, Key)> {
    let n = items.len();
    if n <= 1 {
        return items;
    }
    let mut scratch: Vec<(usize, Key)> = Vec::with_capacity(n);
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            width >= 1,
        decreases if n > width { n - width } else { 0 },
    {
        scratch.clear();
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                scratch@.len() == left,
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
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases (mid - a) + (right - b),
            {
                let take_b = if items[a].0 > items[b].0 {
                    true
                } else if items[a].0 < items[b].0 {
                    false
                } else {
                    match key_cmp(&items[a].1, &items[b].1) {
                        Ordering::Greater => true,
                        Ordering::Less | Ordering::Equal => false,
                    }
                };
                if take_b {
                    scratch.push(items[b]);
                    b = b + 1;
                } else {
                    scratch.push(items[a]);
                    a = a + 1;
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases mid - a,
            {
                scratch.push(items[a]);
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases right - b,
            {
                scratch.push(items[b]);
                b = b + 1;
            }
            left = right;
        }
        let tmp = items;
        items = scratch;
        scratch = tmp;
        if width > n - width {
            break;
        }
        width = width + width;
    }
    items
}

/// Bottom-up O(N log N) double-buffered merge sort on `Vec<(usize, (Key, u8, u16, u8, Groups, Groups))>` by `(place, key)`.
pub(crate) fn sort_listing_entries(
    mut items: Vec<(usize, (Key, u8, u16, u8, Groups, Groups))>,
) -> Vec<(usize, (Key, u8, u16, u8, Groups, Groups))> {
    let n = items.len();
    if n <= 1 {
        return items;
    }
    let mut scratch: Vec<(usize, (Key, u8, u16, u8, Groups, Groups))> = Vec::with_capacity(n);
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            width >= 1,
        decreases if n > width { n - width } else { 0 },
    {
        scratch.clear();
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                scratch@.len() == left,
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
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases (mid - a) + (right - b),
            {
                let take_b = if items[a].0 > items[b].0 {
                    true
                } else if items[a].0 < items[b].0 {
                    false
                } else {
                    match key_cmp(&items[a].1.0, &items[b].1.0) {
                        Ordering::Greater => true,
                        Ordering::Less | Ordering::Equal => false,
                    }
                };
                if take_b {
                    scratch.push(items[b]);
                    b = b + 1;
                } else {
                    scratch.push(items[a]);
                    a = a + 1;
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases mid - a,
            {
                scratch.push(items[a]);
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    left <= a <= mid <= b <= right <= n,
                    scratch@.len() == left + (a - left) + (b - mid),
                decreases right - b,
            {
                scratch.push(items[b]);
                b = b + 1;
            }
            left = right;
        }
        let tmp = items;
        items = scratch;
        scratch = tmp;
        if width > n - width {
            break;
        }
        width = width + width;
    }
    items
}

/// Bottom-up O(N log N) merge sort on `Vec<(u32, u32)>` lexicographically.
pub(crate) fn sort_u32_pairs(items: &mut Vec<(u32, u32)>) {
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
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(n);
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
pub(crate) fn sort_task_keys(items: &mut Vec<((u32, u16), u64)>) {
    let n = items.len();
    let mut i: usize = 1;
    while i < n
        invariant
            items@.len() == n,
            1 <= i <= n || n == 0,
        decreases if n > i { n - i } else { 0 },
    {
        let mut j = i;
        while j > 0 && task_key_lt(items[j], items[j - 1])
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
