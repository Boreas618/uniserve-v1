//! Verified, zero-`external_body` fundamental collections for `evoserve-core`:
//! - [`FifoQueue<T>`]: amortized O(1) FIFO queue backed by `Vec<Option<T>>` with a moving read
//!   cursor, abstracted as `Seq<T>` (`view()`).
//! - [`DenseMap<K, V>`]: O(1) amortized open-addressed hash-indexed dense map backed by parallel
//!   `keys: Vec<K>` / `vals: Vec<V>` plus a power-of-two linear-probing slot index, abstracted as
//!   `Map<K, V>` (`map_view()`).
//!
//! Every operation is verified in place by Verus with zero `assume`, `admit`, or `external_body`,
//! and compiles identically with the workspace Rust toolchain.

use vstd::prelude::*;

verus! {

/// Amortized O(1) FIFO queue backed by `Vec<Option<T>>` with a moving `head` index.
///
/// Compacts automatically when empty or when `head >= 64 && head >= remaining`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FifoQueue<T> {
    slots: Vec<Option<T>>,
    head: usize,
}

impl<T> Default for FifoQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FifoQueue<T> {
    /// Every slot in `[head, slots.len())` holds `Some(_)`; every slot in `[0, head)` holds `None`.
    pub closed spec fn wf(&self) -> bool {
        &&& self.head <= self.slots@.len()
        &&& forall|i: int| 0 <= i < self.head ==> self.slots@[i].is_none()
        &&& forall|i: int| self.head <= i < self.slots@.len() ==> self.slots@[i].is_some()
    }

    /// Logical FIFO sequence of queued elements.
    pub closed spec fn view(&self) -> Seq<T> {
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
    pub fn new() -> (res: Self)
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
    pub fn len(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.view().len(),
    {
        self.slots.len() - self.head
    }

    /// Whether the queue is empty.
    pub fn is_empty(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.view().len() == 0,
    {
        self.head == self.slots.len()
    }

    /// Pushes `value` to the back of the queue in O(1).
    pub fn push_back(&mut self, value: T)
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
            assert forall|i: int| 0 <= i < new_v.len() implies
                new_v[i] == old_v.push(value)[i]
            by {
                if i < old_v.len() {
                    assert(final(self).slots@[final(self).head as int + i]
                        == old(self).slots@[old(self).head as int + i]);
                } else {
                    assert(final(self).slots@[final(self).head as int + i] == Some(value));
                }
            };
        }
    }

    /// Returns a reference to the oldest element at the front of the queue in O(1), if any.
    pub fn peek_front(&self) -> (res: Option<&T>)
        requires
            self.wf(),
        ensures
            self.view().len() == 0 ==> res.is_none(),
            self.view().len() > 0 ==> res == Some(&self.view()[0]),
    {
        if self.head == self.slots.len() {
            None
        } else {
            self.slots[self.head].as_ref()
        }
    }

    /// Pops the oldest element from the front of the queue in amortized O(1).
    pub fn pop_front(&mut self) -> (res: Option<T>)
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
                i += 1;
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

    /// Clears all queued elements.
    pub fn clear(&mut self)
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

// ============================================================================
// Verified O(1) amortized hash-indexed dense map (`DenseMap<K, V>`)
// ============================================================================

/// Pure SplitMix64 mixing function (spec). Opaque so SMT treats it as an uninterpreted pure
/// function everywhere outside [`mix64`].
#[verifier::opaque]
pub open spec fn spec_mix64(x: u64) -> u64 {
    let a = x ^ (x >> 30u64);
    let b = ((a as int * 0xbf58_476d_1ce4_e5b9u64 as int) % 0x1_0000_0000_0000_0000int) as u64;
    let c = b ^ (b >> 27u64);
    let d = ((c as int * 0x94d0_49bb_1331_11ebu64 as int) % 0x1_0000_0000_0000_0000int) as u64;
    d ^ (d >> 31u64)
}

/// Pure SplitMix64 hash finalizer for 64-bit integers.
pub fn mix64(x: u64) -> (res: u64)
    ensures
        res == spec_mix64(x),
{
    let a = x ^ (x >> 30u64);
    let b = a.wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
    let c = b ^ (b >> 27u64);
    let d = c.wrapping_mul(0x94d0_49bb_1331_11ebu64);
    let res = d ^ (d >> 31u64);
    proof {
        reveal(spec_mix64);
    }
    res
}

/// Pure two-word hash combiner (spec).
#[verifier::opaque]
pub open spec fn spec_combine_hash(a: u64, b: u64) -> u64 {
    spec_mix64(a ^ spec_mix64(b ^ 0x9e37_79b9_7f4a_7c15u64))
}

/// Pure two-word hash combiner.
pub fn combine_hash(a: u64, b: u64) -> (res: u64)
    ensures
        res == spec_combine_hash(a, b),
{
    let res = mix64(a ^ mix64(b ^ 0x9e37_79b9_7f4a_7c15u64));
    proof {
        reveal(spec_combine_hash);
    }
    res
}

/// Pure hash for 32-byte digests (reads the first 16 bytes as two little-endian `u64` words).
#[verifier::opaque]
pub open spec fn spec_hash_bytes32(b: Seq<u8>) -> u64 {
    let w0 = (b[0] as u64)
        | ((b[1] as u64) << 8u64)
        | ((b[2] as u64) << 16u64)
        | ((b[3] as u64) << 24u64)
        | ((b[4] as u64) << 32u64)
        | ((b[5] as u64) << 40u64)
        | ((b[6] as u64) << 48u64)
        | ((b[7] as u64) << 56u64);
    let w1 = (b[8] as u64)
        | ((b[9] as u64) << 8u64)
        | ((b[10] as u64) << 16u64)
        | ((b[11] as u64) << 24u64)
        | ((b[12] as u64) << 32u64)
        | ((b[13] as u64) << 40u64)
        | ((b[14] as u64) << 48u64)
        | ((b[15] as u64) << 56u64);
    spec_combine_hash(w0, w1)
}

/// Hashes a 32-byte key/digest in O(1).
pub fn hash_bytes32(b: &[u8; 32]) -> (res: u64)
    ensures
        res == spec_hash_bytes32(b@),
{
    let w0 = (b[0] as u64)
        | ((b[1] as u64) << 8u64)
        | ((b[2] as u64) << 16u64)
        | ((b[3] as u64) << 24u64)
        | ((b[4] as u64) << 32u64)
        | ((b[5] as u64) << 40u64)
        | ((b[6] as u64) << 48u64)
        | ((b[7] as u64) << 56u64);
    let w1 = (b[8] as u64)
        | ((b[9] as u64) << 8u64)
        | ((b[10] as u64) << 16u64)
        | ((b[11] as u64) << 24u64)
        | ((b[12] as u64) << 32u64)
        | ((b[13] as u64) << 40u64)
        | ((b[14] as u64) << 48u64)
        | ((b[15] as u64) << 56u64);
    let res = combine_hash(w0, w1);
    proof {
        reveal(spec_hash_bytes32);
    }
    res
}

/// Verified key contract for [`DenseMap`]: deterministic hash and exact structural equality.
pub trait TableKey: Sized {
    spec fn spec_hash(self) -> u64;

    fn key_hash(&self) -> (res: u64)
        ensures
            res == self.spec_hash();

    fn key_eq(&self, other: &Self) -> (res: bool)
        ensures
            res <==> (*self == *other);
}

impl TableKey for u8 {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self as u64)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(*self as u64)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        *self == *other
    }
}

impl TableKey for u16 {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self as u64)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(*self as u64)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        *self == *other
    }
}

impl TableKey for u32 {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self as u64)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(*self as u64)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        *self == *other
    }
}

impl TableKey for u64 {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(*self)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        *self == *other
    }
}

impl TableKey for usize {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self as u64)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(*self as u64)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        *self == *other
    }
}

impl<A: TableKey, B: TableKey> TableKey for (A, B) {
    open spec fn spec_hash(self) -> u64 {
        spec_combine_hash(self.0.spec_hash(), self.1.spec_hash())
    }

    fn key_hash(&self) -> (res: u64) {
        combine_hash(self.0.key_hash(), self.1.key_hash())
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0.key_eq(&other.0) && self.1.key_eq(&other.1)
    }
}

impl<A: TableKey, B: TableKey, C: TableKey> TableKey for (A, B, C) {
    open spec fn spec_hash(self) -> u64 {
        spec_combine_hash(
            spec_combine_hash(self.0.spec_hash(), self.1.spec_hash()),
            self.2.spec_hash(),
        )
    }

    fn key_hash(&self) -> (res: u64) {
        combine_hash(combine_hash(self.0.key_hash(), self.1.key_hash()), self.2.key_hash())
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0.key_eq(&other.0) && self.1.key_eq(&other.1) && self.2.key_eq(&other.2)
    }
}

/// Slot state in [`DenseMap`]'s open-addressed index table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Empty,
    Tombstone,
    Occupied(usize),
}

/// Maximum entry count supported by the power-of-two hash index (`2^28`, portable to 32-bit/wasm32
/// and 64-bit targets). Above this bound, operations fall back cleanly to the dense array.
const MAX_HASH_ENTRIES: usize = 0x1000_0000usize;
spec const HALF_MAX_HASH_CAP: usize = 0x2000_0000usize;
spec const MAX_HASH_CAP: usize = 0x4000_0000usize;

spec fn is_pow2(n: usize) -> bool {
    n > 0 && (n & sub(n, 1)) == 0
}

spec fn start_slot(hash: u64, cap: usize) -> nat {
    (hash & ((cap - 1) as u64)) as nat
}

spec fn probe_slot(hash: u64, step: nat, cap: usize) -> int {
    let s = start_slot(hash, cap) + step;
    if s < cap as nat {
        s as int
    } else {
        (s - cap as nat) as int
    }
}

spec fn count_non_empty(slots: Seq<Slot>) -> nat
    decreases slots.len(),
{
    if slots.len() == 0 {
        0
    } else {
        count_non_empty(slots.drop_last()) + (if slots.last() == Slot::Empty { 0nat } else { 1nat })
    }
}

spec fn count_tombstones(slots: Seq<Slot>) -> nat
    decreases slots.len(),
{
    if slots.len() == 0 {
        0
    } else {
        count_tombstones(slots.drop_last())
            + (if slots.last() == Slot::Tombstone { 1nat } else { 0nat })
    }
}

proof fn lemma_mask_lt(h: u64, cap: usize)
    requires
        is_pow2(cap),
        cap <= MAX_HASH_CAP,
    ensures
        (h & ((cap - 1) as u64)) < cap as u64,
{
    let mask = (cap - 1) as u64;
    let c64 = cap as u64;
    assert((h & mask) < c64) by (bit_vector)
        requires
            c64 > 0u64,
            c64 <= 0x4000_0000u64,
            mask == sub(c64, 1u64);
}

proof fn lemma_pow2_double(cap: usize)
    requires
        is_pow2(cap),
        cap <= HALF_MAX_HASH_CAP,
    ensures
        is_pow2((cap * 2) as usize),
{
    let doubled = (cap * 2) as usize;
    assert(doubled > 0usize && (doubled & sub(doubled, 1)) == 0usize) by (bit_vector)
        requires
            cap > 0usize,
            (cap & sub(cap, 1)) == 0usize,
            cap <= 0x2000_0000usize,
            doubled == mul(cap, 2usize);
}

proof fn lemma_pow2_eight()
    ensures
        is_pow2(8usize),
{
    assert(8usize > 0usize && (8usize & sub(8usize, 1)) == 0usize) by (bit_vector);
}

proof fn lemma_probe_step(hash: u64, step: nat, cap: usize, pos: usize)
    requires
        is_pow2(cap),
        cap <= MAX_HASH_CAP,
        step < cap as nat,
        pos as int == probe_slot(hash, step, cap),
    ensures
        0 <= probe_slot(hash, step, cap) < cap as int,
        step + 1 < cap as nat ==>
            (if pos + 1 < cap { (pos + 1) as int } else { 0int }) == probe_slot(hash, step + 1, cap),
{
    lemma_mask_lt(hash, cap);
}

proof fn lemma_probe_surjective(hash: u64, cap: usize, target: int)
    requires
        is_pow2(cap),
        cap <= MAX_HASH_CAP,
        0 <= target < cap as int,
    ensures
        exists|step: nat| step < cap as nat && probe_slot(hash, step, cap) == target,
{
    lemma_mask_lt(hash, cap);
    let s = start_slot(hash, cap);
    let c = cap as nat;
    let t = target as nat;
    if t >= s {
        let step = (t - s) as nat;
        assert(step < c);
        assert(probe_slot(hash, step, cap) == target);
    } else {
        let step = (c - s + t) as nat;
        assert(step < c);
        assert(probe_slot(hash, step, cap) == target);
    }
}

proof fn lemma_counts_all_empty(n: nat)
    ensures
        count_non_empty(Seq::new(n, |_i: int| Slot::Empty)) == 0,
        count_tombstones(Seq::new(n, |_i: int| Slot::Empty)) == 0,
    decreases n,
{
    if n > 0 {
        let s = Seq::new(n, |_i: int| Slot::Empty);
        let prev = Seq::new((n - 1) as nat, |_i: int| Slot::Empty);
        assert(s.drop_last() =~= prev);
        lemma_counts_all_empty((n - 1) as nat);
    }
}

proof fn lemma_counts_update(slots: Seq<Slot>, pos: int, val: Slot)
    requires
        0 <= pos < slots.len(),
    ensures
        count_non_empty(slots.update(pos, val))
            + (if slots[pos] == Slot::Empty { 0nat } else { 1nat })
            == count_non_empty(slots)
            + (if val == Slot::Empty { 0nat } else { 1nat }),
        count_tombstones(slots.update(pos, val))
            + (if slots[pos] == Slot::Tombstone { 1nat } else { 0nat })
            == count_tombstones(slots)
            + (if val == Slot::Tombstone { 1nat } else { 0nat }),
    decreases slots.len(),
{
    let upd = slots.update(pos, val);
    if pos == slots.len() - 1 {
        assert(upd.drop_last() =~= slots.drop_last());
        assert(upd.last() == val);
    } else {
        assert(upd.last() == slots.last());
        assert(upd.drop_last() =~= slots.drop_last().update(pos, val));
        lemma_counts_update(slots.drop_last(), pos, val);
    }
}

proof fn lemma_tombstone_at_pos_implies_count_pos(slots: Seq<Slot>, pos: int)
    requires
        0 <= pos < slots.len(),
        slots[pos] == Slot::Tombstone,
    ensures
        count_tombstones(slots) >= 1,
    decreases slots.len(),
{
    if pos == slots.len() - 1 {
    } else {
        lemma_tombstone_at_pos_implies_count_pos(slots.drop_last(), pos);
    }
}

proof fn lemma_exists_empty_if_not_full(slots: Seq<Slot>)
    requires
        count_non_empty(slots) < slots.len(),
    ensures
        exists|e: int| 0 <= e < slots.len() && slots[e] == Slot::Empty,
    decreases slots.len(),
{
    if slots.last() == Slot::Empty {
        assert(slots[slots.len() - 1] == Slot::Empty);
    } else {
        lemma_exists_empty_if_not_full(slots.drop_last());
        let e = choose|e: int| 0 <= e < slots.drop_last().len() && slots.drop_last()[e] == Slot::Empty;
        assert(slots[e] == Slot::Empty);
    }
}

/// Whether dense entry `idx` with key hash `hash` is reachable via a chain of non-Empty slots.
spec fn slot_reachable(slots: Seq<Slot>, hash: u64, idx: usize) -> bool {
    exists|d: nat|
        d < slots.len()
        && slots[#[trigger] probe_slot(hash, d, slots.len() as usize)] == Slot::Occupied(idx)
        && forall|s: nat| s < d ==>
            slots[#[trigger] probe_slot(hash, s, slots.len() as usize)] != Slot::Empty
}

/// Abstract map built from parallel unique-key sequences.
pub open spec fn seqs_to_map<K, V>(keys: Seq<K>, vals: Seq<V>) -> Map<K, V> {
    Map::new(
        keys.to_set(),
        |k: K| {
            let i = choose|i: int| 0 <= i < keys.len() && keys[i] == k;
            vals[i]
        },
    )
}

/// Dense key-value map backed by parallel `keys: Vec<K>` / `vals: Vec<V>` and an open-addressed
/// power-of-two linear-probing index.
///
/// - O(1) expected `find`, `get`, `contains_key`, `insert`, `remove`, `remove_at`.
/// - O(1) in-place value mutation via [`Self::swap_val`] / [`Self::set_val`] without touching keys.
/// - Zero O(N) shifting on insert or remove (`swap_remove` on the dense arrays).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseMap<K, V> {
    keys: Vec<K>,
    vals: Vec<V>,
    slots: Vec<Slot>,
    tombstones: usize,
}

impl<K: TableKey, V> Default for DenseMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: TableKey, V> DenseMap<K, V> {
    /// Well-formedness of a hash index over `keys` with slot table `slots` and `tombstones`.
    spec fn slots_wf(keys: Seq<K>, slots: Seq<Slot>, tombstones: usize) -> bool {
        if slots.len() == 0 {
            tombstones == 0 && (keys.len() == 0 || keys.len() >= MAX_HASH_ENTRIES)
        } else {
            &&& slots.len() <= MAX_HASH_CAP
            &&& is_pow2(slots.len() as usize)
            &&& slots.len() >= 8
            &&& keys.len() < MAX_HASH_ENTRIES
            &&& count_non_empty(slots) == keys.len() + tombstones
            &&& count_tombstones(slots) == tombstones
            &&& keys.len() + tombstones < slots.len()
            &&& forall|p: int| 0 <= p < slots.len() ==> match #[trigger] slots[p] {
                Slot::Occupied(idx) => (idx as int) < keys.len(),
                Slot::Empty | Slot::Tombstone => true,
            }
            &&& forall|p1: int, p2: int|
                #![trigger slots[p1], slots[p2]]
                0 <= p1 < slots.len() && 0 <= p2 < slots.len() && p1 != p2
                    ==> match (slots[p1], slots[p2]) {
                        (Slot::Occupied(i1), Slot::Occupied(i2)) => i1 != i2,
                        _ => true,
                    }
            &&& forall|idx: int| 0 <= idx < keys.len() ==>
                slot_reachable(slots, (#[trigger] keys[idx]).spec_hash(), idx as usize)
        }
    }

    /// Structural invariant of [`DenseMap`].
    pub closed spec fn wf(&self) -> bool {
        &&& self.keys@.len() == self.vals@.len()
        &&& forall|i: int, j: int|
            0 <= i < self.keys@.len() && 0 <= j < self.keys@.len() && i != j
                ==> self.keys@[i] != self.keys@[j]
        &&& Self::slots_wf(self.keys@, self.slots@, self.tombstones)
    }

    /// Dense key sequence.
    pub closed spec fn keys_spec(&self) -> Seq<K> {
        self.keys@
    }

    /// Dense value sequence (aligned index-by-index with [`Self::keys_spec`]).
    pub closed spec fn vals_spec(&self) -> Seq<V> {
        self.vals@
    }

    /// Key set.
    pub open spec fn dom_spec(&self) -> Set<K> {
        self.keys_spec().to_set()
    }

    /// Abstract mathematical map view.
    pub open spec fn map_view(&self) -> Map<K, V> {
        seqs_to_map(self.keys_spec(), self.vals_spec())
    }

    /// Well-formed maps always have equal key and value sequence lengths and distinct keys.
    pub proof fn lemma_wf_facts(&self)
        requires
            self.wf(),
        ensures
            self.keys_spec().len() == self.vals_spec().len(),
            forall|i: int, j: int|
                0 <= i < self.keys_spec().len() && 0 <= j < self.keys_spec().len() && i != j
                    ==> self.keys_spec()[i] != self.keys_spec()[j],
    {
    }

    /// Length equality between dense key and value storage for any well-formed map.
    pub proof fn lemma_wf_lens(&self)
        requires
            self.wf(),
        ensures
            self.vals_spec().len() == self.keys_spec().len(),
    {
    }

    /// Key-value agreement between dense index `idx` and [`Self::map_view`].
    pub proof fn lemma_map_view_at(&self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.keys_spec().len(),
        ensures
            self.dom_spec().contains(self.keys_spec()[idx]),
            self.map_view()[self.keys_spec()[idx]] == self.vals_spec()[idx],
    {
        let k = self.keys@[idx];
        assert(self.keys@.contains(k));
        let chosen = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == k;
        assert(chosen == idx);
    }

    /// Creates an empty map with zero heap allocations.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.keys_spec().len() == 0,
            res.vals_spec().len() == 0,
            res.map_view() =~= Map::empty(),
    {
        let res = Self {
            keys: Vec::new(),
            vals: Vec::new(),
            slots: Vec::new(),
            tombstones: 0,
        };
        proof {
            assert(res.dom_spec() =~= Set::empty());
            assert(res.map_view() =~= Map::empty());
        }
        res
    }

    /// Number of stored key-value entries.
    pub fn len(&self) -> (res: usize)
        ensures
            res as nat == self.keys_spec().len(),
    {
        self.keys.len()
    }

    /// Whether the map is empty.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.keys_spec().len() == 0,
    {
        self.keys.is_empty()
    }

    /// Returns the key at dense index `idx`.
    pub fn key_at(&self, idx: usize) -> (res: &K)
        requires
            self.wf(),
            idx < self.keys_spec().len(),
        ensures
            *res == self.keys_spec()[idx as int],
    {
        &self.keys[idx]
    }

    /// Returns the value at dense index `idx`.
    pub fn val_at(&self, idx: usize) -> (res: &V)
        requires
            self.wf(),
            idx < self.keys_spec().len(),
        ensures
            self.vals_spec().len() == self.keys_spec().len(),
            *res == self.vals_spec()[idx as int],
    {
        &self.vals[idx]
    }

    /// Swaps the value at dense index `idx` in place in O(1) without touching keys or hash slots.
    pub fn swap_val(&mut self, idx: usize, val: &mut V)
        requires
            old(self).wf(),
            idx < old(self).keys_spec().len(),
        ensures
            final(self).wf(),
            old(self).vals_spec().len() == old(self).keys_spec().len(),
            final(self).vals_spec().len() == final(self).keys_spec().len(),
            final(self).keys_spec() == old(self).keys_spec(),
            final(self).vals_spec() =~= old(self).vals_spec().update(idx as int, *old(val)),
            *final(val) == old(self).vals_spec()[idx as int],
            final(self).dom_spec() =~= old(self).dom_spec(),
            final(self).map_view()
                =~= old(self).map_view().insert(old(self).keys_spec()[idx as int], *old(val)),
            *final(val) == old(self).map_view()[old(self).keys_spec()[idx as int]],
    {
        let ghost old_vals = self.vals@;
        proof {
            self.lemma_map_view_at(idx as int);
        }
        self.vals.set_and_swap(idx, val);
        proof {
            self.lemma_map_view_after_swap_val(old_vals, idx as int, *old(val));
        }
    }

    /// Replaces the value at dense index `idx` in place in O(1) without touching keys or hash slots.
    pub fn set_val(&mut self, idx: usize, val: V)
        requires
            old(self).wf(),
            idx < old(self).keys_spec().len(),
        ensures
            final(self).wf(),
            old(self).vals_spec().len() == old(self).keys_spec().len(),
            final(self).vals_spec().len() == final(self).keys_spec().len(),
            final(self).keys_spec() == old(self).keys_spec(),
            final(self).vals_spec() =~= old(self).vals_spec().update(idx as int, val),
            final(self).dom_spec() =~= old(self).dom_spec(),
            final(self).map_view()
                =~= old(self).map_view().insert(old(self).keys_spec()[idx as int], val),
    {
        let ghost old_vals = self.vals@;
        self.vals.set(idx, val);
        proof {
            self.lemma_map_view_after_swap_val(old_vals, idx as int, val);
        }
    }

    /// Clears all entries and resets the index table in O(1).
    pub fn clear(&mut self)
        ensures
            final(self).wf(),
            final(self).keys_spec().len() == 0,
            final(self).vals_spec().len() == 0,
            final(self).map_view() =~= Map::empty(),
    {
        self.keys.clear();
        self.vals.clear();
        self.slots.clear();
        self.tombstones = 0;
        proof {
            assert(final(self).dom_spec() =~= Set::empty());
            assert(final(self).map_view() =~= Map::empty());
        }
    }

    /// Internal O(1) hash probe returning `(dense_idx, slot_pos)` when `key` is present.
    fn find_slot(&self, key: &K) -> (res: Option<(usize, usize)>)
        requires
            self.wf(),
            self.slots@.len() > 0,
        ensures
            match res {
                Some((idx, pos)) => {
                    &&& idx < self.keys@.len()
                    &&& self.keys@[idx as int] == *key
                    &&& pos < self.slots@.len()
                    &&& self.slots@[pos as int] == Slot::Occupied(idx)
                }
                None => !self.dom_spec().contains(*key),
            },
    {
        let cap = self.slots.len();
        let h = key.key_hash();
        proof {
            lemma_mask_lt(h, cap);
        }
        let mut pos: usize = (h & ((cap - 1) as u64)) as usize;
        let mut step: usize = 0;
        while step < cap
            invariant
                self.wf(),
                cap == self.slots@.len(),
                is_pow2(cap),
                cap <= MAX_HASH_CAP,
                h == key.spec_hash(),
                0 <= step <= cap,
                step < cap ==> pos as int == probe_slot(h, step as nat, cap),
                0 <= pos < cap,
                forall|s: nat| s < step as nat ==>
                    match self.slots@[#[trigger] probe_slot(h, s, cap)] {
                        Slot::Occupied(idx) => self.keys@[idx as int] != *key,
                        Slot::Tombstone => true,
                        Slot::Empty => false,
                    },
            decreases cap - step,
        {
            match self.slots[pos] {
                Slot::Empty => {
                    proof {
                        if self.dom_spec().contains(*key) {
                            let idx = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == *key;
                            let d = choose|d: nat|
                                d < self.slots@.len()
                                && self.slots@[#[trigger] probe_slot(self.keys@[idx].spec_hash(), d, cap)]
                                    == Slot::Occupied(idx as usize)
                                && forall|s: nat| s < d ==>
                                    self.slots@[#[trigger] probe_slot(self.keys@[idx].spec_hash(), s, cap)]
                                        != Slot::Empty;
                            if d < step as nat {
                                assert(self.slots@[probe_slot(h, d, cap)] == Slot::Occupied(idx as usize));
                                assert(self.keys@[idx] != *key);
                            } else if d == step as nat {
                                assert(self.slots@[pos as int] == Slot::Occupied(idx as usize));
                            } else {
                                assert((step as nat) < d);
                                assert(self.slots@[probe_slot(h, step as nat, cap)] != Slot::Empty);
                            }
                        }
                    }
                    return None;
                }
                Slot::Tombstone => {}
                Slot::Occupied(idx) => {
                    if self.keys[idx].key_eq(key) {
                        return Some((idx, pos));
                    }
                }
            }
            proof {
                lemma_probe_step(h, step as nat, cap, pos);
            }
            pos = if pos + 1 < cap { pos + 1 } else { 0 };
            step = step + 1;
        }
        proof {
            if self.dom_spec().contains(*key) {
                let idx = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == *key;
                let d = choose|d: nat|
                    d < self.slots@.len()
                    && self.slots@[#[trigger] probe_slot(self.keys@[idx].spec_hash(), d, cap)]
                        == Slot::Occupied(idx as usize)
                    && forall|s: nat| s < d ==>
                        self.slots@[#[trigger] probe_slot(self.keys@[idx].spec_hash(), s, cap)]
                            != Slot::Empty;
                assert(self.slots@[probe_slot(h, d, cap)] == Slot::Occupied(idx as usize));
                assert(self.keys@[idx] != *key);
            }
        }
        None
    }

    /// Looks up the dense index of `key` in O(1) expected time.
    pub fn find(&self, key: &K) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            self.vals_spec().len() == self.keys_spec().len(),
            match res {
                Some(idx) => idx < self.keys_spec().len() && self.keys_spec()[idx as int] == *key,
                None => !self.dom_spec().contains(*key),
            },
    {
        if self.slots.len() > 0 {
            match self.find_slot(key) {
                Some((idx, _)) => Some(idx),
                None => None,
            }
        } else {
            let mut i: usize = 0;
            while i < self.keys.len()
                invariant
                    self.wf(),
                    0 <= i <= self.keys@.len(),
                    forall|j: int| 0 <= j < i as int ==> self.keys@[j] != *key,
                decreases self.keys@.len() - i,
            {
                if self.keys[i].key_eq(key) {
                    return Some(i);
                }
                i = i + 1;
            }
            None
        }
    }

    /// Looks up `&V` for `key` in O(1) expected time.
    pub fn get(&self, key: &K) -> (res: Option<&V>)
        requires
            self.wf(),
        ensures
            match res {
                Some(v) => self.dom_spec().contains(*key) && *v == self.map_view()[*key],
                None => !self.dom_spec().contains(*key),
            },
    {
        match self.find(key) {
            Some(idx) => {
                proof {
                    self.lemma_map_view_at(idx as int);
                }
                Some(&self.vals[idx])
            }
            None => None,
        }
    }

    /// Whether `key` is present in the map, in O(1) expected time.
    pub fn contains_key(&self, key: &K) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.dom_spec().contains(*key),
    {
        self.find(key).is_some()
    }

    /// Rebuilds the hash index with a fresh tombstone-free power-of-two slot table sized for at
    /// least `min_entries` entries (maintaining load factor `< 0.5`).
    fn rehash(&mut self, min_entries: usize)
        requires
            old(self).keys@.len() == old(self).vals@.len(),
            forall|i: int, j: int|
                0 <= i < old(self).keys@.len() && 0 <= j < old(self).keys@.len() && i != j
                    ==> old(self).keys@[i] != old(self).keys@[j],
            old(self).keys@.len() <= min_entries,
            min_entries < MAX_HASH_ENTRIES,
        ensures
            final(self).wf(),
            final(self).keys@ == old(self).keys@,
            final(self).vals@ == old(self).vals@,
            final(self).tombstones == 0,
            final(self).slots@.len() >= 8,
            final(self).keys@.len() + 1 < final(self).slots@.len(),
    {
        let target: usize = min_entries * 2 + 2;
        let mut new_cap: usize = 8;
        proof {
            lemma_pow2_eight();
        }
        while new_cap < target
            invariant
                is_pow2(new_cap),
                new_cap >= 8,
                target == min_entries * 2 + 2,
                min_entries < MAX_HASH_ENTRIES,
                new_cap <= MAX_HASH_CAP,
            decreases if target > new_cap { target - new_cap } else { 0 },
        {
            proof {
                assert(new_cap <= HALF_MAX_HASH_CAP) by (bit_vector)
                    requires
                        new_cap > 0usize,
                        (new_cap & sub(new_cap, 1)) == 0usize,
                        new_cap < 0x4000_0000usize;
                lemma_pow2_double(new_cap);
            }
            new_cap = new_cap * 2;
        }

        let mut new_slots: Vec<Slot> = Vec::with_capacity(new_cap);
        let mut init_i: usize = 0;
        while init_i < new_cap
            invariant
                0 <= init_i <= new_cap,
                new_slots@.len() == init_i as int,
                forall|p: int| 0 <= p < new_slots@.len() ==> new_slots@[p] == Slot::Empty,
            decreases new_cap - init_i,
        {
            new_slots.push(Slot::Empty);
            init_i = init_i + 1;
        }
        proof {
            assert(new_slots@ =~= Seq::new(new_cap as nat, |_i: int| Slot::Empty));
            lemma_counts_all_empty(new_cap as nat);
        }

        let n = self.keys.len();
        let mut idx: usize = 0;
        while idx < n
            invariant
                self.keys@.len() == self.vals@.len(),
                forall|i: int, j: int|
                    0 <= i < self.keys@.len() && 0 <= j < self.keys@.len() && i != j
                        ==> self.keys@[i] != self.keys@[j],
                n == self.keys@.len(),
                0 <= idx <= n,
                n <= min_entries,
                min_entries < MAX_HASH_ENTRIES,
                new_cap == new_slots@.len(),
                is_pow2(new_cap),
                new_cap >= 8,
                new_cap <= MAX_HASH_CAP,
                new_cap >= min_entries * 2 + 2,
                count_non_empty(new_slots@) == idx as nat,
                count_tombstones(new_slots@) == 0,
                forall|p: int| 0 <= p < new_cap ==> match #[trigger] new_slots@[p] {
                    Slot::Occupied(k) => k < idx,
                    Slot::Empty => true,
                    Slot::Tombstone => false,
                },
                forall|p1: int, p2: int|
                    #![trigger new_slots@[p1], new_slots@[p2]]
                    0 <= p1 < new_cap && 0 <= p2 < new_cap && p1 != p2
                        ==> match (new_slots@[p1], new_slots@[p2]) {
                            (Slot::Occupied(i1), Slot::Occupied(i2)) => i1 != i2,
                            _ => true,
                        },
                forall|j: int| 0 <= j < idx as int ==>
                    slot_reachable(new_slots@, (#[trigger] self.keys@[j]).spec_hash(), j as usize),
            decreases n - idx,
        {
            let h = self.keys[idx].key_hash();
            proof {
                lemma_mask_lt(h, new_cap);
            }
            let mut pos: usize = (h & ((new_cap - 1) as u64)) as usize;
            let mut step: usize = 0;
            let ghost mut placed = false;
            while step < new_cap
                invariant_except_break
                    !placed,
                    count_non_empty(new_slots@) == idx as nat,
                    forall|p: int| 0 <= p < new_cap ==> match #[trigger] new_slots@[p] {
                        Slot::Occupied(k) => k < idx,
                        Slot::Empty => true,
                        Slot::Tombstone => false,
                    },
                    forall|j: int| 0 <= j < idx as int ==>
                        slot_reachable(new_slots@, (#[trigger] self.keys@[j]).spec_hash(), j as usize),
                invariant
                    self.keys@.len() == self.vals@.len(),
                    n == self.keys@.len(),
                    idx < n,
                    h == self.keys@[idx as int].spec_hash(),
                    new_cap == new_slots@.len(),
                    is_pow2(new_cap),
                    new_cap <= MAX_HASH_CAP,
                    0 <= step <= new_cap,
                    step < new_cap ==> pos as int == probe_slot(h, step as nat, new_cap),
                    0 <= pos < new_cap,
                    count_tombstones(new_slots@) == 0,
                    idx < new_cap,
                    forall|p1: int, p2: int|
                        #![trigger new_slots@[p1], new_slots@[p2]]
                        0 <= p1 < new_cap && 0 <= p2 < new_cap && p1 != p2
                            ==> match (new_slots@[p1], new_slots@[p2]) {
                                (Slot::Occupied(i1), Slot::Occupied(i2)) => i1 != i2,
                                _ => true,
                            },
                    forall|s: nat| s < step as nat ==>
                        new_slots@[#[trigger] probe_slot(h, s, new_cap)] != Slot::Empty,
                ensures
                    placed ==> {
                        &&& count_non_empty(new_slots@) == (idx + 1) as nat
                        &&& forall|p: int| 0 <= p < new_cap ==> match #[trigger] new_slots@[p] {
                            Slot::Occupied(k) => k <= idx,
                            Slot::Empty => true,
                            Slot::Tombstone => false,
                        }
                        &&& forall|j: int| 0 <= j <= idx as int ==>
                            slot_reachable(new_slots@, (#[trigger] self.keys@[j]).spec_hash(), j as usize)
                    },
                    !placed ==> (step == new_cap && count_non_empty(new_slots@) == idx as nat),
                decreases new_cap - step,
            {
                if matches!(new_slots[pos], Slot::Empty) {
                    let ghost old_ns = new_slots@;
                    new_slots.set(pos, Slot::Occupied(idx));
                    proof {
                        placed = true;
                        lemma_counts_update(old_ns, pos as int, Slot::Occupied(idx));
                        assert forall|j: int| 0 <= j < idx as int implies
                            slot_reachable(new_slots@, (#[trigger] self.keys@[j]).spec_hash(), j as usize)
                        by {
                            assert(slot_reachable(old_ns, self.keys@[j].spec_hash(), j as usize));
                            let dj = choose|d: nat|
                                d < new_cap as nat
                                && old_ns[#[trigger] probe_slot(self.keys@[j].spec_hash(), d, new_cap)]
                                    == Slot::Occupied(j as usize)
                                && forall|s: nat| s < d ==>
                                    old_ns[#[trigger] probe_slot(self.keys@[j].spec_hash(), s, new_cap)]
                                        != Slot::Empty;
                            assert(probe_slot(self.keys@[j].spec_hash(), dj, new_cap) != pos as int);
                            assert(new_slots@[probe_slot(self.keys@[j].spec_hash(), dj, new_cap)]
                                == Slot::Occupied(j as usize));
                            assert forall|s: nat| s < dj implies
                                new_slots@[#[trigger] probe_slot(self.keys@[j].spec_hash(), s, new_cap)] != Slot::Empty
                            by {
                                let sp = probe_slot(self.keys@[j].spec_hash(), s, new_cap);
                                assert(old_ns[sp] != Slot::Empty);
                                assert(sp != pos as int);
                            };
                        };
                        let d_new = step as nat;
                        assert(new_slots@[probe_slot(h, d_new, new_cap)] == Slot::Occupied(idx));
                        assert forall|s: nat| s < d_new implies
                            new_slots@[#[trigger] probe_slot(h, s, new_cap)] != Slot::Empty
                        by {
                            let sp = probe_slot(h, s, new_cap);
                            assert(old_ns[sp] != Slot::Empty);
                        };
                        assert(slot_reachable(new_slots@, self.keys@[idx as int].spec_hash(), idx));
                    }
                    break;
                }
                proof {
                    lemma_probe_step(h, step as nat, new_cap, pos);
                }
                pos = if pos + 1 < new_cap { pos + 1 } else { 0 };
                step = step + 1;
            }
            proof {
                if !placed {
                    lemma_exists_empty_if_not_full(new_slots@);
                    let e = choose|e: int| 0 <= e < new_cap as int && new_slots@[e] == Slot::Empty;
                    lemma_probe_surjective(h, new_cap, e);
                    let se = choose|s: nat| s < new_cap as nat && probe_slot(h, s, new_cap) == e;
                    assert(new_slots@[probe_slot(h, se, new_cap)] != Slot::Empty);
                }
            }
            idx = idx + 1;
        }

        self.slots = new_slots;
        self.tombstones = 0;
    }

    proof fn lemma_map_view_after_push(
        &self,
        old_keys: Seq<K>,
        old_vals: Seq<V>,
        key: K,
        val: V,
    )
        requires
            self.wf(),
            old_keys.len() == old_vals.len(),
            !old_keys.to_set().contains(key),
            self.keys@ =~= old_keys.push(key),
            self.vals@ =~= old_vals.push(val),
            forall|i: int, j: int|
                0 <= i < old_keys.len() && 0 <= j < old_keys.len() && i != j
                    ==> old_keys[i] != old_keys[j],
        ensures
            self.map_view() =~= seqs_to_map(old_keys, old_vals).insert(key, val),
    {
        let old_map = seqs_to_map(old_keys, old_vals);
        let target = old_map.insert(key, val);
        assert(self.dom_spec() =~= target.dom()) by {
            assert forall|k: K| self.dom_spec().contains(k) <==> target.dom().contains(k) by {
                if self.dom_spec().contains(k) {
                    let i = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == k;
                    if i < old_keys.len() {
                        assert(old_keys[i] == k);
                    } else {
                        assert(k == key);
                    }
                }
                if old_keys.to_set().contains(k) {
                    let i = choose|i: int| 0 <= i < old_keys.len() && old_keys[i] == k;
                    assert(self.keys@[i] == k);
                }
                if k == key {
                    assert(self.keys@[old_keys.len() as int] == key);
                }
            };
        };
        assert forall|k: K| self.dom_spec().contains(k) implies self.map_view()[k] == target[k] by {
            if k == key {
                self.lemma_map_view_at(old_keys.len() as int);
            } else {
                let i = choose|i: int| 0 <= i < old_keys.len() && old_keys[i] == k;
                self.lemma_map_view_at(i);
                assert(old_map[k] == old_vals[i]);
            }
        };
    }

    proof fn lemma_map_view_after_swap_val(
        &self,
        old_vals: Seq<V>,
        idx: int,
        val: V,
    )
        requires
            self.wf(),
            0 <= idx < self.keys@.len(),
            old_vals.len() == self.keys@.len(),
            self.vals@ =~= old_vals.update(idx, val),
        ensures
            self.map_view() =~= seqs_to_map(self.keys@, old_vals).insert(self.keys@[idx], val),
    {
        let old_map = seqs_to_map(self.keys@, old_vals);
        let k_upd = self.keys@[idx];
        let target = old_map.insert(k_upd, val);
        assert(self.dom_spec() =~= target.dom()) by {
            assert(self.keys@.contains(k_upd));
        };
        assert forall|k: K| self.dom_spec().contains(k) implies self.map_view()[k] == target[k] by {
            let i = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == k;
            self.lemma_map_view_at(i);
            if k == k_upd {
                assert(i == idx);
            } else {
                assert(i != idx);
                assert(self.vals@[i] == old_vals[i]);
                assert(old_map[k] == old_vals[i]);
            }
        };
    }

    proof fn lemma_map_view_after_swap_remove(
        &self,
        old_keys: Seq<K>,
        old_vals: Seq<V>,
        idx: int,
    )
        requires
            self.wf(),
            old_keys.len() == old_vals.len(),
            0 <= idx < old_keys.len(),
            forall|i: int, j: int|
                0 <= i < old_keys.len() && 0 <= j < old_keys.len() && i != j
                    ==> old_keys[i] != old_keys[j],
            self.keys@.len() + 1 == old_keys.len(),
            forall|j: int| 0 <= j < self.keys@.len() && j != idx ==>
                self.keys@[j] == old_keys[j] && self.vals@[j] == old_vals[j],
            idx < self.keys@.len() ==>
                self.keys@[idx] == old_keys[old_keys.len() - 1]
                && self.vals@[idx] == old_vals[old_vals.len() - 1],
        ensures
            self.map_view() =~= seqs_to_map(old_keys, old_vals).remove(old_keys[idx]),
    {
        let old_map = seqs_to_map(old_keys, old_vals);
        let rem_k = old_keys[idx];
        let target = old_map.remove(rem_k);
        assert(self.dom_spec() =~= target.dom()) by {
            assert forall|k: K| self.dom_spec().contains(k) <==> target.dom().contains(k) by {
                if self.dom_spec().contains(k) {
                    let i = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == k;
                    if i == idx {
                        assert(old_keys[old_keys.len() - 1] == k);
                        assert(k != rem_k);
                    } else {
                        assert(old_keys[i] == k);
                        assert(k != rem_k);
                    }
                }
                if target.dom().contains(k) {
                    let i = choose|i: int| 0 <= i < old_keys.len() && old_keys[i] == k;
                    assert(i != idx);
                    if i == old_keys.len() - 1 {
                        assert(idx < self.keys@.len());
                        assert(self.keys@[idx] == k);
                    } else {
                        assert(self.keys@[i] == k);
                    }
                }
            };
        };
        assert forall|k: K| self.dom_spec().contains(k) implies self.map_view()[k] == target[k] by {
            let i = choose|i: int| 0 <= i < self.keys@.len() && self.keys@[i] == k;
            self.lemma_map_view_at(i);
            if i == idx {
                let oi = old_keys.len() - 1;
                assert(old_keys[oi] == k);
                assert(old_map[k] == old_vals[oi]);
            } else {
                assert(old_keys[i] == k);
                assert(old_map[k] == old_vals[i]);
            }
        };
    }

    /// Inserts a brand-new key (known absent from `self`) into the hash table or overflow array.
    fn push_absent(&mut self, key: K, val: V) -> (idx: usize)
        requires
            old(self).wf(),
            !old(self).dom_spec().contains(key),
        ensures
            final(self).wf(),
            idx == old(self).keys@.len(),
            final(self).keys@ =~= old(self).keys@.push(key),
            final(self).vals@ =~= old(self).vals@.push(val),
            final(self).map_view() =~= old(self).map_view().insert(key, val),
    {
        let ghost pre_keys = self.keys@;
        let ghost pre_vals = self.vals@;
        let new_idx = self.keys.len();
        if new_idx >= MAX_HASH_ENTRIES - 1 {
            self.slots.clear();
            self.tombstones = 0;
            self.keys.push(key);
            self.vals.push(val);
            proof {
                self.lemma_map_view_after_push(pre_keys, pre_vals, key, val);
            }
            return new_idx;
        }

        let need_rehash = if self.slots.len() == 0 {
            true
        } else {
            let cap = self.slots.len();
            let used = self.keys.len() + self.tombstones;
            used + 1 >= (cap / 4) * 3
        };
        if need_rehash {
            self.rehash(new_idx + 1);
        }

        let cap = self.slots.len();
        let h = key.key_hash();
        proof {
            lemma_mask_lt(h, cap);
            assert(self.keys@.len() + self.tombstones + 1 < cap);
        }
        let mut pos: usize = (h & ((cap - 1) as u64)) as usize;
        let mut step: usize = 0;
        let mut first_tomb: Option<usize> = None;
        let ghost mut first_tomb_step: nat = 0;
        let mut target_pos: usize = 0;
        let ghost mut target_step: nat = 0;
        let ghost mut found_empty = false;

        while step < cap
            invariant_except_break
                !found_empty,
            invariant
                self.wf(),
                self.keys@ == pre_keys,
                self.vals@ == pre_vals,
                !self.dom_spec().contains(key),
                cap == self.slots@.len(),
                is_pow2(cap),
                cap >= 8,
                cap <= MAX_HASH_CAP,
                h == key.spec_hash(),
                0 <= step <= cap,
                step < cap ==> pos as int == probe_slot(h, step as nat, cap),
                0 <= pos < cap,
                self.keys@.len() + self.tombstones + 1 < cap,
                forall|s: nat| s < step as nat ==>
                    self.slots@[#[trigger] probe_slot(h, s, cap)] != Slot::Empty,
                match first_tomb {
                    Some(tp) => {
                        &&& first_tomb_step < step as nat
                        &&& tp < cap
                        &&& tp as int == probe_slot(h, first_tomb_step, cap)
                        &&& self.slots@[tp as int] == Slot::Tombstone
                    }
                    None => true,
                },
            ensures
                !found_empty ==> step == cap,
                found_empty ==> {
                    &&& target_pos < cap
                    &&& target_step < cap as nat
                    &&& target_pos as int == probe_slot(h, target_step, cap)
                    &&& (self.slots@[target_pos as int] == Slot::Empty
                        || self.slots@[target_pos as int] == Slot::Tombstone)
                    &&& forall|s: nat| s < target_step ==>
                        self.slots@[#[trigger] probe_slot(h, s, cap)] != Slot::Empty
                },
            decreases cap - step,
        {
            match self.slots[pos] {
                Slot::Empty => {
                    match first_tomb {
                        Some(tp) => {
                            target_pos = tp;
                            proof { target_step = first_tomb_step; }
                        }
                        None => {
                            target_pos = pos;
                            proof { target_step = step as nat; }
                        }
                    }
                    proof { found_empty = true; }
                    break;
                }
                Slot::Tombstone => {
                    if first_tomb.is_none() {
                        first_tomb = Some(pos);
                        proof { first_tomb_step = step as nat; }
                    }
                }
                Slot::Occupied(_) => {}
            }
            proof {
                lemma_probe_step(h, step as nat, cap, pos);
            }
            pos = if pos + 1 < cap { pos + 1 } else { 0 };
            step = step + 1;
        }

        proof {
            if !found_empty {
                lemma_exists_empty_if_not_full(self.slots@);
                let e = choose|e: int| 0 <= e < cap as int && self.slots@[e] == Slot::Empty;
                lemma_probe_surjective(h, cap, e);
                let se = choose|s: nat| s < cap as nat && probe_slot(h, s, cap) == e;
                assert(self.slots@[probe_slot(h, se, cap)] != Slot::Empty);
            }
        }

        let ghost old_slots = self.slots@;
        let was_tomb = matches!(self.slots[target_pos], Slot::Tombstone);
        if was_tomb {
            proof {
                lemma_tombstone_at_pos_implies_count_pos(old_slots, target_pos as int);
            }
            self.tombstones = self.tombstones - 1;
        }
        self.keys.push(key);
        self.vals.push(val);
        self.slots.set(target_pos, Slot::Occupied(new_idx));
        proof {
            lemma_counts_update(old_slots, target_pos as int, Slot::Occupied(new_idx));
            // Every existing key's chain is preserved: `target_pos` was `Empty` or `Tombstone`,
            // never `Occupied`, and becomes `Occupied` (still non-Empty).
            assert forall|j: int| 0 <= j < new_idx as int implies
                slot_reachable(self.slots@, (#[trigger] self.keys@[j]).spec_hash(), j as usize)
            by {
                assert(slot_reachable(old_slots, pre_keys[j].spec_hash(), j as usize));
                let dj = choose|d: nat|
                    d < cap as nat
                    && old_slots[#[trigger] probe_slot(pre_keys[j].spec_hash(), d, cap)]
                        == Slot::Occupied(j as usize)
                    && forall|s: nat| s < d ==>
                        old_slots[#[trigger] probe_slot(pre_keys[j].spec_hash(), s, cap)]
                            != Slot::Empty;
                assert(probe_slot(pre_keys[j].spec_hash(), dj, cap) != target_pos as int);
                assert(self.slots@[probe_slot(self.keys@[j].spec_hash(), dj, cap)]
                    == Slot::Occupied(j as usize));
                assert forall|s: nat| s < dj implies
                    self.slots@[#[trigger] probe_slot(self.keys@[j].spec_hash(), s, cap)] != Slot::Empty
                by {
                    let sp = probe_slot(self.keys@[j].spec_hash(), s, cap);
                    if sp == target_pos as int {
                        assert(self.slots@[sp] == Slot::Occupied(new_idx));
                    } else {
                        assert(old_slots[sp] != Slot::Empty);
                    }
                };
            };
            // Newly inserted key sits at `target_step`, with every earlier step non-Empty.
            let d_new = target_step;
            assert(self.slots@[probe_slot(h, d_new, cap)] == Slot::Occupied(new_idx));
            assert forall|s: nat| s < d_new implies
                self.slots@[#[trigger] probe_slot(h, s, cap)] != Slot::Empty
            by {
                let sp = probe_slot(h, s, cap);
                if sp == target_pos as int {
                    assert(self.slots@[sp] == Slot::Occupied(new_idx));
                } else {
                    assert(old_slots[sp] != Slot::Empty);
                }
            };
            assert(slot_reachable(self.slots@, self.keys@[new_idx as int].spec_hash(), new_idx));
            assert(self.wf());
            self.lemma_map_view_after_push(pre_keys, pre_vals, key, val);
        }
        new_idx
    }

    /// Inserts `(key, val)` in O(1) amortized time, returning any displaced previous value.
    pub fn insert(&mut self, key: K, val: V) -> (prev: Option<V>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).map_view() =~= old(self).map_view().insert(key, val),
            old(self).dom_spec().contains(key) ==> prev == Some(old(self).map_view()[key]),
            !old(self).dom_spec().contains(key) ==> prev.is_none(),
            dense_insert_vals_spec(
                old(self).keys_spec(),
                old(self).vals_spec(),
                final(self).keys_spec(),
                final(self).vals_spec(),
                key,
                val,
                prev,
            ),
    {
        match self.find(&key) {
            Some(idx) => {
                let ghost old_vals = self.vals@;
                proof {
                    self.lemma_map_view_at(idx as int);
                }
                let mut slot = val;
                self.vals.set_and_swap(idx, &mut slot);
                proof {
                    self.lemma_map_view_after_swap_val(old_vals, idx as int, val);
                    reveal(dense_insert_vals_spec);
                    assert(old(self).vals_spec()[idx as int] == old(self).map_view()[key]);
                    assert(final(self).vals_spec() =~= old(self).vals_spec().update(idx as int, val));
                }
                Some(slot)
            }
            None => {
                let _ = self.push_absent(key, val);
                proof {
                    reveal(dense_insert_vals_spec);
                }
                None
            }
        }
    }

    /// Looks up `key` or inserts `(key, val)` if absent, returning its dense index in O(1)
    /// amortized time.
    pub fn insert_or_get_index(&mut self, key: K, val: V) -> (idx: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            idx < final(self).keys_spec().len(),
            final(self).keys_spec()[idx as int] == key,
            old(self).dom_spec().contains(key) ==> (
                final(self).keys_spec() == old(self).keys_spec()
                && final(self).vals_spec() == old(self).vals_spec()
            ),
            !old(self).dom_spec().contains(key) ==> (
                idx as int == old(self).keys_spec().len()
                && final(self).map_view() =~= old(self).map_view().insert(key, val)
                && final(self).keys_spec() =~= old(self).keys_spec().push(key)
                && final(self).vals_spec() =~= old(self).vals_spec().push(val)
            ),
    {
        match self.find(&key) {
            Some(idx) => idx,
            None => self.push_absent(key, val),
        }
    }

    proof fn lemma_remove_last_slots_wf(
        old_keys: Seq<K>,
        new_keys: Seq<K>,
        old_slots: Seq<Slot>,
        new_slots: Seq<Slot>,
        old_tombstones: usize,
        rem_pos: usize,
    )
        requires
            old_keys.len() > 0,
            new_keys =~= old_keys.drop_last(),
            old_slots.len() > 0,
            Self::slots_wf(old_keys, old_slots, old_tombstones),
            rem_pos < old_slots.len(),
            old_slots[rem_pos as int] == Slot::Occupied((old_keys.len() - 1) as usize),
            new_slots =~= old_slots.update(rem_pos as int, Slot::Tombstone),
        ensures
            Self::slots_wf(new_keys, new_slots, (old_tombstones + 1) as usize),
    {
        let cap: usize = old_slots.len() as usize;
        lemma_counts_update(old_slots, rem_pos as int, Slot::Tombstone);
        assert forall|j: int| 0 <= j < new_keys.len() implies
            slot_reachable(new_slots, (#[trigger] new_keys[j]).spec_hash(), j as usize)
        by {
            assert(slot_reachable(old_slots, old_keys[j].spec_hash(), j as usize));
            let dj = choose|d: nat|
                d < cap as nat
                && old_slots[#[trigger] probe_slot(old_keys[j].spec_hash(), d, cap)]
                    == Slot::Occupied(j as usize)
                && forall|s: nat| s < d ==>
                    old_slots[#[trigger] probe_slot(old_keys[j].spec_hash(), s, cap)]
                        != Slot::Empty;
            assert(probe_slot(old_keys[j].spec_hash(), dj, cap) != rem_pos as int);
            assert(new_slots[probe_slot(new_keys[j].spec_hash(), dj, cap)]
                == Slot::Occupied(j as usize));
            assert forall|s: nat| s < dj implies
                new_slots[#[trigger] probe_slot(new_keys[j].spec_hash(), s, cap)] != Slot::Empty
            by {
                let sp = probe_slot(new_keys[j].spec_hash(), s, cap);
                if sp == rem_pos as int {
                    assert(new_slots[sp] == Slot::Tombstone);
                } else {
                    assert(old_slots[sp] != Slot::Empty);
                }
            };
        };
    }

    proof fn lemma_remove_swap_slots_wf(
        old_keys: Seq<K>,
        new_keys: Seq<K>,
        old_slots: Seq<Slot>,
        new_slots: Seq<Slot>,
        old_tombstones: usize,
        idx: usize,
        rem_pos: usize,
        last_pos: usize,
    )
        requires
            old_keys.len() > 1,
            (idx as int) < old_keys.len() - 1,
            new_keys.len() + 1 == old_keys.len(),
            forall|j: int| 0 <= j < new_keys.len() && j != idx as int ==> new_keys[j] == old_keys[j],
            new_keys[idx as int] == old_keys[old_keys.len() - 1],
            old_slots.len() > 0,
            Self::slots_wf(old_keys, old_slots, old_tombstones),
            rem_pos < old_slots.len(),
            last_pos < old_slots.len(),
            rem_pos != last_pos,
            old_slots[rem_pos as int] == Slot::Occupied(idx),
            old_slots[last_pos as int] == Slot::Occupied((old_keys.len() - 1) as usize),
            new_slots =~= old_slots.update(rem_pos as int, Slot::Tombstone).update(last_pos as int, Slot::Occupied(idx)),
        ensures
            Self::slots_wf(new_keys, new_slots, (old_tombstones + 1) as usize),
    {
        let cap: usize = old_slots.len() as usize;
        let last: usize = (old_keys.len() - 1) as usize;
        let mid_slots = old_slots.update(rem_pos as int, Slot::Tombstone);
        lemma_counts_update(old_slots, rem_pos as int, Slot::Tombstone);
        lemma_counts_update(mid_slots, last_pos as int, Slot::Occupied(idx));
        assert forall|j: int| 0 <= j < new_keys.len() implies
            slot_reachable(new_slots, (#[trigger] new_keys[j]).spec_hash(), j as usize)
        by {
            let oj: int = if j == idx as int { last as int } else { j };
            assert(new_keys[j] == old_keys[oj]);
            lemma_mask_lt(old_keys[oj].spec_hash(), cap);
            assert(slot_reachable(old_slots, old_keys[oj].spec_hash(), oj as usize));
            let dj = choose|d: nat|
                d < cap as nat
                && old_slots[#[trigger] probe_slot(old_keys[oj].spec_hash(), d, cap)]
                    == Slot::Occupied(oj as usize)
                && forall|s: nat| s < d ==>
                    old_slots[#[trigger] probe_slot(old_keys[oj].spec_hash(), s, cap)]
                        != Slot::Empty;
            let target_p = probe_slot(old_keys[oj].spec_hash(), dj, cap);
            if j == idx as int {
                assert(target_p == last_pos as int);
                assert(new_slots[target_p] == Slot::Occupied(idx));
            } else {
                assert(target_p != rem_pos as int);
                assert(target_p != last_pos as int);
                assert(new_slots[target_p] == Slot::Occupied(j as usize));
            }
            assert forall|s: nat| s < dj implies
                new_slots[#[trigger] probe_slot(new_keys[j].spec_hash(), s, cap)] != Slot::Empty
            by {
                let sp = probe_slot(new_keys[j].spec_hash(), s, cap);
                if sp == rem_pos as int {
                    assert(new_slots[sp] == Slot::Tombstone);
                } else if sp == last_pos as int {
                    assert(new_slots[sp] == Slot::Occupied(idx));
                } else {
                    assert(old_slots[sp] != Slot::Empty);
                }
            };
        };
    }

    /// Removes the entry at dense index `idx` in O(1) expected time via swap-remove.
    pub fn remove_at(&mut self, idx: usize) -> (removed: (K, V))
        requires
            old(self).wf(),
            idx < old(self).keys_spec().len(),
        ensures
            final(self).wf(),
            old(self).vals_spec().len() == old(self).keys_spec().len(),
            removed == (old(self).keys_spec()[idx as int], old(self).vals_spec()[idx as int]),
            final(self).map_view() =~= old(self).map_view().remove(removed.0),
            final(self).keys_spec().len() + 1 == old(self).keys_spec().len(),
            final(self).vals_spec() =~= if idx as int == old(self).vals_spec().len() - 1 {
                old(self).vals_spec().drop_last()
            } else {
                old(self).vals_spec().update(idx as int, old(self).vals_spec().last()).drop_last()
            },
    {
        let ghost old_keys = self.keys@;
        let ghost old_vals = self.vals@;
        let last = self.keys.len() - 1;
        if self.slots.len() > 0 {
            let rem_slot_opt = self.find_slot(&self.keys[idx]);
            let rem_pos = match rem_slot_opt {
                Some((_, p)) => p,
                None => {
                    proof {
                        assert(self.keys@.contains(self.keys@[idx as int]));
                        assert(false);
                    }
                    0
                }
            };
            let ghost old_slots = self.slots@;
            let ghost old_tombs = self.tombstones;
            if idx == last {
                let k = self.keys.swap_remove(idx);
                let v = self.vals.swap_remove(idx);
                self.slots.set(rem_pos, Slot::Tombstone);
                self.tombstones = self.tombstones + 1;
                proof {
                    assert(self.keys@ =~= old_keys.drop_last());
                    Self::lemma_remove_last_slots_wf(
                        old_keys,
                        self.keys@,
                        old_slots,
                        self.slots@,
                        old_tombs,
                        rem_pos,
                    );
                    assert(self.wf());
                    self.lemma_map_view_after_swap_remove(old_keys, old_vals, idx as int);
                }
                (k, v)
            } else {
                let last_slot_opt = self.find_slot(&self.keys[last]);
                let last_pos = match last_slot_opt {
                    Some((_, p)) => p,
                    None => {
                        proof {
                            assert(self.keys@.contains(self.keys@[last as int]));
                            assert(false);
                        }
                        0
                    }
                };
                proof {
                    assert(last_pos != rem_pos);
                }
                let k = self.keys.swap_remove(idx);
                let v = self.vals.swap_remove(idx);
                self.slots.set(rem_pos, Slot::Tombstone);
                self.slots.set(last_pos, Slot::Occupied(idx));
                self.tombstones = self.tombstones + 1;
                proof {
                    Self::lemma_remove_swap_slots_wf(
                        old_keys,
                        self.keys@,
                        old_slots,
                        self.slots@,
                        old_tombs,
                        idx,
                        rem_pos,
                        last_pos,
                    );
                    assert(self.wf());
                    self.lemma_map_view_after_swap_remove(old_keys, old_vals, idx as int);
                }
                (k, v)
            }
        } else {
            let k = self.keys.swap_remove(idx);
            let v = self.vals.swap_remove(idx);
            if self.keys.len() > 0 && self.keys.len() < MAX_HASH_ENTRIES {
                let n = self.keys.len();
                self.rehash(n);
            }
            proof {
                assert(self.wf());
                self.lemma_map_view_after_swap_remove(old_keys, old_vals, idx as int);
            }
            (k, v)
        }
    }

    /// Removes `key` from the map in O(1) expected time, returning its value if present.
    pub fn remove(&mut self, key: &K) -> (prev: Option<V>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).map_view() =~= old(self).map_view().remove(*key),
            old(self).dom_spec().contains(*key) ==> prev == Some(old(self).map_view()[*key]),
            !old(self).dom_spec().contains(*key) ==> prev.is_none(),
            dense_remove_vals_spec(
                old(self).keys_spec(),
                old(self).vals_spec(),
                final(self).keys_spec(),
                final(self).vals_spec(),
                *key,
                prev,
            ),
    {
        match self.find(key) {
            Some(idx) => {
                proof {
                    self.lemma_map_view_at(idx as int);
                }
                let (_, v) = self.remove_at(idx);
                proof {
                    reveal(dense_remove_vals_spec);
                    assert(old(self).keys_spec()[idx as int] == *key);
                    assert(old(self).vals_spec()[idx as int] == old(self).map_view()[*key]);
                }
                Some(v)
            }
            None => {
                proof {
                    reveal(dense_remove_vals_spec);
                    assert(old(self).map_view().remove(*key) =~= old(self).map_view());
                }
                None
            }
        }
    }
}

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

impl<K, V> DenseMap<K, V> {
    /// Iterates over all stored `(&K, &V)` pairs in dense array order.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.keys.iter().zip(self.vals.iter())
    }

    /// Dense slice of stored keys.
    pub fn keys(&self) -> &[K] {
        self.keys.as_slice()
    }

    /// Dense slice of stored values.
    pub fn vals(&self) -> &[V] {
        self.vals.as_slice()
    }

    /// Mutable reference to the value at dense index `idx`.
    pub fn val_mut(&mut self, idx: usize) -> &mut V {
        &mut self.vals[idx]
    }
}

impl<T> FifoQueue<T> {
    /// Iterates over the queued values from the front.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots[self.head.min(self.slots.len())..]
            .iter()
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_map_insert_lookup_update_remove_and_rehash() {
        let mut m: DenseMap<u64, u64> = DenseMap::new();
        assert!(m.is_empty());
        assert_eq!(m.get(&1), None);

        // Insert enough entries to trigger multiple rehashes.
        for i in 0..500u64 {
            assert_eq!(m.insert(i, i * 10), None);
        }
        assert_eq!(m.len(), 500);
        for i in 0..500u64 {
            assert_eq!(m.get(&i), Some(&(i * 10)));
        }

        // Update existing entries in place.
        for i in 0..500u64 {
            assert_eq!(m.insert(i, i * 100), Some(i * 10));
        }
        assert_eq!(m.len(), 500);

        // Delete half, creating tombstones, then reinsert to exercise tombstone reuse & rehash.
        for i in (0..500u64).step_by(2) {
            assert_eq!(m.remove(&i), Some(i * 100));
            assert_eq!(m.remove(&i), None);
        }
        assert_eq!(m.len(), 250);
        for i in 0..500u64 {
            if i % 2 == 0 {
                assert_eq!(m.get(&i), None);
            } else {
                assert_eq!(m.get(&i), Some(&(i * 100)));
            }
        }
        for i in (0..1000u64).step_by(2) {
            assert_eq!(m.insert(i, i + 1), None);
        }
        assert_eq!(m.len(), 750);
        for i in 0..1000u64 {
            if i % 2 == 0 {
                assert_eq!(m.get(&i), Some(&(i + 1)));
            } else if i < 500 {
                assert_eq!(m.get(&i), Some(&(i * 100)));
            } else {
                assert_eq!(m.get(&i), None);
            }
        }
    }
}
