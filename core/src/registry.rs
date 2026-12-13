//! The table of registered implementations and its step-boundary switch.
//!
//! An implementation is registered under `(interface, key)`, where `key` is a path of segments
//! joined by `/`. A registration at a path covers every key below it, and at one path a later
//! registration covers an earlier one. Packages and backends register the same way.
//!
//! Registration is allowed only while the deployment's `main` is running; calling [`Registry::seal`]
//! after `main` returns refuses later registrations (`Fault::Sealed`), so the table is a function
//! of the deployment's source. On a post-commit fault, [`Registry::unregister`] removes the
//! implementation in effect for `(interface, key)` so resolution falls back to what it covered.
//!
//! Verified in place with Verus (zero `assume`, `admit`, `external_body`, or `unsafe`) against
//! the 1-to-1 TLA+ specification of `Registry.tla` and safety properties R3, R4, and R5.

use core::cmp::Ordering;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

use crate::fault::Fault;
#[cfg(verus_keep_ghost)]
use crate::ledger::model::reachable;
use crate::ledger::{Generation, ResourceId};

mod calls;
pub mod refinement;
mod register;
mod spec;
mod unregister;

pub use spec::*;

verus! {

/// Views a `String` as UTF-8 bytes through `str::as_bytes` (the specification Verus binds).
fn str_bytes(s: &str) -> (res: &[u8])
    ensures
        res@ == encode_utf8(s@),
{
    s.as_bytes()
}

/// Byte-sequence path key (UTF-8 encoding of a `/`-separated path).
pub type SpecPath = Seq<u8>;

/// Registry generation identifier in the `Registry.tla` specification.
pub type SpecRegId = nat;

/// Lexicographical comparison of two byte sequences from offset `idx`.
pub open spec fn bytes_cmp_from(a: Seq<u8>, b: Seq<u8>, idx: nat) -> Ordering
    decreases (if idx <= a.len() && idx <= b.len() {
        (a.len() - idx) + (b.len() - idx)
    } else {
        0int
    }),
{
    if idx >= a.len() && idx >= b.len() {
        Ordering::Equal
    } else if idx >= a.len() {
        Ordering::Less
    } else if idx >= b.len() {
        Ordering::Greater
    } else if a[idx as int] < b[idx as int] {
        Ordering::Less
    } else if a[idx as int] > b[idx as int] {
        Ordering::Greater
    } else {
        bytes_cmp_from(a, b, idx + 1)
    }
}

/// Lexicographical ordering on UTF-8 byte sequences (matches `str::cmp`).
pub open spec fn bytes_cmp_spec(a: Seq<u8>, b: Seq<u8>) -> Ordering {
    bytes_cmp_from(a, b, 0)
}

/// Strict lexicographical `<` on byte sequences.
pub open spec fn bytes_lt_spec(a: Seq<u8>, b: Seq<u8>) -> bool {
    bytes_cmp_spec(a, b) == Ordering::Less
}

proof fn lemma_bytes_cmp_from_refl(a: Seq<u8>, idx: nat)
    ensures
        bytes_cmp_from(a, a, idx) == Ordering::Equal,
    decreases (if idx <= a.len() { a.len() - idx } else { 0int }),
{
    if idx < a.len() {
        lemma_bytes_cmp_from_refl(a, idx + 1);
    }
}

proof fn lemma_bytes_cmp_from_eq(a: Seq<u8>, b: Seq<u8>, idx: nat)
    requires
        idx <= a.len(),
        idx <= b.len(),
        forall|k: int| 0 <= k < idx ==> a[k] == b[k],
    ensures
        bytes_cmp_from(a, b, idx) == Ordering::Equal <==> a =~= b,
    decreases (a.len() - idx) + (b.len() - idx),
{
    if idx < a.len() && idx < b.len() {
        if a[idx as int] == b[idx as int] {
            lemma_bytes_cmp_from_eq(a, b, idx + 1);
        }
    }
}

proof fn lemma_bytes_cmp_from_antisym(a: Seq<u8>, b: Seq<u8>, idx: nat)
    ensures
        bytes_cmp_from(a, b, idx) == Ordering::Less <==>
            bytes_cmp_from(b, a, idx) == Ordering::Greater,
    decreases (if idx <= a.len() && idx <= b.len() {
        (a.len() - idx) + (b.len() - idx)
    } else {
        0int
    }),
{
    if idx < a.len() && idx < b.len() && a[idx as int] == b[idx as int] {
        lemma_bytes_cmp_from_antisym(a, b, idx + 1);
    }
}

proof fn lemma_bytes_cmp_from_trans(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>, idx: nat)
    requires
        bytes_cmp_from(a, b, idx) == Ordering::Less,
        bytes_cmp_from(b, c, idx) == Ordering::Less,
    ensures
        bytes_cmp_from(a, c, idx) == Ordering::Less,
    decreases (if idx <= a.len() && idx <= b.len() && idx <= c.len() {
        (a.len() - idx) + (b.len() - idx) + (c.len() - idx)
    } else {
        0int
    }),
{
    if idx < a.len() && idx < b.len() && idx < c.len() {
        if a[idx as int] == b[idx as int] && b[idx as int] == c[idx as int] {
            lemma_bytes_cmp_from_trans(a, b, c, idx + 1);
        }
    }
}

proof fn lemma_bytes_cmp_total_order(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        bytes_cmp_spec(a, a) == Ordering::Equal,
        (bytes_cmp_spec(a, b) == Ordering::Equal) <==> (a =~= b),
        (bytes_cmp_spec(a, b) == Ordering::Less) <==> (bytes_cmp_spec(b, a) == Ordering::Greater),
        (bytes_cmp_spec(a, b) == Ordering::Less && bytes_cmp_spec(b, c) == Ordering::Less)
            ==> bytes_cmp_spec(a, c) == Ordering::Less,
{
    lemma_bytes_cmp_from_refl(a, 0);
    lemma_bytes_cmp_from_eq(a, b, 0);
    lemma_bytes_cmp_from_antisym(a, b, 0);
    if bytes_cmp_spec(a, b) == Ordering::Less && bytes_cmp_spec(b, c) == Ordering::Less {
        lemma_bytes_cmp_from_trans(a, b, c, 0);
    }
}

fn bytes_cmp(a: &[u8], b: &[u8]) -> (res: Ordering)
    ensures
        res == bytes_cmp_spec(a@, b@),
        (res == Ordering::Equal) <==> (a@ =~= b@),
        (res == Ordering::Less) <==> bytes_lt_spec(a@, b@),
        (res == Ordering::Greater) <==> bytes_lt_spec(b@, a@),
{
    let alen = a.len();
    let blen = b.len();
    let min_len = if alen < blen { alen } else { blen };
    let mut i: usize = 0;
    while i < min_len
        invariant
            0 <= i <= min_len,
            min_len <= alen && min_len <= blen,
            min_len == (if alen < blen { alen } else { blen }),
            alen == a@.len() && blen == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
            bytes_cmp_from(a@, b@, 0) == bytes_cmp_from(a@, b@, i as nat),
        decreases min_len - i,
    {
        if a[i] < b[i] {
            proof {
                lemma_bytes_cmp_total_order(a@, b@, b@);
                lemma_bytes_cmp_total_order(b@, a@, a@);
            }
            return Ordering::Less;
        }
        if a[i] > b[i] {
            proof {
                lemma_bytes_cmp_total_order(a@, b@, b@);
                lemma_bytes_cmp_total_order(b@, a@, a@);
            }
            return Ordering::Greater;
        }
        i += 1;
    }
    let res = if alen < blen {
        Ordering::Less
    } else if alen > blen {
        Ordering::Greater
    } else {
        Ordering::Equal
    };
    proof {
        lemma_bytes_cmp_total_order(a@, b@, b@);
        lemma_bytes_cmp_total_order(b@, a@, a@);
    }
    res
}

/// Path coverage (`Registry.tla` `k \in Covers[p]`): `p` equals `k`, or `p` is a proper
/// `/`-separated prefix of `k`.
pub open spec fn spec_covers(p: SpecPath, k: SpecPath) -> bool {
    ||| p =~= k
    ||| (p.len() < k.len()
        && k[p.len() as int] == b'/'
        && k.subrange(0, p.len() as int) =~= p)
}

/// Proves the `RegistryInductive.tla` `Sizes` axioms for `spec_covers` and `Depth(p) = p.len()`.
pub proof fn lemma_covers_properties(p: SpecPath, q: SpecPath, k: SpecPath)
    ensures
        // Reflexivity: p \in Covers[p]
        spec_covers(p, p),
        // Transitivity: q \in Covers[p] /\ k \in Covers[q] => k \in Covers[p]
        (spec_covers(p, q) && spec_covers(q, k)) ==> spec_covers(p, k),
        // Strict depth along proper covers: q \in Covers[p] /\ p # q => Depth[p] < Depth[q]
        (spec_covers(p, q) && !(p =~= q)) ==> p.len() < q.len(),
        // Prefix chain totality: k \in Covers[p] /\ k \in Covers[q] => q \in Covers[p] \/ p \in Covers[q]
        (spec_covers(p, k) && spec_covers(q, k)) ==> (spec_covers(p, q) || spec_covers(q, p)),
        // Uniqueness at equal depth: k \in Covers[p] /\ k \in Covers[q] /\ p.len() == q.len() => p == q
        (spec_covers(p, k) && spec_covers(q, k) && p.len() == q.len()) ==> p =~= q,
{
    if spec_covers(p, q) && spec_covers(q, k) {
        if !(p =~= q) && !(q =~= k) {
            assert(p.len() < q.len() && q.len() < k.len());
            assert(k[p.len() as int] == q[p.len() as int]);
            assert(k.subrange(0, p.len() as int) =~= q.subrange(0, p.len() as int));
        }
    }
    if spec_covers(p, k) && spec_covers(q, k) {
        if p.len() == q.len() {
            if p.len() < k.len() {
                assert(p =~= k.subrange(0, p.len() as int));
                assert(q =~= k.subrange(0, q.len() as int));
            }
            assert(p =~= q);
        } else if p.len() < q.len() {
            assert(p.len() < k.len());
            if q.len() == k.len() {
                assert(q =~= k);
                assert(spec_covers(p, q));
            } else {
                assert(q =~= k.subrange(0, q.len() as int));
                assert(q[p.len() as int] == k[p.len() as int]);
                assert(q.subrange(0, p.len() as int) =~= k.subrange(0, p.len() as int));
                assert(spec_covers(p, q));
            }
        } else {
            assert(q.len() < p.len());
            assert(q.len() < k.len());
            if p.len() == k.len() {
                assert(p =~= k);
                assert(spec_covers(q, p));
            } else {
                assert(p =~= k.subrange(0, p.len() as int));
                assert(p[q.len() as int] == k[q.len() as int]);
                assert(p.subrange(0, q.len() as int) =~= k.subrange(0, q.len() as int));
                assert(spec_covers(q, p));
            }
        }
    }
}

/// Executable check matching `spec_covers(prefix@, key@)` in O(prefix.len()), zero allocations.
fn covers_bytes(prefix: &[u8], key: &[u8]) -> (res: bool)
    ensures
        res == spec_covers(prefix@, key@),
{
    let plen = prefix.len();
    let klen = key.len();
    if plen > klen {
        return false;
    }
    if plen < klen && key[plen] != b'/' {
        return false;
    }
    let mut i: usize = 0;
    while i < plen
        invariant
            0 <= i <= plen <= klen,
            plen == prefix@.len() && klen == key@.len(),
            plen < klen ==> key@[plen as int] == b'/',
            forall|j: int| 0 <= j < i ==> prefix@[j] == key@[j],
        decreases plen - i,
    {
        if prefix[i] != key[i] {
            return false;
        }
        i += 1;
    }
    proof {
        if plen == klen {
            assert(prefix@ =~= key@);
        } else {
            assert(key@.subrange(0, plen as int) =~= prefix@);
        }
    }
    true
}

/// One registered path, its non-empty LIFO stack of implementations, and its active call count.
struct PathEntry<I> {
    path: String,
    stack: Vec<I>,
    /// Active calls currently running against this mount point.
    active: u64,
    /// A call at this mount point ended without an answer while other calls remained active;
    /// new calls are refused and the top implementation falls back as soon as `active == 0`.
    faulty: bool,
    /// Ghost ledger identity of this mount point (erased outside Verus).
    point: Ghost<ResourceId>,
    /// Ghost ledger implementation identifiers parallel to `stack` (bottom to top).
    impl_ids: Ghost<Seq<u64>>,
    /// Ghost ledger loan generations of the active calls at this mount point.
    call_gens: Ghost<Seq<Generation>>,
}

impl<I> PathEntry<I> {
    closed spec fn path_bytes(self) -> SpecPath {
        encode_utf8(self.path@)
    }
}

/// One interface and its sorted, distinct, non-empty list of path entries.
struct InterfaceEntry<I> {
    interface: String,
    paths: Vec<PathEntry<I>>,
}

impl<I> InterfaceEntry<I> {
    closed spec fn iface_bytes(self) -> SpecPath {
        encode_utf8(self.interface@)
    }
}

/// The implementations registered across every interface, by `(interface, key)`.
pub struct Registry<I> {
    /// Per interface (sorted lexicographically), per path (sorted lexicographically), its
    /// registrations in the order they were made: the last is in effect.
    table: Vec<InterfaceEntry<I>>,
    /// Sealed after `main` returns: further `register` calls are refused.
    sealed: bool,
    /// Next monotonic ledger mount-point identity (`ResourceId`).
    next_point: ResourceId,
    /// Next monotonic ledger loan generation given to each entered call.
    next_gen: Generation,
    /// Ghost counter for distinct implementation identifiers across registrations.
    next_impl: Ghost<u64>,
}

/// Iterator over every currently active `(path, &I)` registration of one interface.
pub struct ActiveEntries<'a, I> {
    paths: &'a [PathEntry<I>],
    index: usize,
}

/// Iterator over every interface currently holding at least one registration.
pub struct Interfaces<'a, I> {
    table: &'a [InterfaceEntry<I>],
    index: usize,
}

impl<'a, I> ActiveEntries<'a, I> {
    /// Structural invariant: every entry in `paths` has a non-empty stack.
    pub closed spec fn wf(&self) -> bool {
        &&& self.index <= self.paths@.len()
        &&& forall|i: int| 0 <= i < self.paths@.len() ==> (#[trigger] self.paths@[i]).stack@.len() > 0
    }

    /// Remaining number of entries to yield.
    pub closed spec fn remaining_spec(&self) -> nat {
        if self.index <= self.paths@.len() {
            (self.paths@.len() - self.index) as nat
        } else {
            0
        }
    }

    /// Advances the iterator by one active registration.
    pub fn next_entry(&mut self) -> (res: Option<(&'a str, &'a I)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).remaining_spec() == 0 ==> res.is_none()
                && final(self).remaining_spec() == 0,
            old(self).remaining_spec() > 0 ==> res.is_some()
                && final(self).remaining_spec() == old(self).remaining_spec() - 1,
    {
        if self.index >= self.paths.len() {
            return None;
        }
        let entry = &self.paths[self.index];
        self.index += 1;
        let last_idx = entry.stack.len() - 1;
        Some((entry.path.as_str(), &entry.stack[last_idx]))
    }
}

impl<'a, I> Interfaces<'a, I> {
    /// Structural invariant.
    pub closed spec fn wf(&self) -> bool {
        self.index <= self.table@.len()
    }

    /// Remaining number of interfaces to yield.
    pub closed spec fn remaining_spec(&self) -> nat {
        if self.index <= self.table@.len() {
            (self.table@.len() - self.index) as nat
        } else {
            0
        }
    }

    /// Advances the iterator by one registered interface name.
    pub fn next_interface(&mut self) -> (res: Option<&'a str>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).remaining_spec() == 0 ==> res.is_none()
                && final(self).remaining_spec() == 0,
            old(self).remaining_spec() > 0 ==> res.is_some()
                && final(self).remaining_spec() == old(self).remaining_spec() - 1,
    {
        if self.index >= self.table.len() {
            return None;
        }
        let entry = &self.table[self.index];
        self.index += 1;
        Some(entry.interface.as_str())
    }
}

impl<I> Default for Registry<I> {
    fn default() -> (res: Self)
        ensures
            res.wf(),
            !res.sealed_spec(),
            forall|iface: SpecPath| res.view_interface(iface) =~= Map::empty(),
    {
        Self::new()
    }
}

/// Abstract per-interface path-stack table (`Registry.tla` `regTable[r]`).
pub type SpecPathTable<I> = Map<SpecPath, Seq<I>>;

/// `Registry.tla` `Resolves(T, k)`.
pub open spec fn spec_resolves<I>(t: SpecPathTable<I>, k: SpecPath) -> bool {
    exists|p: SpecPath| t.dom().contains(p) && spec_covers(p, k) && t[p].len() > 0
}

/// `Registry.tla` `IsMostSpecific(T, k, p)`.
pub open spec fn spec_is_most_specific<I>(t: SpecPathTable<I>, k: SpecPath, p: SpecPath) -> bool {
    &&& t.dom().contains(p)
    &&& spec_covers(p, k)
    &&& t[p].len() > 0
    &&& forall|q: SpecPath|
        (t.dom().contains(q) && spec_covers(q, k) && t[q].len() > 0) ==> q.len() <= p.len()
}

/// `Registry.tla` `BestPath(T, k)`.
pub open spec fn spec_best_path<I>(t: SpecPathTable<I>, k: SpecPath) -> SpecPath {
    choose|p: SpecPath| spec_is_most_specific(t, k, p)
}

/// `Registry.tla` `HasCovered(T, p)`.
pub open spec fn spec_has_covered<I>(t: SpecPathTable<I>, p: SpecPath) -> bool {
    ||| (t.dom().contains(p) && t[p].len() > 1)
    ||| (exists|q: SpecPath|
            t.dom().contains(q) && spec_covers(q, p) && !(q =~= p) && t[q].len() > 0)
}

/// `Registry.tla` `PopTop(s)`.
pub open spec fn spec_pop_top<I>(s: Seq<I>) -> Seq<I>
    recommends
        s.len() > 0,
{
    s.drop_last()
}

/// Helper for proving existence of a longest covering path (bounded above by `k.len()`).
proof fn lemma_best_path_exists_bounded<I>(
    t: SpecPathTable<I>,
    k: SpecPath,
    p0: SpecPath,
)
    requires
        t.dom().contains(p0),
        spec_covers(p0, k),
        t[p0].len() > 0,
    ensures
        exists|p: SpecPath| spec_is_most_specific(t, k, p),
    decreases k.len() - p0.len(),
{
    if forall|q: SpecPath|
        (t.dom().contains(q) && spec_covers(q, k) && t[q].len() > 0) ==> q.len() <= p0.len()
    {
        assert(spec_is_most_specific(t, k, p0));
    } else {
        let q = choose|q: SpecPath|
            t.dom().contains(q) && spec_covers(q, k) && t[q].len() > 0 && q.len() > p0.len();
        lemma_covers_properties(q, q, k);
        assert(q.len() <= k.len());
        lemma_best_path_exists_bounded(t, k, q);
    }
}

/// `RegistryProof.tla` `BestPathProp` + `BestPathUnique`.
pub proof fn lemma_best_path_prop_unique<I>(t: SpecPathTable<I>, k: SpecPath, p: SpecPath)
    requires
        spec_resolves(t, k),
    ensures
        spec_is_most_specific(t, k, spec_best_path(t, k)),
        spec_is_most_specific(t, k, p) ==> p =~= spec_best_path(t, k),
{
    let p0 = choose|p0: SpecPath| t.dom().contains(p0) && spec_covers(p0, k) && t[p0].len() > 0;
    lemma_best_path_exists_bounded(t, k, p0);
    let best = spec_best_path(t, k);
    assert(spec_is_most_specific(t, k, best));
    if spec_is_most_specific(t, k, p) {
        assert(p.len() <= best.len());
        assert(best.len() <= p.len());
        lemma_covers_properties(p, best, k);
        assert(p =~= best);
    }
}

impl<I> Registry<I> {
    /// Structural invariant for one `InterfaceEntry`'s path list: strictly sorted by byte key
    /// and every path stack is non-empty.
    closed spec fn paths_wf(paths: Seq<PathEntry<I>>) -> bool {
        &&& forall|i: int| 0 <= i < paths.len() ==> (#[trigger] paths[i]).stack@.len() > 0
        &&& forall|i: int, j: int|
            0 <= i < j < paths.len() ==>
                bytes_lt_spec(
                    (#[trigger] paths[i]).path_bytes(),
                    (#[trigger] paths[j]).path_bytes(),
                )
    }

    /// Structural order invariant of `Registry<I>`:
    /// - interfaces are strictly sorted by byte key (hence pairwise distinct),
    /// - every interface has at least one path entry,
    /// - every interface's paths are strictly sorted by byte key with non-empty stacks.
    closed spec fn order_wf(&self) -> bool {
        &&& forall|i: int| 0 <= i < self.table@.len() ==> {
            let entry = #[trigger] self.table@[i];
            &&& entry.paths@.len() > 0
            &&& Self::paths_wf(entry.paths@)
        }
        &&& forall|i: int, j: int|
            0 <= i < j < self.table@.len() ==>
                bytes_lt_spec(
                    (#[trigger] self.table@[i]).iface_bytes(),
                    (#[trigger] self.table@[j]).iface_bytes(),
                )
    }

    /// Per-entry mount-point invariant connecting active call counts and ghost ledger state.
    closed spec fn entry_mount_wf(
        e: PathEntry<I>,
        sealed: bool,
        next_point: ResourceId,
        next_gen: Generation,
    ) -> bool {
        &&& e.point@ < next_point
        &&& e.impl_ids@.len() == e.stack@.len()
        &&& e.stack@.len() <= u64::MAX
        &&& e.call_gens@.len() == e.active as nat
        &&& e.call_gens@.no_duplicates()
        &&& (e.faulty ==> e.active > 0)
        &&& (!sealed ==> e.active == 0 && !e.faulty)
        &&& forall|k: int| 0 <= k < e.call_gens@.len() ==> (#[trigger] e.call_gens@[k]) < next_gen
    }

    /// Global mount-point and ghost-ledger invariant across all entries in `self.table`.
    closed spec fn mount_wf(&self) -> bool {
        &&& forall|i: int, j: int|
            0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len() ==>
                Self::entry_mount_wf(
                    #[trigger] self.table@[i].paths@[j],
                    self.sealed,
                    self.next_point,
                    self.next_gen,
                )
        &&& forall|i1: int, j1: int, i2: int, j2: int|
            0 <= i1 < self.table@.len() && 0 <= j1 < self.table@[i1].paths@.len()
            && 0 <= i2 < self.table@.len() && 0 <= j2 < self.table@[i2].paths@.len()
            && (i1 != i2 || j1 != j2)
            ==> (#[trigger] self.table@[i1].paths@[j1]).point@
                != (#[trigger] self.table@[i2].paths@[j2]).point@
        &&& forall|i1: int, j1: int, i2: int, j2: int, k1: int, k2: int|
            0 <= i1 < self.table@.len() && 0 <= j1 < self.table@[i1].paths@.len()
            && 0 <= i2 < self.table@.len() && 0 <= j2 < self.table@[i2].paths@.len()
            && (i1 != i2 || j1 != j2)
            && 0 <= k1 < self.table@[i1].paths@[j1].call_gens@.len()
            && 0 <= k2 < self.table@[i2].paths@[j2].call_gens@.len()
            ==> (#[trigger] self.table@[i1].paths@[j1].call_gens@[k1])
                != (#[trigger] self.table@[i2].paths@[j2].call_gens@[k2])
    }

    /// Inductive structural and permission-refinement invariant of `Registry<I>`.
    pub closed spec fn wf(&self) -> bool {
        self.order_wf() && self.mount_wf()
    }

    /// Whether the registry is sealed.
    pub closed spec fn sealed_spec(&self) -> bool {
        self.sealed
    }

    /// Active call count on the exact `(interface, path)` mount point (0 if absent).
    pub closed spec fn spec_active(&self, interface: SpecPath, path: SpecPath) -> u64 {
        if exists|i: int| 0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface {
            let ii = choose|i: int|
                0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface;
            let ps = self.table@[ii].paths@;
            if exists|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path {
                let pi = choose|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path;
                ps[pi].active
            } else {
                0
            }
        } else {
            0
        }
    }

    /// Whether the exact `(interface, path)` mount point has a pending fault fallback.
    pub closed spec fn spec_faulty(&self, interface: SpecPath, path: SpecPath) -> bool {
        if exists|i: int| 0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface {
            let ii = choose|i: int|
                0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface;
            let ps = self.table@[ii].paths@;
            if exists|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path {
                let pi = choose|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path;
                ps[pi].faulty
            } else {
                false
            }
        } else {
            false
        }
    }

    /// Next monotonic ledger loan generation of this registry.
    pub closed spec fn spec_next_gen(&self) -> Generation {
        self.next_gen
    }

    /// Ghost ledger mount-point identity of `(interface, path)`.
    pub closed spec fn spec_point(&self, interface: SpecPath, path: SpecPath) -> ResourceId {
        let ii = choose|i: int|
            0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface;
        let ps = self.table@[ii].paths@;
        let pi = choose|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path;
        ps[pi].point@
    }

    proof fn lemma_entry_spec_at(&self, ii: int, pi: int)
        requires
            self.wf(),
            0 <= ii < self.table@.len(),
            0 <= pi < self.table@[ii].paths@.len(),
        ensures
            ({
                let iface = self.table@[ii].iface_bytes();
                let p = self.table@[ii].paths@[pi].path_bytes();
                &&& self.spec_active(iface, p) == self.table@[ii].paths@[pi].active
                &&& self.spec_faulty(iface, p) == self.table@[ii].paths@[pi].faulty
                &&& self.spec_point(iface, p) == self.table@[ii].paths@[pi].point@
            }),
    {
        self.lemma_ifaces_distinct();
        Self::lemma_paths_distinct(self.table@[ii].paths@);
        let iface = self.table@[ii].iface_bytes();
        let p = self.table@[ii].paths@[pi].path_bytes();
        let ci = choose|i: int|
            0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= iface;
        assert(ci == ii);
        let cp = choose|j: int|
            0 <= j < self.table@[ii].paths@.len() && self.table@[ii].paths@[j].path_bytes() =~= p;
        assert(cp == pi);
    }

    /// Abstract path-stack table for `interface` (`SpecPath -> Seq<I>`).
    pub closed spec fn view_interface(&self, interface: SpecPath) -> SpecPathTable<I> {
        if exists|i: int| 0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface {
            let ii = choose|i: int|
                0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= interface;
            let ps = self.table@[ii].paths@;
            Map::new(
                ps.map_values(|e: PathEntry<I>| e.path_bytes()).to_set(),
                |p: SpecPath| {
                    let j = choose|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= p;
                    ps[j].stack@
                },
            )
        } else {
            Map::empty()
        }
    }

    proof fn lemma_paths_distinct(paths: Seq<PathEntry<I>>)
        requires
            Self::paths_wf(paths),
        ensures
            forall|i: int, j: int|
                0 <= i < paths.len() && 0 <= j < paths.len() && i != j ==>
                    !(paths[i].path_bytes() =~= paths[j].path_bytes()),
    {
        assert forall|i: int, j: int|
            0 <= i < paths.len() && 0 <= j < paths.len() && i != j
        implies !(paths[i].path_bytes() =~= paths[j].path_bytes()) by {
            let pi = paths[i].path_bytes();
            let pj = paths[j].path_bytes();
            if i < j {
                assert(bytes_cmp_spec(pi, pj) == Ordering::Less);
                lemma_bytes_cmp_total_order(pi, pj, pj);
            } else {
                assert(bytes_cmp_spec(pj, pi) == Ordering::Less);
                lemma_bytes_cmp_total_order(pj, pi, pi);
            }
        };
    }

    proof fn lemma_ifaces_distinct(&self)
        requires
            self.wf(),
        ensures
            forall|i: int, j: int|
                0 <= i < self.table@.len() && 0 <= j < self.table@.len() && i != j ==>
                    !(self.table@[i].iface_bytes() =~= self.table@[j].iface_bytes()),
    {
        assert forall|i: int, j: int|
            0 <= i < self.table@.len() && 0 <= j < self.table@.len() && i != j
        implies !(self.table@[i].iface_bytes() =~= self.table@[j].iface_bytes()) by {
            let si = self.table@[i].iface_bytes();
            let sj = self.table@[j].iface_bytes();
            if i < j {
                assert(bytes_cmp_spec(si, sj) == Ordering::Less);
                lemma_bytes_cmp_total_order(si, sj, sj);
            } else {
                assert(bytes_cmp_spec(sj, si) == Ordering::Less);
                lemma_bytes_cmp_total_order(sj, si, si);
            }
        };
    }

    proof fn lemma_view_interface_at(&self, ii: int)
        requires
            self.wf(),
            0 <= ii < self.table@.len(),
        ensures
            ({
                let iface = self.table@[ii].iface_bytes();
                let ps = self.table@[ii].paths@;
                let t = self.view_interface(iface);
                &&& forall|p: SpecPath| #[trigger] t.dom().contains(p) <==>
                    exists|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= p
                &&& forall|j: int| 0 <= j < ps.len() ==> {
                    let p = (#[trigger] ps[j]).path_bytes();
                    &&& t.dom().contains(p)
                    &&& t[p] == ps[j].stack@
                    &&& t[p].len() > 0
                }
            }),
    {
        self.lemma_ifaces_distinct();
        let iface = self.table@[ii].iface_bytes();
        let ps = self.table@[ii].paths@;
        Self::lemma_paths_distinct(ps);
        let chosen = choose|i: int|
            0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= iface;
        assert(chosen == ii);
        let t = self.view_interface(iface);
        let keys = ps.map_values(|e: PathEntry<I>| e.path_bytes());
        assert forall|p: SpecPath| #[trigger] t.dom().contains(p) <==>
            exists|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= p
        by {
            if t.dom().contains(p) {
                let j = choose|j: int| 0 <= j < keys.len() && keys[j] == p;
                assert(ps[j].path_bytes() =~= p);
            }
            if exists|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= p {
                let j = choose|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= p;
                assert(keys[j] == p);
                assert(keys.contains(p));
                assert(t.dom().contains(p));
            }
        };
        assert forall|j: int| 0 <= j < ps.len() implies {
            let p = (#[trigger] ps[j]).path_bytes();
            &&& t.dom().contains(p)
            &&& t[p] == ps[j].stack@
            &&& t[p].len() > 0
        } by {
            let p = ps[j].path_bytes();
            assert(keys[j] == p);
            assert(keys.contains(p));
            assert(t.dom().contains(p));
            let k = choose|k: int| 0 <= k < ps.len() && ps[k].path_bytes() =~= p;
            assert(k == j);
            assert(t[p] == ps[j].stack@);
        };
    }

    /// An empty, unsealed table.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            !res.sealed_spec(),
            res.spec_next_gen() == 0,
            forall|iface: SpecPath| res.view_interface(iface) =~= Map::empty(),
    {
        Self {
            table: Vec::new(),
            sealed: false,
            next_point: 0,
            next_gen: 0,
            next_impl: Ghost(0u64),
        }
    }

    fn find_interface(&self, interface: &[u8]) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            match res {
                Some(idx) => {
                    &&& (idx as int) < self.table@.len()
                    &&& self.table@[idx as int].iface_bytes() =~= interface@
                }
                None => forall|i: int| 0 <= i < self.table@.len() ==>
                    !(self.table@[i].iface_bytes() =~= interface@),
            },
    {
        let (idx, found) = self.find_interface_pos(interface);
        if found {
            Some(idx)
        } else {
            proof {
                assert forall|i: int| 0 <= i < self.table@.len() implies
                    !(self.table@[i].iface_bytes() =~= interface@)
                by {
                    if i < idx {
                        lemma_bytes_cmp_total_order(
                            self.table@[i].iface_bytes(),
                            interface@,
                            interface@,
                        );
                    } else if i == idx {
                        lemma_bytes_cmp_total_order(
                            interface@,
                            self.table@[idx as int].iface_bytes(),
                            self.table@[idx as int].iface_bytes(),
                        );
                    } else {
                        lemma_bytes_cmp_total_order(
                            interface@,
                            self.table@[idx as int].iface_bytes(),
                            self.table@[i].iface_bytes(),
                        );
                        lemma_bytes_cmp_total_order(
                            interface@,
                            self.table@[i].iface_bytes(),
                            self.table@[i].iface_bytes(),
                        );
                    }
                };
            }
            None
        }
    }

    fn find_best_path_in(paths: &[PathEntry<I>], key: &[u8]) -> (res: Option<usize>)
        requires
            Self::paths_wf(paths@),
        ensures
            match res {
                Some(idx) => {
                    &&& (idx as int) < paths@.len()
                    &&& spec_covers(paths@[idx as int].path_bytes(), key@)
                    &&& forall|j: int|
                        0 <= j < paths@.len() && spec_covers((#[trigger] paths@[j]).path_bytes(), key@)
                    ==> paths@[j].path_bytes().len() <= paths@[idx as int].path_bytes().len()
                }
                None => forall|j: int|
                    0 <= j < paths@.len() ==> !spec_covers((#[trigger] paths@[j]).path_bytes(), key@),
            },
    {
        let n = paths.len();
        let mut best: Option<usize> = None;
        let mut best_len: usize = 0;
        let mut i: usize = 0;
        while i < n
            invariant
                Self::paths_wf(paths@),
                0 <= i <= n,
                n == paths@.len(),
                match best {
                    None => forall|j: int|
                        0 <= j < i ==> !spec_covers((#[trigger] paths@[j]).path_bytes(), key@),
                    Some(b) => {
                        &&& (b as int) < i
                        &&& best_len as int == paths@[b as int].path_bytes().len()
                        &&& spec_covers(paths@[b as int].path_bytes(), key@)
                        &&& forall|j: int|
                            0 <= j < i && spec_covers((#[trigger] paths@[j]).path_bytes(), key@)
                        ==> paths@[j].path_bytes().len() <= best_len as int
                    }
                },
            decreases n - i,
        {
            let cand = str_bytes(paths[i].path.as_str());
            let clen = cand.len();
            let worth_checking = match best {
                None => true,
                Some(_) => clen > best_len,
            };
            if worth_checking && covers_bytes(cand, key) {
                best = Some(i);
                best_len = clen;
            }
            i += 1;
        }
        best
    }

    fn find_interface_pos(&self, iface_bytes: &[u8]) -> (res: (usize, bool))
        requires
            self.wf(),
        ensures
            res.0 <= self.table@.len(),
            forall|k: int| 0 <= k < res.0 ==>
                bytes_lt_spec(self.table@[k].iface_bytes(), iface_bytes@),
            res.1 ==> (res.0 as int) < self.table@.len()
                && self.table@[res.0 as int].iface_bytes() =~= iface_bytes@,
            !res.1 && (res.0 as int) < self.table@.len() ==>
                bytes_lt_spec(iface_bytes@, self.table@[res.0 as int].iface_bytes()),
    {
        let mut lo: usize = 0;
        let mut hi: usize = self.table.len();
        while lo < hi
            invariant
                self.wf(),
                0 <= lo <= hi <= self.table@.len(),
                forall|k: int| 0 <= k < lo ==>
                    bytes_lt_spec(self.table@[k].iface_bytes(), iface_bytes@),
                forall|k: int| hi <= k < self.table@.len() ==>
                    bytes_lt_spec(iface_bytes@, self.table@[k].iface_bytes()),
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            match bytes_cmp(str_bytes(self.table[mid].interface.as_str()), iface_bytes) {
                Ordering::Less => {
                    proof {
                        assert forall|k: int| 0 <= k < mid + 1 implies
                            bytes_lt_spec(self.table@[k].iface_bytes(), iface_bytes@)
                        by {
                            if k < mid {
                                lemma_bytes_cmp_total_order(
                                    self.table@[k].iface_bytes(),
                                    self.table@[mid as int].iface_bytes(),
                                    iface_bytes@,
                                );
                            }
                        };
                    }
                    lo = mid + 1;
                }
                Ordering::Equal => {
                    proof {
                        assert forall|k: int| 0 <= k < mid implies
                            bytes_lt_spec(self.table@[k].iface_bytes(), iface_bytes@)
                        by {
                            assert(self.table@[mid as int].iface_bytes() =~= iface_bytes@);
                        };
                    }
                    return (mid, true);
                }
                Ordering::Greater => {
                    proof {
                        assert forall|k: int| mid <= k < self.table@.len() implies
                            bytes_lt_spec(iface_bytes@, self.table@[k].iface_bytes())
                        by {
                            if k > mid {
                                lemma_bytes_cmp_total_order(
                                    iface_bytes@,
                                    self.table@[mid as int].iface_bytes(),
                                    self.table@[k].iface_bytes(),
                                );
                            }
                        };
                    }
                    hi = mid;
                }
            }
        }
        (lo, false)
    }

    fn find_path_pos(paths: &[PathEntry<I>], key_bytes: &[u8]) -> (res: (usize, bool))
        requires
            Self::paths_wf(paths@),
        ensures
            res.0 <= paths@.len(),
            forall|k: int| 0 <= k < res.0 ==>
                bytes_lt_spec(paths@[k].path_bytes(), key_bytes@),
            res.1 ==> (res.0 as int) < paths@.len()
                && paths@[res.0 as int].path_bytes() =~= key_bytes@,
            !res.1 && (res.0 as int) < paths@.len() ==>
                bytes_lt_spec(key_bytes@, paths@[res.0 as int].path_bytes()),
    {
        let mut lo: usize = 0;
        let mut hi: usize = paths.len();
        while lo < hi
            invariant
                Self::paths_wf(paths@),
                0 <= lo <= hi <= paths@.len(),
                forall|k: int| 0 <= k < lo ==>
                    bytes_lt_spec(paths@[k].path_bytes(), key_bytes@),
                forall|k: int| hi <= k < paths@.len() ==>
                    bytes_lt_spec(key_bytes@, paths@[k].path_bytes()),
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            match bytes_cmp(str_bytes(paths[mid].path.as_str()), key_bytes) {
                Ordering::Less => {
                    proof {
                        assert forall|k: int| 0 <= k < mid + 1 implies
                            bytes_lt_spec(paths@[k].path_bytes(), key_bytes@)
                        by {
                            if k < mid {
                                lemma_bytes_cmp_total_order(
                                    paths@[k].path_bytes(),
                                    paths@[mid as int].path_bytes(),
                                    key_bytes@,
                                );
                            }
                        };
                    }
                    lo = mid + 1;
                }
                Ordering::Equal => {
                    proof {
                        assert forall|k: int| 0 <= k < mid implies
                            bytes_lt_spec(paths@[k].path_bytes(), key_bytes@)
                        by {
                            assert(paths@[mid as int].path_bytes() =~= key_bytes@);
                        };
                    }
                    return (mid, true);
                }
                Ordering::Greater => {
                    proof {
                        assert forall|k: int| mid <= k < paths@.len() implies
                            bytes_lt_spec(key_bytes@, paths@[k].path_bytes())
                        by {
                            if k > mid {
                                lemma_bytes_cmp_total_order(
                                    key_bytes@,
                                    paths@[mid as int].path_bytes(),
                                    paths@[k].path_bytes(),
                                );
                            }
                        };
                    }
                    hi = mid;
                }
            }
        }
        (lo, false)
    }

    /// Seals the table once `main` has finished registering implementations.
    pub fn seal(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec(),
            final(self).spec_next_gen() == old(self).spec_next_gen(),
            forall|iface: SpecPath|
                final(self).view_interface(iface) =~= old(self).view_interface(iface),
            reachable(old(self).abstraction(), final(self).abstraction()),
    {
        self.sealed = true;
        proof {
            Self::lemma_same_slots_reachable(old(self), self);
        }
    }

    /// Whether the table is sealed against further registrations.
    pub fn is_sealed(&self) -> (res: bool)
        ensures
            res == self.sealed_spec(),
    {
        self.sealed
    }

    /// Number of active calls currently running against the covering mount point for
    /// `(interface, key)`, or `0` if nothing resolves.
    pub fn active_calls(&self, interface: &str, key: &str) -> (res: u64)
        requires
            self.wf(),
        ensures
            ({
                let iface = interface.spec_bytes();
                let t = self.view_interface(iface);
                let k = key.spec_bytes();
                if spec_resolves(t, k) {
                    res == self.spec_active(iface, spec_best_path(t, k))
                } else {
                    res == 0
                }
            }),
    {
        let ii = match self.find_interface(interface.as_bytes()) {
            Some(idx) => idx,
            None => return 0,
        };
        proof {
            self.lemma_view_interface_at(ii as int);
        }
        let paths = self.table[ii].paths.as_slice();
        let pi = match Self::find_best_path_in(paths, key.as_bytes()) {
            Some(idx) => idx,
            None => return 0,
        };
        proof {
            let iface = interface.spec_bytes();
            let t = self.view_interface(iface);
            let k = key.spec_bytes();
            let p = paths@[pi as int].path_bytes();
            assert(spec_resolves(t, k));
            assert(spec_is_most_specific(t, k, p));
            lemma_best_path_prop_unique(t, k, p);
            assert(p =~= spec_best_path(t, k));
            self.lemma_entry_spec_at(ii as int, pi as int);
        }
        paths[pi].active
    }

    /// Whether another registration lies beneath the implementation currently covering
    /// `(interface, key)` — either an earlier registration at the same path or a shorter prefix
    /// path covering it.
    pub fn has_covered(&self, interface: &str, key: &str) -> (res: bool)
        requires
            self.wf(),
        ensures
            ({
                let t = self.view_interface(interface.spec_bytes());
                let k = key.spec_bytes();
                res == (spec_resolves(t, k) && spec_has_covered(t, spec_best_path(t, k)))
            }),
    {
        let ii = match self.find_interface(interface.as_bytes()) {
            Some(idx) => idx,
            None => return false,
        };
        proof {
            self.lemma_view_interface_at(ii as int);
        }
        let paths = self.table[ii].paths.as_slice();
        let pi = match Self::find_best_path_in(paths, key.as_bytes()) {
            Some(idx) => idx,
            None => return false,
        };
        let ghost t = self.view_interface(interface.spec_bytes());
        let ghost k = key.spec_bytes();
        let ghost best = paths@[pi as int].path_bytes();
        proof {
            assert(spec_resolves(t, k));
            assert(spec_is_most_specific(t, k, best));
            lemma_best_path_prop_unique(t, k, best);
            assert(best =~= spec_best_path(t, k));
        }
        if paths[pi].stack.len() > 1 {
            return true;
        }
        let target = str_bytes(paths[pi].path.as_str());
        let n = paths.len();
        let mut j: usize = 0;
        while j < n
            invariant
                self.wf(),
                (ii as int) < self.table@.len(),
                paths@ == self.table@[ii as int].paths@,
                t == self.view_interface(interface.spec_bytes()),
                k == key.spec_bytes(),
                spec_resolves(t, k),
                best =~= spec_best_path(t, k),
                self.table@[ii as int].iface_bytes() =~= interface.spec_bytes(),
                Self::paths_wf(paths@),
                0 <= j <= n,
                n == paths@.len(),
                (pi as int) < n,
                target@ == best,
                best == paths@[pi as int].path_bytes(),
                forall|m: int|
                    0 <= m < j && m != pi ==> !spec_covers((#[trigger] paths@[m]).path_bytes(), best),
            decreases n - j,
        {
            if j != pi && covers_bytes(str_bytes(paths[j].path.as_str()), target) {
                proof {
                    self.lemma_view_interface_at(ii as int);
                    Self::lemma_paths_distinct(paths@);
                    let q = paths@[j as int].path_bytes();
                    assert(t.dom().contains(q));
                    assert(spec_covers(q, best));
                    assert(!(q =~= best));
                    assert(t[q].len() > 0);
                    assert(spec_has_covered(t, best));
                }
                return true;
            }
            j += 1;
        }
        proof {
            assert(!spec_has_covered(t, best)) by {
                if spec_has_covered(t, best) {
                    if !(t.dom().contains(best) && t[best].len() > 1) {
                        let q = choose|q: SpecPath|
                            t.dom().contains(q) && spec_covers(q, best) && !(q =~= best)
                                && t[q].len() > 0;
                        let m = choose|m: int|
                            0 <= m < paths@.len() && paths@[m].path_bytes() =~= q;
                        assert(m != pi);
                        assert(spec_covers(paths@[m].path_bytes(), best));
                    }
                }
            };
        }
        false
    }

    /// The implementation in effect for `(interface, key)` together with the path it was
    /// registered at: the latest registration at the most specific path that covers `key`.
    pub fn resolve_with_path<'a>(&'a self, interface: &str, key: &str) -> (res: Option<(&'a str, &'a I)>)
        requires
            self.wf(),
        ensures
            ({
                let t = self.view_interface(interface.spec_bytes());
                let k = key.spec_bytes();
                match res {
                    Some((p, imp)) => {
                        &&& spec_resolves(t, k)
                        &&& p.spec_bytes() =~= spec_best_path(t, k)
                        &&& *imp == t[p.spec_bytes()].last()
                    }
                    None => !spec_resolves(t, k),
                }
            }),
    {
        let ii = match self.find_interface(interface.as_bytes()) {
            Some(idx) => idx,
            None => return None,
        };
        proof {
            self.lemma_view_interface_at(ii as int);
        }
        let paths = self.table[ii].paths.as_slice();
        let pi = match Self::find_best_path_in(paths, key.as_bytes()) {
            Some(idx) => idx,
            None => return None,
        };
        let entry = &paths[pi];
        let last_idx = entry.stack.len() - 1;
        proof {
            let t = self.view_interface(interface.spec_bytes());
            let k = key.spec_bytes();
            let p = entry.path_bytes();
            assert(t.dom().contains(p));
            assert(spec_covers(p, k));
            assert(t[p].len() > 0);
            assert(spec_resolves(t, k));
            assert(spec_is_most_specific(t, k, p));
            lemma_best_path_prop_unique(t, k, p);
            assert(p =~= spec_best_path(t, k));
            assert(entry.stack@[last_idx as int] == t[p].last());
        }
        Some((entry.path.as_str(), &entry.stack[last_idx]))
    }

    /// The implementation in effect for `(interface, key)`.
    pub fn resolve(&self, interface: &str, key: &str) -> (res: Option<&I>)
        requires
            self.wf(),
        ensures
            ({
                let t = self.view_interface(interface.spec_bytes());
                let k = key.spec_bytes();
                match res {
                    Some(imp) => {
                        &&& spec_resolves(t, k)
                        &&& *imp == t[spec_best_path(t, k)].last()
                    }
                    None => !spec_resolves(t, k),
                }
            }),
    {
        match self.resolve_with_path(interface, key) {
            Some((_, imp)) => Some(imp),
            None => None,
        }
    }

    proof fn lemma_update_top_one(pre: &Registry<I>, post: &Registry<I>, ii: int, pi: int)
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            post.table@.len() == pre.table@.len(),
            post.sealed == pre.sealed,
            post.next_point == pre.next_point,
            post.next_gen == pre.next_gen,
            forall|a: int| 0 <= a < pre.table@.len() && a != ii ==> post.table@[a] == pre.table@[a],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|b: int| 0 <= b < pre.table@[ii].paths@.len() && b != pi ==>
                post.table@[ii].paths@[b] == pre.table@[ii].paths@[b],
            post.table@[ii].paths@[pi].path == pre.table@[ii].paths@[pi].path,
            post.table@[ii].paths@[pi].stack@.len() == pre.table@[ii].paths@[pi].stack@.len(),
            post.table@[ii].paths@[pi].active == pre.table@[ii].paths@[pi].active,
            post.table@[ii].paths@[pi].faulty == pre.table@[ii].paths@[pi].faulty,
            post.table@[ii].paths@[pi].point == pre.table@[ii].paths@[pi].point,
            post.table@[ii].paths@[pi].impl_ids == pre.table@[ii].paths@[pi].impl_ids,
            post.table@[ii].paths@[pi].call_gens == pre.table@[ii].paths@[pi].call_gens,
            forall|c: int| 0 <= c < pre.table@[ii].paths@[pi].stack@.len() - 1 ==>
                post.table@[ii].paths@[pi].stack@[c] == pre.table@[ii].paths@[pi].stack@[c],
        ensures
            post.wf(),
            post.sealed_spec() == pre.sealed_spec(),
            ({
                let iface = pre.table@[ii].iface_bytes();
                let p = pre.table@[ii].paths@[pi].path_bytes();
                let new_top = post.table@[ii].paths@[pi].stack@.last();
                &&& post.view_interface(iface) =~= pre.view_interface(iface).insert(
                    p,
                    pre.view_interface(iface)[p].drop_last().push(new_top),
                )
                &&& forall|other: SpecPath| !(other =~= iface) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        assert(post.order_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
            assert forall|a: int, b: int| 0 <= a < b < post.table@[ii].paths@.len() implies
                bytes_lt_spec(
                    (#[trigger] post.table@[ii].paths@[a]).path_bytes(),
                    (#[trigger] post.table@[ii].paths@[b]).path_bytes(),
                )
            by {
                assert(post.table@[ii].paths@[a].path_bytes() == pre.table@[ii].paths@[a].path_bytes());
                assert(post.table@[ii].paths@[b].path_bytes() == pre.table@[ii].paths@[b].path_bytes());
            };
            assert(Self::paths_wf(post.table@[ii].paths@));
            assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
                bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
            by {
                assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
                assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
            };
        };
        assert(post.mount_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::mount_wf);
            assert forall|i: int, j: int|
                0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
            implies Self::entry_mount_wf(
                #[trigger] post.table@[i].paths@[j],
                post.sealed,
                post.next_point,
                post.next_gen,
            ) by {
                assert(Self::entry_mount_wf(
                    pre.table@[i].paths@[j],
                    pre.sealed,
                    pre.next_point,
                    pre.next_gen,
                ));
            };
            assert forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                implies (#[trigger] post.table@[i1].paths@[j1]).point@
                    != (#[trigger] post.table@[i2].paths@[j2]).point@
            by {
                assert(post.table@[i1].paths@[j1].point@ == pre.table@[i1].paths@[j1].point@);
                assert(post.table@[i2].paths@[j2].point@ == pre.table@[i2].paths@[j2].point@);
            };
            assert forall|i1: int, j1: int, i2: int, j2: int, k1: int, k2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                && 0 <= k1 < post.table@[i1].paths@[j1].call_gens@.len()
                && 0 <= k2 < post.table@[i2].paths@[j2].call_gens@.len()
                implies (#[trigger] post.table@[i1].paths@[j1].call_gens@[k1])
                    != (#[trigger] post.table@[i2].paths@[j2].call_gens@[k2])
            by {
                assert(post.table@[i1].paths@[j1].call_gens@ == pre.table@[i1].paths@[j1].call_gens@);
                assert(post.table@[i2].paths@[j2].call_gens@ == pre.table@[i2].paths@[j2].call_gens@);
            };
        };
        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface = pre.table@[ii].iface_bytes();
        let p = pre.table@[ii].paths@[pi].path_bytes();
        let new_top = post.table@[ii].paths@[pi].stack@.last();
        assert(post.table@[ii].paths@[pi].stack@ =~=
            pre.table@[ii].paths@[pi].stack@.drop_last().push(new_top));
        assert(post.view_interface(iface) =~= pre.view_interface(iface).insert(
            p,
            pre.view_interface(iface)[p].drop_last().push(new_top),
        ));
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    proof fn lemma_update_top_forall(&self, ii: int, pi: int)
        requires
            self.wf(),
            0 <= ii < self.table@.len(),
            0 <= pi < self.table@[ii].paths@.len(),
        ensures
            forall|post: Registry<I>|
                #[trigger] post.table@.len() == self.table@.len()
                && post.sealed == self.sealed
                && post.next_point == self.next_point
                && post.next_gen == self.next_gen
                && (forall|a: int| 0 <= a < self.table@.len() && a != ii ==>
                    post.table@[a] == self.table@[a])
                && post.table@[ii].interface == self.table@[ii].interface
                && post.table@[ii].paths@.len() == self.table@[ii].paths@.len()
                && (forall|b: int| 0 <= b < self.table@[ii].paths@.len() && b != pi ==>
                    post.table@[ii].paths@[b] == self.table@[ii].paths@[b])
                && post.table@[ii].paths@[pi].path == self.table@[ii].paths@[pi].path
                && post.table@[ii].paths@[pi].stack@.len() == self.table@[ii].paths@[pi].stack@.len()
                && post.table@[ii].paths@[pi].active == self.table@[ii].paths@[pi].active
                && post.table@[ii].paths@[pi].faulty == self.table@[ii].paths@[pi].faulty
                && post.table@[ii].paths@[pi].point == self.table@[ii].paths@[pi].point
                && post.table@[ii].paths@[pi].impl_ids == self.table@[ii].paths@[pi].impl_ids
                && post.table@[ii].paths@[pi].call_gens == self.table@[ii].paths@[pi].call_gens
                && (forall|c: int| 0 <= c < self.table@[ii].paths@[pi].stack@.len() - 1 ==>
                    post.table@[ii].paths@[pi].stack@[c] == self.table@[ii].paths@[pi].stack@[c])
            ==> {
                let iface = self.table@[ii].iface_bytes();
                let p = self.table@[ii].paths@[pi].path_bytes();
                let new_top = post.table@[ii].paths@[pi].stack@.last();
                &&& post.wf()
                &&& post.sealed_spec() == self.sealed_spec()
                &&& post.view_interface(iface) =~= self.view_interface(iface).insert(
                    p,
                    self.view_interface(iface)[p].drop_last().push(new_top),
                )
                &&& forall|other: SpecPath| !(other =~= iface) ==>
                    post.view_interface(other) =~= self.view_interface(other)
            },
    {
        assert forall|post: Registry<I>|
            #[trigger] post.table@.len() == self.table@.len()
            && post.sealed == self.sealed
            && post.next_point == self.next_point
            && post.next_gen == self.next_gen
            && (forall|a: int| 0 <= a < self.table@.len() && a != ii ==>
                post.table@[a] == self.table@[a])
            && post.table@[ii].interface == self.table@[ii].interface
            && post.table@[ii].paths@.len() == self.table@[ii].paths@.len()
            && (forall|b: int| 0 <= b < self.table@[ii].paths@.len() && b != pi ==>
                post.table@[ii].paths@[b] == self.table@[ii].paths@[b])
            && post.table@[ii].paths@[pi].path == self.table@[ii].paths@[pi].path
            && post.table@[ii].paths@[pi].stack@.len() == self.table@[ii].paths@[pi].stack@.len()
            && post.table@[ii].paths@[pi].active == self.table@[ii].paths@[pi].active
            && post.table@[ii].paths@[pi].faulty == self.table@[ii].paths@[pi].faulty
            && post.table@[ii].paths@[pi].point == self.table@[ii].paths@[pi].point
            && post.table@[ii].paths@[pi].impl_ids == self.table@[ii].paths@[pi].impl_ids
            && post.table@[ii].paths@[pi].call_gens == self.table@[ii].paths@[pi].call_gens
            && (forall|c: int| 0 <= c < self.table@[ii].paths@[pi].stack@.len() - 1 ==>
                post.table@[ii].paths@[pi].stack@[c] == self.table@[ii].paths@[pi].stack@[c])
        implies {
            let iface = self.table@[ii].iface_bytes();
            let p = self.table@[ii].paths@[pi].path_bytes();
            let new_top = post.table@[ii].paths@[pi].stack@.last();
            &&& post.wf()
            &&& post.sealed_spec() == self.sealed_spec()
            &&& post.view_interface(iface) =~= self.view_interface(iface).insert(
                p,
                self.view_interface(iface)[p].drop_last().push(new_top),
            )
            &&& forall|other: SpecPath| !(other =~= iface) ==>
                post.view_interface(other) =~= self.view_interface(other)
        } by {
            Self::lemma_update_top_one(self, &post, ii, pi);
        };
    }

    /// Mutable access to the implementation in effect for `(interface, key)` while no call is
    /// active on its mount point.
    pub fn resolve_mut(&mut self, interface: &str, key: &str) -> (res: Option<&mut I>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            ({
                let iface = interface.spec_bytes();
                let t = old(self).view_interface(iface);
                let k = key.spec_bytes();
                match res {
                    Some(imp) => {
                        let best = spec_best_path(t, k);
                        &&& spec_resolves(t, k)
                        &&& old(self).spec_active(iface, best) == 0
                        &&& *imp == t[best].last()
                        &&& final(self).view_interface(iface) =~=
                            t.insert(best, t[best].drop_last().push(*final(imp)))
                        &&& forall|other: SpecPath| !(other =~= iface) ==>
                            final(self).view_interface(other) =~= old(self).view_interface(other)
                    }
                    None => {
                        &&& (!spec_resolves(t, k)
                            || old(self).spec_active(iface, spec_best_path(t, k)) > 0)
                        &&& forall|any_i: SpecPath|
                            final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
                    }
                }
            }),
    {
        let ii = match self.find_interface(interface.as_bytes()) {
            Some(idx) => idx,
            None => return None,
        };
        proof {
            self.lemma_view_interface_at(ii as int);
        }
        let pi = match Self::find_best_path_in(self.table[ii].paths.as_slice(), key.as_bytes()) {
            Some(idx) => idx,
            None => return None,
        };
        proof {
            let iface = interface.spec_bytes();
            let t = self.view_interface(iface);
            let k = key.spec_bytes();
            let p = self.table@[ii as int].paths@[pi as int].path_bytes();
            assert(spec_resolves(t, k));
            assert(spec_is_most_specific(t, k, p));
            lemma_best_path_prop_unique(t, k, p);
            self.lemma_entry_spec_at(ii as int, pi as int);
        }
        if self.table[ii].paths[pi].active > 0 {
            return None;
        }
        let last_idx = self.table[ii].paths[pi].stack.len() - 1;
        proof {
            self.lemma_update_top_forall(ii as int, pi as int);
        }
        Some(&mut self.table[ii].paths[pi].stack[last_idx])
    }

    /// Every currently active registration of `interface`, by path in sorted order.
    pub fn all<'a>(&'a self, interface: &str) -> (res: ActiveEntries<'a, I>)
        requires
            self.wf(),
        ensures
            res.wf(),
    {
        match self.find_interface(interface.as_bytes()) {
            Some(ii) => ActiveEntries {
                paths: self.table[ii].paths.as_slice(),
                index: 0,
            },
            None => ActiveEntries {
                paths: &[],
                index: 0,
            },
        }
    }

    /// Every interface currently holding at least one registration, in sorted order.
    pub fn interfaces<'a>(&'a self) -> (res: Interfaces<'a, I>)
        requires
            self.wf(),
        ensures
            res.wf(),
    {
        Interfaces {
            table: self.table.as_slice(),
            index: 0,
        }
    }
}

/// Core R5 lemma: popping the top entry of `best` preserves resolution for every key `x`
/// unless `best` was `x`'s most specific covering path and covered nothing beneath it.
pub proof fn lemma_pop_table_r5<I>(
    old_t: SpecPathTable<I>,
    new_t: SpecPathTable<I>,
    best: SpecPath,
)
    requires
        old_t.dom().contains(best),
        old_t[best].len() > 0,
        if old_t[best].len() > 1 {
            new_t =~= old_t.insert(best, spec_pop_top(old_t[best]))
        } else {
            new_t =~= old_t.remove(best)
        } || new_t =~= old_t.insert(best, spec_pop_top(old_t[best])),
    ensures
        forall|x: SpecPath| spec_resolves(old_t, x) ==> (
            spec_resolves(new_t, x)
            || (spec_best_path(old_t, x) =~= best && !spec_has_covered(old_t, best))
        ),
{
    assert forall|x: SpecPath| spec_resolves(old_t, x) implies (
        spec_resolves(new_t, x)
        || (spec_best_path(old_t, x) =~= best && !spec_has_covered(old_t, best))
    ) by {
        lemma_best_path_prop_unique(old_t, x, best);
        let bx = spec_best_path(old_t, x);
        if !(bx =~= best) {
            assert(new_t.dom().contains(bx));
            assert(new_t[bx] == old_t[bx]);
            assert(new_t[bx].len() > 0);
            assert(spec_covers(bx, x));
            assert(spec_resolves(new_t, x));
        } else if old_t[best].len() > 1 {
            assert(new_t.dom().contains(best));
            assert(new_t[best].len() == old_t[best].len() - 1);
            assert(new_t[best].len() > 0);
            assert(spec_covers(best, x));
            assert(spec_resolves(new_t, x));
        } else if spec_has_covered(old_t, best) {
            let q = choose|q: SpecPath|
                old_t.dom().contains(q) && spec_covers(q, best) && !(q =~= best) && old_t[q].len() > 0;
            lemma_covers_properties(q, best, x);
            assert(spec_covers(q, x));
            assert(new_t.dom().contains(q));
            assert(new_t[q] == old_t[q]);
            assert(spec_resolves(new_t, x));
        }
    };
}

// ===========================================================================
// `Binding<T>`: step-boundary prepare -> switch -> trial -> commit / rollback
// ===========================================================================

/// Exclusive update phase beside `Binding::serving`: structurally prevents a binding from
/// holding both a prepared candidate and a trial-kept fallback simultaneously.
#[derive(Debug)]
enum BindingPhase<T> {
    Idle,
    Prepared(T),
    Trial { kept: T },
}

/// What a key is bound to over an update: the side that serves, the side prepared beside it,
/// and, during a trial, the earlier side kept for a rollback.
///
/// ```text
/// prepare -> switch -> trial -> commit or rollback
/// ```
///
/// The caller switches at a step boundary: every call of one step sees one side (R3).
#[derive(Debug)]
pub struct Binding<T> {
    serving: T,
    phase: BindingPhase<T>,
}

impl<T> Binding<T> {
    /// Spec view of the serving side.
    pub closed spec fn serving_spec(&self) -> T {
        self.serving
    }

    /// Spec view of the prepared side.
    pub closed spec fn prepared_spec(&self) -> Option<T> {
        match self.phase {
            BindingPhase::Prepared(p) => Some(p),
            _ => None,
        }
    }

    /// Spec view of the kept side (present while on trial).
    pub closed spec fn kept_spec(&self) -> Option<T> {
        match self.phase {
            BindingPhase::Trial { kept } => Some(kept),
            _ => None,
        }
    }

    /// A binding that serves `serving`.
    pub fn new(serving: T) -> (res: Self)
        ensures
            res.serving_spec() == serving,
            res.prepared_spec().is_none(),
            res.kept_spec().is_none(),
    {
        Self {
            serving,
            phase: BindingPhase::Idle,
        }
    }

    /// The side that serves.
    pub fn serving(&self) -> (res: &T)
        ensures
            *res == self.serving_spec(),
    {
        &self.serving
    }

    /// The side that serves, to call it.
    pub fn serving_mut(&mut self) -> (res: &mut T)
        ensures
            *res == old(self).serving_spec(),
            final(self).serving_spec() == *final(res),
            final(self).prepared_spec() == old(self).prepared_spec(),
            final(self).kept_spec() == old(self).kept_spec(),
    {
        &mut self.serving
    }

    /// The side prepared beside the serving one, if any.
    pub fn prepared(&self) -> (res: Option<&T>)
        ensures
            match res {
                Some(p) => self.prepared_spec() == Some(*p),
                None => self.prepared_spec().is_none(),
            },
    {
        match &self.phase {
            BindingPhase::Prepared(p) => Some(p),
            _ => None,
        }
    }

    /// The prepared side, to call it while it prepares.
    pub fn prepared_mut(&mut self) -> (res: Option<&mut T>)
        ensures
            final(self).serving_spec() == old(self).serving_spec(),
            final(self).kept_spec() == old(self).kept_spec(),
            match old(self).prepared_spec() {
                None => res.is_none() && final(self).prepared_spec().is_none(),
                Some(p) => res.is_some()
                    && *res.unwrap() == p
                    && final(self).prepared_spec() == Some(*final(res.unwrap())),
            },
    {
        match &mut self.phase {
            BindingPhase::Prepared(p) => Some(p),
            _ => None,
        }
    }

    /// The side a trial keeps for its rollback, if one is on trial.
    pub fn kept(&self) -> (res: Option<&T>)
        ensures
            match res {
                Some(k) => self.kept_spec() == Some(*k),
                None => self.kept_spec().is_none(),
            },
    {
        match &self.phase {
            BindingPhase::Trial { kept } => Some(kept),
            _ => None,
        }
    }

    /// Whether a side is on trial.
    pub fn on_trial(&self) -> (res: bool)
        ensures
            res == self.kept_spec().is_some(),
    {
        matches!(self.phase, BindingPhase::Trial { .. })
    }

    /// Prepares `next` beside the serving side; a side prepared earlier and never switched to is
    /// dropped and returned. While on trial, a new candidate is refused and `Some(next)` is
    /// returned without changing the binding.
    pub fn prepare(&mut self, next: T) -> (res: Option<T>)
        ensures
            final(self).serving_spec() == old(self).serving_spec(),
            final(self).kept_spec() == old(self).kept_spec(),
            if old(self).kept_spec().is_some() {
                res == Some(next) && final(self).prepared_spec().is_none()
            } else {
                res == old(self).prepared_spec() && final(self).prepared_spec() == Some(next)
            },
    {
        if matches!(self.phase, BindingPhase::Trial { .. }) {
            return Some(next);
        }
        let mut slot = BindingPhase::Prepared(next);
        core::mem::swap(&mut self.phase, &mut slot);
        match slot {
            BindingPhase::Prepared(prev) => Some(prev),
            _ => None,
        }
    }

    /// At a step boundary: the prepared side serves, and the side that served is kept until the
    /// commit. Returns whether a side was prepared; a binding on trial does not switch again.
    pub fn switch(&mut self) -> (res: bool)
        ensures
            if old(self).kept_spec().is_none() && old(self).prepared_spec().is_some() {
                &&& res
                &&& final(self).serving_spec() == old(self).prepared_spec().unwrap()
                &&& final(self).kept_spec() == Some(old(self).serving_spec())
                &&& final(self).prepared_spec().is_none()
            } else {
                &&& !res
                &&& final(self).serving_spec() == old(self).serving_spec()
                &&& final(self).prepared_spec() == old(self).prepared_spec()
                &&& final(self).kept_spec() == old(self).kept_spec()
            },
    {
        if !matches!(self.phase, BindingPhase::Prepared(_)) {
            return false;
        }
        let mut slot = BindingPhase::Idle;
        core::mem::swap(&mut self.phase, &mut slot);
        match slot {
            BindingPhase::Prepared(mut prepared) => {
                core::mem::swap(&mut self.serving, &mut prepared);
                self.phase = BindingPhase::Trial { kept: prepared };
                true
            }
            _ => false,
        }
    }

    /// Ends the trial in favour of the serving side: the kept side is released and returned.
    pub fn commit(&mut self) -> (res: Option<T>)
        ensures
            res == old(self).kept_spec(),
            final(self).serving_spec() == old(self).serving_spec(),
            final(self).prepared_spec() == old(self).prepared_spec(),
            final(self).kept_spec().is_none(),
    {
        if !matches!(self.phase, BindingPhase::Trial { .. }) {
            return None;
        }
        let mut slot = BindingPhase::Idle;
        core::mem::swap(&mut self.phase, &mut slot);
        match slot {
            BindingPhase::Trial { kept } => Some(kept),
            _ => None,
        }
    }

    /// At a step boundary: the kept side serves again and the side on trial is returned; a
    /// prepared side that never served is dropped and returned instead.
    pub fn rollback(&mut self) -> (res: Option<T>)
        ensures
            match old(self).kept_spec() {
                Some(kept) => {
                    &&& res == Some(old(self).serving_spec())
                    &&& final(self).serving_spec() == kept
                    &&& final(self).kept_spec().is_none()
                    &&& final(self).prepared_spec() == old(self).prepared_spec()
                }
                None => {
                    &&& res == old(self).prepared_spec()
                    &&& final(self).serving_spec() == old(self).serving_spec()
                    &&& final(self).kept_spec().is_none()
                    &&& final(self).prepared_spec().is_none()
                }
            },
    {
        let mut slot = BindingPhase::Idle;
        core::mem::swap(&mut self.phase, &mut slot);
        match slot {
            BindingPhase::Trial { mut kept } => {
                core::mem::swap(&mut self.serving, &mut kept);
                Some(kept)
            }
            BindingPhase::Prepared(prepared) => Some(prepared),
            BindingPhase::Idle => None,
        }
    }
}

} // verus!

impl<I: Clone> Clone for PathEntry<I> {
    fn clone(&self) -> Self {
        Self {
            path: self.path.clone(),
            stack: self.stack.clone(),
            active: self.active,
            faulty: self.faulty,
            point: self.point,
            impl_ids: self.impl_ids,
            call_gens: self.call_gens,
        }
    }
}

impl<I: core::fmt::Debug> core::fmt::Debug for PathEntry<I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PathEntry")
            .field("path", &self.path)
            .field("stack", &self.stack)
            .field("active", &self.active)
            .field("faulty", &self.faulty)
            .finish()
    }
}

impl<I: Clone> Clone for InterfaceEntry<I> {
    fn clone(&self) -> Self {
        Self {
            interface: self.interface.clone(),
            paths: self.paths.clone(),
        }
    }
}

impl<I: core::fmt::Debug> core::fmt::Debug for InterfaceEntry<I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InterfaceEntry")
            .field("interface", &self.interface)
            .field("paths", &self.paths)
            .finish()
    }
}

impl<I: Clone> Clone for Registry<I> {
    fn clone(&self) -> Self {
        Self {
            table: self.table.clone(),
            sealed: self.sealed,
            next_point: self.next_point,
            next_gen: self.next_gen,
            next_impl: self.next_impl,
        }
    }
}

impl<I: core::fmt::Debug> core::fmt::Debug for Registry<I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Registry")
            .field("table", &self.table)
            .field("sealed", &self.sealed)
            .finish()
    }
}

impl<'a, I> Iterator for ActiveEntries<'a, I> {
    type Item = (&'a str, &'a I);

    fn next(&mut self) -> Option<Self::Item> {
        self.next_entry()
    }
}

impl<'a, I> Iterator for Interfaces<'a, I> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_interface()
    }
}

#[cfg(test)]
mod tests;
