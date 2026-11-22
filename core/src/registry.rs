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

// Verus does not support `?`, specifies `str::as_bytes` rather than `String::as_bytes`, and
// models `Vec::new()` + `push` without `vec![]` macro overhead.
#![allow(
    clippy::question_mark,
    clippy::redundant_as_str,
    clippy::vec_init_then_push
)]

use core::cmp::Ordering;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

use crate::fault::Fault;

verus! {

/// Byte-sequence path key (UTF-8 encoding of a `/`-separated path).
pub type SpecPath = Seq<u8>;

/// UTF-8 byte sequence of an owned `String` (equals `s.as_str().spec_bytes()`).
pub open spec fn str_bytes(s: Seq<char>) -> SpecPath {
    encode_utf8(s)
}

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

fn bytes_eq(a: &[u8], b: &[u8]) -> (res: bool)
    ensures
        res <==> (a@ =~= b@),
{
    if a.len() != b.len() {
        return false;
    }
    let n = a.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == a@.len() && n == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases n - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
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

/// One registered path and its non-empty LIFO stack of implementations.
#[derive(Clone, Debug)]
struct PathEntry<I> {
    path: String,
    stack: Vec<I>,
}

impl<I> PathEntry<I> {
    closed spec fn path_bytes(self) -> SpecPath {
        encode_utf8(self.path@)
    }
}

/// One interface and its sorted, distinct, non-empty list of path entries.
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
pub struct Registry<I> {
    /// Per interface (sorted lexicographically), per path (sorted lexicographically), its
    /// registrations in the order they were made: the last is in effect.
    table: Vec<InterfaceEntry<I>>,
    /// Sealed after `main` returns: further `register` calls are refused.
    sealed: bool,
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

    /// Inductive structural invariant of `Registry<I>`:
    /// - interfaces are strictly sorted by byte key (hence pairwise distinct),
    /// - every interface has at least one path entry,
    /// - every interface's paths are strictly sorted by byte key with non-empty stacks.
    pub closed spec fn wf(&self) -> bool {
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

    /// Whether the registry is sealed.
    pub closed spec fn sealed_spec(&self) -> bool {
        self.sealed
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
            forall|iface: SpecPath| res.view_interface(iface) =~= Map::empty(),
    {
        Self {
            table: Vec::new(),
            sealed: false,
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
        let n = self.table.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.table@.len(),
                forall|k: int| 0 <= k < i ==> !(self.table@[k].iface_bytes() =~= interface@),
            decreases n - i,
        {
            if bytes_eq(self.table[i].interface.as_str().as_bytes(), interface) {
                return Some(i);
            }
            i += 1;
        }
        None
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
            let cand = paths[i].path.as_str().as_bytes();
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
        let n = self.table.len();
        let mut ii: usize = 0;
        while ii < n
            invariant
                self.wf(),
                0 <= ii <= n,
                n == self.table@.len(),
                forall|k: int| 0 <= k < ii ==>
                    bytes_lt_spec(self.table@[k].iface_bytes(), iface_bytes@),
            decreases n - ii,
        {
            match bytes_cmp(self.table[ii].interface.as_str().as_bytes(), iface_bytes) {
                Ordering::Less => {
                    ii += 1;
                }
                Ordering::Equal => {
                    return (ii, true);
                }
                Ordering::Greater => {
                    return (ii, false);
                }
            }
        }
        (ii, false)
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
        let plen = paths.len();
        let mut pi: usize = 0;
        while pi < plen
            invariant
                Self::paths_wf(paths@),
                0 <= pi <= plen,
                plen == paths@.len(),
                forall|k: int| 0 <= k < pi ==>
                    bytes_lt_spec(paths@[k].path_bytes(), key_bytes@),
            decreases plen - pi,
        {
            match bytes_cmp(paths[pi].path.as_str().as_bytes(), key_bytes) {
                Ordering::Less => {
                    pi += 1;
                }
                Ordering::Equal => {
                    return (pi, true);
                }
                Ordering::Greater => {
                    return (pi, false);
                }
            }
        }
        (pi, false)
    }

    /// Inserting the new interface `iface_b` with its one path at sorted index `ii` keeps the
    /// registry well formed.
    proof fn lemma_register_new_iface_wf(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        iface_b: SpecPath,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            0 <= ii <= pre.table@.len(),
            forall|k: int| 0 <= k < ii ==> bytes_lt_spec((#[trigger] pre.table@[k]).iface_bytes(), iface_b),
            ii < pre.table@.len() ==> bytes_lt_spec(iface_b, pre.table@[ii].iface_bytes()),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len() + 1,
            forall|k: int| 0 <= k < ii ==> post.table@[k] == pre.table@[k],
            forall|k: int| ii < k < post.table@.len() ==> post.table@[k] == pre.table@[k - 1],
            post.table@[ii].iface_bytes() =~= iface_b,
            post.table@[ii].paths@.len() == 1,
            post.table@[ii].paths@[0].path_bytes() =~= key_b,
            post.table@[ii].paths@[0].stack@ =~= Seq::empty().push(imp),
        ensures
            post.wf(),
    {
        assert(Self::paths_wf(post.table@[ii].paths@));
        assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
            bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
        by {
            if a == ii {
                if b == ii + 1 {
                    assert(post.table@[b] == pre.table@[ii]);
                } else {
                    lemma_bytes_cmp_total_order(
                        iface_b,
                        pre.table@[ii].iface_bytes(),
                        pre.table@[b - 1].iface_bytes(),
                    );
                }
            } else if b == ii {
                assert(a < ii);
            } else if b < ii {
                assert(post.table@[a] == pre.table@[a]);
                assert(post.table@[b] == pre.table@[b]);
            } else if a > ii {
                assert(post.table@[a] == pre.table@[a - 1]);
                assert(post.table@[b] == pre.table@[b - 1]);
            } else {
                assert(post.table@[a] == pre.table@[a]);
                assert(post.table@[b] == pre.table@[b - 1]);
            }
        };
        assert(post.wf());
    }

    /// Inserting the new interface `iface_b` with its one path at sorted index `ii` gives it the
    /// one-path table and leaves every other interface's table unchanged.
    ///
    /// `wf` of both registries is hidden: [`Self::lemma_view_interface_at`] supplies the tables
    /// at the indices named below, and the order of `pre` is revealed only to place `iface_b`
    /// below the entries after `ii`. Unfolded, the quadratic order quantifiers of both tables
    /// and of every path list instantiate against every table term of the query.
    proof fn lemma_register_new_iface_view(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        iface_b: SpecPath,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            0 <= ii <= pre.table@.len(),
            forall|k: int| 0 <= k < ii ==> bytes_lt_spec((#[trigger] pre.table@[k]).iface_bytes(), iface_b),
            ii < pre.table@.len() ==> bytes_lt_spec(iface_b, pre.table@[ii].iface_bytes()),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len() + 1,
            forall|k: int| 0 <= k < ii ==> post.table@[k] == pre.table@[k],
            forall|k: int| ii < k < post.table@.len() ==> post.table@[k] == pre.table@[k - 1],
            post.table@[ii].iface_bytes() =~= iface_b,
            post.table@[ii].paths@.len() == 1,
            post.table@[ii].paths@[0].path_bytes() =~= key_b,
            post.table@[ii].paths@[0].stack@ =~= Seq::empty().push(imp),
            post.wf(),
        ensures
            post.view_interface(iface_b) =~= Map::empty().insert(key_b, Seq::empty().push(imp)),
            pre.view_interface(iface_b) =~= Map::empty(),
            forall|other: SpecPath| !(other =~= iface_b) ==>
                post.view_interface(other) =~= pre.view_interface(other),
    {
        hide(Registry::wf);
        post.lemma_view_interface_at(ii);
        assert forall|k: int| 0 <= k < pre.table@.len() implies
            !(pre.table@[k].iface_bytes() =~= iface_b)
        by {
            if k < ii {
                assert(bytes_lt_spec(pre.table@[k].iface_bytes(), iface_b));
                lemma_bytes_cmp_total_order(pre.table@[k].iface_bytes(), iface_b, iface_b);
            } else if k == ii {
                lemma_bytes_cmp_total_order(iface_b, pre.table@[k].iface_bytes(), pre.table@[k].iface_bytes());
            } else {
                assert(bytes_lt_spec(pre.table@[ii].iface_bytes(), pre.table@[k].iface_bytes())) by {
                    reveal(Registry::wf);
                };
                lemma_bytes_cmp_total_order(
                    iface_b,
                    pre.table@[ii].iface_bytes(),
                    pre.table@[k].iface_bytes(),
                );
                lemma_bytes_cmp_total_order(iface_b, pre.table@[k].iface_bytes(), pre.table@[k].iface_bytes());
            }
        };
        assert(pre.view_interface(iface_b) =~= Map::empty());
        assert(post.view_interface(iface_b) =~= Map::empty().insert(key_b, Seq::empty().push(imp)));
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                let nk = if k < ii { k } else { k + 1 };
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(nk);
                assert(post.table@[nk] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    if k < ii {
                        assert(post.table@[k] == pre.table@[k]);
                    } else if k > ii {
                        assert(post.table@[k] == pre.table@[k - 1]);
                    }
                };
            }
        };
    }

    proof fn lemma_register_existing_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        imp: I,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].path == pre.table@[ii].paths@[pi].path,
            post.table@[ii].paths@[pi].stack@ == pre.table@[ii].paths@[pi].stack@.push(imp),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let key_b = pre.table@[ii].paths@[pi].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& old_t.dom().contains(key_b)
                &&& post.view_interface(iface_b) =~= old_t.insert(key_b, old_t[key_b].push(imp))
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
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
        assert(post.wf());
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        let key_b = pre.table@[ii].paths@[pi].path_bytes();
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(old_t.dom().contains(key_b));
        assert(new_t =~= old_t.insert(key_b, old_t[key_b].push(imp)));
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                assert(k != ii);
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(k);
                assert(post.table@[k] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    if k != ii {
                        assert(post.table@[k] == pre.table@[k]);
                    }
                };
            }
        };
    }

    proof fn lemma_other_ifaces_same_slot(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            post.table@.len() == pre.table@.len(),
            post.table@[ii].interface == pre.table@[ii].interface,
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
        ensures
            forall|other: SpecPath| !(other =~= pre.table@[ii].iface_bytes()) ==>
                post.view_interface(other) =~= pre.view_interface(other),
    {
        let iface_b = pre.table@[ii].iface_bytes();
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                assert(k != ii);
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(k);
                assert(post.table@[k] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    if k != ii {
                        assert(post.table@[k] == pre.table@[k]);
                    }
                };
            }
        };
    }

    proof fn lemma_register_new_path_wf(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi <= pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pi ==>
                bytes_lt_spec((#[trigger] pre.table@[ii].paths@[k]).path_bytes(), key_b),
            pi < pre.table@[ii].paths@.len() ==>
                bytes_lt_spec(key_b, pre.table@[ii].paths@[pi].path_bytes()),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len() + 1,
            forall|k: int| 0 <= k < pi ==> post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            forall|k: int| pi < k < post.table@[ii].paths@.len() ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k - 1],
            post.table@[ii].paths@[pi].path_bytes() =~= key_b,
            post.table@[ii].paths@[pi].stack@ =~= Seq::empty().push(imp),
        ensures
            post.wf(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() ==>
                !(pre.table@[ii].paths@[k].path_bytes() =~= key_b),
    {
        let old_ps = pre.table@[ii].paths@;
        let new_ps = post.table@[ii].paths@;
        assert forall|a: int, b: int| 0 <= a < b < new_ps.len() implies
            bytes_lt_spec((#[trigger] new_ps[a]).path_bytes(), (#[trigger] new_ps[b]).path_bytes())
        by {
            if a == pi {
                if b == pi + 1 {
                    assert(new_ps[b] == old_ps[pi]);
                } else {
                    lemma_bytes_cmp_total_order(
                        key_b,
                        old_ps[pi].path_bytes(),
                        old_ps[b - 1].path_bytes(),
                    );
                }
            } else if b == pi {
                assert(a < pi);
            } else if b < pi {
                assert(new_ps[a] == old_ps[a]);
                assert(new_ps[b] == old_ps[b]);
            } else if a > pi {
                assert(new_ps[a] == old_ps[a - 1]);
                assert(new_ps[b] == old_ps[b - 1]);
            } else {
                assert(new_ps[a] == old_ps[a]);
                assert(new_ps[b] == old_ps[b - 1]);
            }
        };
        assert(Self::paths_wf(new_ps));
        assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
            bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
        by {
            assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
            assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
        };
        assert(post.wf());
        assert forall|k: int| 0 <= k < old_ps.len() implies !(old_ps[k].path_bytes() =~= key_b) by {
            if k < pi {
                assert(bytes_lt_spec(old_ps[k].path_bytes(), key_b));
                lemma_bytes_cmp_total_order(old_ps[k].path_bytes(), key_b, key_b);
            } else if k == pi {
                lemma_bytes_cmp_total_order(key_b, old_ps[k].path_bytes(), old_ps[k].path_bytes());
            } else {
                lemma_bytes_cmp_total_order(key_b, old_ps[pi].path_bytes(), old_ps[k].path_bytes());
                lemma_bytes_cmp_total_order(key_b, old_ps[k].path_bytes(), old_ps[k].path_bytes());
            }
        };
    }

    proof fn lemma_insert_path_map(
        old_ps: Seq<PathEntry<I>>,
        new_ps: Seq<PathEntry<I>>,
        old_t: Map<SpecPath, Seq<I>>,
        new_t: Map<SpecPath, Seq<I>>,
        pi: int,
        key_b: SpecPath,
        imp: I,
    )
        requires
            0 <= pi <= old_ps.len(),
            new_ps.len() == old_ps.len() + 1,
            forall|k: int| 0 <= k < old_ps.len() ==> !(old_ps[k].path_bytes() =~= key_b),
            forall|k: int| 0 <= k < pi ==> new_ps[k] == old_ps[k],
            forall|k: int| pi < k < new_ps.len() ==> new_ps[k] == old_ps[k - 1],
            new_ps[pi].path_bytes() =~= key_b,
            new_ps[pi].stack@ =~= Seq::empty().push(imp),
            forall|p: SpecPath| #[trigger] old_t.dom().contains(p) <==>
                exists|j: int| 0 <= j < old_ps.len() && old_ps[j].path_bytes() =~= p,
            forall|j: int| 0 <= j < old_ps.len() ==> {
                let p = (#[trigger] old_ps[j]).path_bytes();
                &&& old_t.dom().contains(p)
                &&& old_t[p] == old_ps[j].stack@
            },
            forall|p: SpecPath| #[trigger] new_t.dom().contains(p) <==>
                exists|j: int| 0 <= j < new_ps.len() && new_ps[j].path_bytes() =~= p,
            forall|j: int| 0 <= j < new_ps.len() ==> {
                let p = (#[trigger] new_ps[j]).path_bytes();
                &&& new_t.dom().contains(p)
                &&& new_t[p] == new_ps[j].stack@
            },
        ensures
            !old_t.dom().contains(key_b),
            new_t =~= old_t.insert(key_b, Seq::empty().push(imp)),
    {
        let expected = old_t.insert(key_b, Seq::empty().push(imp));
        assert(!old_t.dom().contains(key_b));
        assert forall|p: SpecPath| new_t.dom().contains(p) <==> expected.dom().contains(p) by {
            if new_t.dom().contains(p) {
                let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
                if k == pi {
                    assert(p =~= key_b);
                    assert(p == key_b);
                } else {
                    let ok = if k < pi { k } else { k - 1 };
                    assert(new_ps[k] == old_ps[ok]);
                    assert(old_ps[ok].path_bytes() =~= p);
                    assert(old_t.dom().contains(p));
                }
            }
            if expected.dom().contains(p) {
                if p == key_b {
                    assert(new_ps[pi].path_bytes() =~= p);
                    assert(new_t.dom().contains(p));
                } else {
                    assert(old_t.dom().contains(p));
                    let ok = choose|ok: int| 0 <= ok < old_ps.len() && old_ps[ok].path_bytes() =~= p;
                    let nk = if ok < pi { ok } else { ok + 1 };
                    assert(new_ps[nk] == old_ps[ok]);
                    assert(new_ps[nk].path_bytes() =~= p);
                    assert(new_t.dom().contains(p));
                }
            }
        };
        assert forall|p: SpecPath| new_t.dom().contains(p) implies new_t[p] == expected[p] by {
            let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
            assert(new_ps[k].path_bytes() == p);
            assert(new_t[p] == new_ps[k].stack@);
            if k == pi {
                assert(p =~= key_b);
                assert(p == key_b);
                assert(new_ps[pi].stack@ == Seq::empty().push(imp));
                assert(expected[p] == Seq::empty().push(imp));
            } else {
                let ok = if k < pi { k } else { k - 1 };
                assert(new_ps[k] == old_ps[ok]);
                assert(old_ps[ok].path_bytes() == p);
                assert(!(p =~= key_b));
                assert(p != key_b);
                assert(old_t[p] == old_ps[ok].stack@);
                assert(expected[p] == old_t[p]);
            }
        };
        assert(new_t =~= expected);
    }

    proof fn lemma_register_new_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi <= pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() ==>
                !(pre.table@[ii].paths@[k].path_bytes() =~= key_b),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len() + 1,
            forall|k: int| 0 <= k < pi ==> post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            forall|k: int| pi < k < post.table@[ii].paths@.len() ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k - 1],
            post.table@[ii].paths@[pi].path_bytes() =~= key_b,
            post.table@[ii].paths@[pi].stack@ =~= Seq::empty().push(imp),
        ensures
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& !old_t.dom().contains(key_b)
                &&& post.view_interface(iface_b) =~= old_t.insert(key_b, Seq::empty().push(imp))
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        Self::lemma_insert_path_map(
            pre.table@[ii].paths@,
            post.table@[ii].paths@,
            pre.view_interface(iface_b),
            post.view_interface(iface_b),
            pi,
            key_b,
            imp,
        );
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    /// Registers `implementation` for `interface` at `key`, covering what was registered there
    /// before.
    ///
    /// # Errors
    ///
    /// [`Fault::Sealed`] if the registry has been sealed after `main` returned.
    pub fn register(
        &mut self,
        interface: &str,
        key: &str,
        implementation: I,
    ) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            match res {
                Ok(()) => {
                    let iface_b = interface.spec_bytes();
                    let key_b = key.spec_bytes();
                    let old_t = old(self).view_interface(iface_b);
                    let old_stack = if old_t.dom().contains(key_b) {
                        old_t[key_b]
                    } else {
                        Seq::empty()
                    };
                    &&& !old(self).sealed_spec()
                    &&& final(self).view_interface(iface_b) =~=
                        old_t.insert(key_b, old_stack.push(implementation))
                    &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                        final(self).view_interface(other) =~= old(self).view_interface(other)
                }
                Err(Fault::Sealed { interface: fi, key: fk }) => {
                    &&& old(self).sealed_spec()
                    &&& fi@ == interface@
                    &&& fk@ == key@
                    &&& forall|any_i: SpecPath|
                        final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
                }
                Err(_) => false,
            },
    {
        if self.sealed {
            return Err(Fault::Sealed {
                interface: interface.to_owned(),
                key: key.to_owned(),
            });
        }
        let iface_bytes = interface.as_bytes();
        let key_bytes = key.as_bytes();
        let (ii, found_iface) = self.find_interface_pos(iface_bytes);

        if !found_iface {
            let mut stack = Vec::new();
            stack.push(implementation);
            let mut paths = Vec::new();
            paths.push(PathEntry {
                path: key.to_owned(),
                stack,
            });
            self.table.insert(
                ii,
                InterfaceEntry {
                    interface: interface.to_owned(),
                    paths,
                },
            );
            proof {
                Self::lemma_register_new_iface_wf(
                    old(self),
                    self,
                    ii as int,
                    iface_bytes@,
                    key_bytes@,
                    implementation,
                );
                Self::lemma_register_new_iface_view(
                    old(self),
                    self,
                    ii as int,
                    iface_bytes@,
                    key_bytes@,
                    implementation,
                );
            }
            return Ok(());
        }

        let (pi, found_path) = Self::find_path_pos(self.table[ii].paths.as_slice(), key_bytes);

        if found_path {
            self.table[ii].paths[pi].stack.push(implementation);
            proof {
                Self::lemma_register_existing_path(old(self), self, ii as int, pi as int, implementation);
            }
        } else {
            let mut stack = Vec::new();
            stack.push(implementation);
            self.table[ii].paths.insert(
                pi,
                PathEntry {
                    path: key.to_owned(),
                    stack,
                },
            );
            proof {
                Self::lemma_register_new_path_wf(
                    old(self),
                    self,
                    ii as int,
                    pi as int,
                    key_bytes@,
                    implementation,
                );
                Self::lemma_register_new_path(
                    old(self),
                    self,
                    ii as int,
                    pi as int,
                    key_bytes@,
                    implementation,
                );
            }
        }
        Ok(())
    }

    /// Seals the table once `main` has finished registering implementations.
    pub fn seal(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec(),
            forall|iface: SpecPath|
                final(self).view_interface(iface) =~= old(self).view_interface(iface),
    {
        self.sealed = true;
    }

    /// Whether the table is sealed against further registrations.
    pub fn is_sealed(&self) -> (res: bool)
        ensures
            res == self.sealed_spec(),
    {
        self.sealed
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
            forall|a: int| 0 <= a < pre.table@.len() && a != ii ==> post.table@[a] == pre.table@[a],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|b: int| 0 <= b < pre.table@[ii].paths@.len() && b != pi ==>
                post.table@[ii].paths@[b] == pre.table@[ii].paths@[b],
            post.table@[ii].paths@[pi].path == pre.table@[ii].paths@[pi].path,
            post.table@[ii].paths@[pi].stack@.len() == pre.table@[ii].paths@[pi].stack@.len(),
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
        assert(post.wf());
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
                && (forall|a: int| 0 <= a < self.table@.len() && a != ii ==>
                    post.table@[a] == self.table@[a])
                && post.table@[ii].interface == self.table@[ii].interface
                && post.table@[ii].paths@.len() == self.table@[ii].paths@.len()
                && (forall|b: int| 0 <= b < self.table@[ii].paths@.len() && b != pi ==>
                    post.table@[ii].paths@[b] == self.table@[ii].paths@[b])
                && post.table@[ii].paths@[pi].path == self.table@[ii].paths@[pi].path
                && post.table@[ii].paths@[pi].stack@.len() == self.table@[ii].paths@[pi].stack@.len()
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
            && (forall|a: int| 0 <= a < self.table@.len() && a != ii ==>
                post.table@[a] == self.table@[a])
            && post.table@[ii].interface == self.table@[ii].interface
            && post.table@[ii].paths@.len() == self.table@[ii].paths@.len()
            && (forall|b: int| 0 <= b < self.table@[ii].paths@.len() && b != pi ==>
                post.table@[ii].paths@[b] == self.table@[ii].paths@[b])
            && post.table@[ii].paths@[pi].path == self.table@[ii].paths@[pi].path
            && post.table@[ii].paths@[pi].stack@.len() == self.table@[ii].paths@[pi].stack@.len()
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

    /// Mutable access to the implementation in effect for `(interface, key)`.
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
                        &&& *imp == t[best].last()
                        &&& final(self).view_interface(iface) =~=
                            t.insert(best, t[best].drop_last().push(*final(imp)))
                        &&& forall|other: SpecPath| !(other =~= iface) ==>
                            final(self).view_interface(other) =~= old(self).view_interface(other)
                    }
                    None => {
                        &&& !spec_resolves(t, k)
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
        let last_idx = self.table[ii].paths[pi].stack.len() - 1;
        proof {
            let t = self.view_interface(interface.spec_bytes());
            let k = key.spec_bytes();
            let p = self.table@[ii as int].paths@[pi as int].path_bytes();
            assert(spec_resolves(t, k));
            assert(spec_is_most_specific(t, k, p));
            lemma_best_path_prop_unique(t, k, p);
            self.lemma_update_top_forall(ii as int, pi as int);
        }
        Some(&mut self.table[ii].paths[pi].stack[last_idx])
    }

    proof fn lemma_unregister_pop_nonempty(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].stack@.len() > 1,
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].path == pre.table@[ii].paths@[pi].path,
            post.table@[ii].paths@[pi].stack@ == pre.table@[ii].paths@[pi].stack@.drop_last(),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let best_b = pre.table@[ii].paths@[pi].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& post.view_interface(iface_b) =~= old_t.insert(best_b, spec_pop_top(old_t[best_b]))
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        // `wf` and `paths_wf` are revealed only to prove `post.wf()`; the interface tables come
        // from `lemma_view_interface_at` and `lemma_other_ifaces_same_slot`. Unfolded in the
        // whole query, the quadratic order quantifiers of the interface table and of every path
        // list instantiate against every table term of the query.
        hide(Registry::wf);
        hide(Registry::paths_wf);
        assert(post.wf()) by {
            reveal(Registry::wf);
            reveal(Registry::paths_wf);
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
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        let best_b = pre.table@[ii].paths@[pi].path_bytes();
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(new_t =~= old_t.insert(best_b, spec_pop_top(old_t[best_b])));
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    proof fn lemma_unregister_remove_path_wf(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            post.wf(),
    {
        let old_ps = pre.table@[ii].paths@;
        let new_ps = post.table@[ii].paths@;
        assert forall|a: int, b: int| 0 <= a < b < new_ps.len() implies
            bytes_lt_spec((#[trigger] new_ps[a]).path_bytes(), (#[trigger] new_ps[b]).path_bytes())
        by {
            let oa = if a < pi { a } else { a + 1 };
            let ob = if b < pi { b } else { b + 1 };
            assert(0 <= oa < ob < old_ps.len());
            assert(new_ps[a] == old_ps[oa]);
            assert(new_ps[b] == old_ps[ob]);
        };
        assert(Self::paths_wf(new_ps));
        assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
            bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
        by {
            assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
            assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
        };
    }

    #[verifier::rlimit(40)]
    proof fn lemma_unregister_remove_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            pre.table@[ii].paths@[pi].stack@.len() == 1,
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let best_b = pre.table@[ii].paths@[pi].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& post.view_interface(iface_b) =~= old_t.remove(best_b)
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        // `post.wf()` comes from `lemma_unregister_remove_path_wf` and the interface tables from
        // `lemma_view_interface_at`, so `wf` and `paths_wf` stay hidden except to take the
        // edited path list's `paths_wf`. Unfolded in the whole query, the quadratic order
        // quantifiers of the interface table and of every path list instantiate against every
        // table term of the query.
        hide(Registry::wf);
        hide(Registry::paths_wf);
        Self::lemma_unregister_remove_path_wf(pre, post, ii, pi);
        let old_ps = pre.table@[ii].paths@;
        let new_ps = post.table@[ii].paths@;
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        let best_b = old_ps[pi].path_bytes();
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(Self::paths_wf(old_ps)) by {
            reveal(Registry::wf);
        };
        Self::lemma_paths_distinct(old_ps);
        assert(!new_t.dom().contains(best_b)) by {
            if new_t.dom().contains(best_b) {
                let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= best_b;
                let ok = if k < pi { k } else { k + 1 };
                assert(ok != pi);
                assert(old_ps[ok].path_bytes() =~= best_b);
            }
        };
        assert forall|p: SpecPath| new_t.dom().contains(p) <==> old_t.remove(best_b).dom().contains(p) by {
            if new_t.dom().contains(p) {
                let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
                let ok = if k < pi { k } else { k + 1 };
                assert(old_ps[ok].path_bytes() =~= p);
                assert(old_t.dom().contains(p));
                assert(!(p =~= best_b));
            }
            if old_t.remove(best_b).dom().contains(p) {
                let ok = choose|ok: int| 0 <= ok < old_ps.len() && old_ps[ok].path_bytes() =~= p;
                assert(ok != pi);
                let nk = if ok < pi { ok } else { ok - 1 };
                assert(new_ps[nk] == old_ps[ok]);
                assert(new_t.dom().contains(p));
            }
        };
        assert forall|p: SpecPath| new_t.dom().contains(p) implies new_t[p] == old_t.remove(best_b)[p] by {
            let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
            let ok = if k < pi { k } else { k + 1 };
            assert(new_ps[k] == old_ps[ok]);
            assert(new_t[p] == new_ps[k].stack@);
            assert(old_t[p] == old_ps[ok].stack@);
        };
        assert(new_t =~= old_t.remove(best_b));
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    proof fn lemma_unregister_remove_iface(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            pre.table@[ii].paths@.len() == 1,
            pre.table@[ii].paths@[0].stack@.len() == 1,
            post.sealed == pre.sealed,
            post.table@ == pre.table@.remove(ii),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let best_b = pre.table@[ii].paths@[0].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& post.view_interface(iface_b) =~= old_t.remove(best_b)
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
            bytes_lt_spec(post.table@[a].iface_bytes(), post.table@[b].iface_bytes())
        by {
            let oa = if a < ii { a } else { a + 1 };
            let ob = if b < ii { b } else { b + 1 };
            assert(0 <= oa < ob < pre.table@.len());
            assert(post.table@[a] == pre.table@[oa]);
            assert(post.table@[b] == pre.table@[ob]);
        };
        assert(post.wf());
        pre.lemma_ifaces_distinct();
        pre.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        let best_b = pre.table@[ii].paths@[0].path_bytes();
        assert forall|k: int| 0 <= k < post.table@.len() implies
            !(post.table@[k].iface_bytes() =~= iface_b)
        by {
            let ok = if k < ii { k } else { k + 1 };
            assert(ok != ii);
            assert(post.table@[k] == pre.table@[ok]);
        };
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(new_t =~= Map::empty());
        assert(old_t.remove(best_b) =~= Map::empty());
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                assert(k != ii);
                let nk = if k < ii { k } else { k - 1 };
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(nk);
                assert(post.table@[nk] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    let ok = if k < ii { k } else { k + 1 };
                    assert(post.table@[k] == pre.table@[ok]);
                };
            }
        };
    }

    /// Removes the implementation in effect for `(interface, key)` and returns it. From here on
    /// `(interface, key)` resolves to what that implementation covered: the registration before it
    /// at the same path, or else the one at the next shorter path (R5).
    pub fn unregister(&mut self, interface: &str, key: &str) -> (res: Option<I>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            ({
                let iface = interface.spec_bytes();
                let old_t = old(self).view_interface(iface);
                let new_t = final(self).view_interface(iface);
                let k = key.spec_bytes();
                match res {
                    Some(removed) => {
                        let best = spec_best_path(old_t, k);
                        &&& spec_resolves(old_t, k)
                        &&& removed == old_t[best].last()
                        &&& (if old_t[best].len() > 1 {
                            new_t =~= old_t.insert(best, spec_pop_top(old_t[best]))
                        } else {
                            new_t =~= old_t.remove(best)
                        })
                        &&& forall|other: SpecPath| !(other =~= iface) ==>
                            final(self).view_interface(other) =~= old(self).view_interface(other)
                        // Direct R5 fallback property on every key `x`:
                        &&& forall|x: SpecPath| spec_resolves(old_t, x) ==> (
                            spec_resolves(new_t, x)
                            || (spec_best_path(old_t, x) =~= best && !spec_has_covered(old_t, best))
                        )
                    }
                    None => {
                        &&& !spec_resolves(old_t, k)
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
            old(self).lemma_view_interface_at(ii as int);
        }
        let pi = match Self::find_best_path_in(self.table[ii].paths.as_slice(), key.as_bytes()) {
            Some(idx) => idx,
            None => return None,
        };
        let ghost iface_b = interface.spec_bytes();
        let ghost best_b = self.table@[ii as int].paths@[pi as int].path_bytes();
        let ghost old_t = old(self).view_interface(iface_b);
        proof {
            assert(spec_resolves(old_t, key.spec_bytes()));
            assert(spec_is_most_specific(old_t, key.spec_bytes(), best_b));
            lemma_best_path_prop_unique(old_t, key.spec_bytes(), best_b);
            assert(best_b =~= spec_best_path(old_t, key.spec_bytes()));
        }

        let removed = match self.table[ii].paths[pi].stack.pop() {
            Some(v) => v,
            None => {
                proof { assert(false); }
                return None;
            }
        };

        let stack_empty = self.table[ii].paths[pi].stack.is_empty();
        if stack_empty {
            let _ = self.table[ii].paths.remove(pi);
            if self.table[ii].paths.is_empty() {
                let _ = self.table.remove(ii);
                proof {
                    assert(self.table@ =~= old(self).table@.remove(ii as int));
                    Self::lemma_unregister_remove_iface(old(self), self, ii as int);
                }
            } else {
                proof {
                    assert(self.table@[ii as int].paths@ =~= old(self).table@[ii as int].paths@.remove(pi as int));
                    Self::lemma_unregister_remove_path(old(self), self, ii as int, pi as int);
                }
            }
        } else {
            proof {
                Self::lemma_unregister_pop_nonempty(old(self), self, ii as int, pi as int);
            }
        }

        proof {
            let new_t = self.view_interface(iface_b);
            lemma_pop_table_r5(old_t, new_t, best_b);
        }

        Some(removed)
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
    prepared: Option<T>,
    kept: Option<T>,
}

impl<T> Binding<T> {
    /// Spec view of the serving side.
    pub closed spec fn serving_spec(&self) -> T {
        self.serving
    }

    /// Spec view of the prepared side.
    pub closed spec fn prepared_spec(&self) -> Option<T> {
        self.prepared
    }

    /// Spec view of the kept side (present while on trial).
    pub closed spec fn kept_spec(&self) -> Option<T> {
        self.kept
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
            prepared: None,
            kept: None,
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
        self.prepared.as_ref()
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
        self.prepared.as_mut()
    }

    /// The side a trial keeps for its rollback, if one is on trial.
    pub fn kept(&self) -> (res: Option<&T>)
        ensures
            match res {
                Some(k) => self.kept_spec() == Some(*k),
                None => self.kept_spec().is_none(),
            },
    {
        self.kept.as_ref()
    }

    /// Whether a side is on trial.
    pub fn on_trial(&self) -> (res: bool)
        ensures
            res == self.kept_spec().is_some(),
    {
        self.kept.is_some()
    }

    /// Prepares `next` beside the serving side; a side prepared earlier and never switched to is
    /// dropped and returned.
    pub fn prepare(&mut self, next: T) -> (res: Option<T>)
        ensures
            res == old(self).prepared_spec(),
            final(self).serving_spec() == old(self).serving_spec(),
            final(self).prepared_spec() == Some(next),
            final(self).kept_spec() == old(self).kept_spec(),
    {
        let mut slot = Some(next);
        core::mem::swap(&mut self.prepared, &mut slot);
        slot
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
        if self.kept.is_some() {
            return false;
        }
        let mut prepared = match self.prepared.take() {
            Some(p) => p,
            None => return false,
        };
        core::mem::swap(&mut self.serving, &mut prepared);
        self.kept = Some(prepared);
        true
    }

    /// Ends the trial in favour of the serving side: the kept side is released and returned.
    pub fn commit(&mut self) -> (res: Option<T>)
        ensures
            res == old(self).kept_spec(),
            final(self).serving_spec() == old(self).serving_spec(),
            final(self).prepared_spec() == old(self).prepared_spec(),
            final(self).kept_spec().is_none(),
    {
        self.kept.take()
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
        match self.kept.take() {
            Some(mut kept) => {
                core::mem::swap(&mut self.serving, &mut kept);
                Some(kept)
            }
            None => self.prepared.take(),
        }
    }
}

// ===========================================================================
// 1-to-1 TLA+ specification of `Registry.tla` and R3 / R4 / R5 proofs
// ===========================================================================

/// Update lifecycle phase (`Registry.tla` `UpdatePhases`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdatePhase {
    Idle,
    Preparing,
    Trial,
}

/// Unique registration entry `(regId, path, stackIdx)` (`Registry.tla` `RegEntry`).
pub ghost struct SpecRegEntry {
    pub reg: SpecRegId,
    pub path: SpecPath,
    pub idx: nat,
}

/// Complete registry and step-boundary state matching `Registry.tla` (`regVars` + `stepVars`).
pub ghost struct SpecRegistryState<Inst, I> {
    pub reg_table: Map<SpecRegId, SpecPathTable<I>>,
    pub used_regs: Set<SpecRegId>,
    pub retired_regs: Set<SpecRegId>,
    pub removed_entries: Set<SpecRegEntry>,
    pub serving_reg: SpecRegId,
    pub prev_reg: Option<SpecRegId>,
    pub trial_reg: Option<SpecRegId>,
    pub update_phase: UpdatePhase,
    pub step_active: bool,
    pub step_reg: Option<SpecRegId>,
    pub step_call_regs: Set<SpecRegId>,
    pub step_dispatches: Set<SpecRegEntry>,
    pub in_call: Map<Inst, bool>,
    pub call_target: Map<Inst, Option<SpecRegEntry>>,
    pub base_table: SpecPathTable<I>,
}

/// `Registry.tla` `IsRemoved(c)`.
pub open spec fn spec_is_removed<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    c: SpecRegEntry,
) -> bool {
    s.retired_regs.contains(c.reg) || s.removed_entries.contains(c)
}

/// Helper: whether `i` is in an active call (`inCall[i]`).
pub open spec fn spec_reg_in_call<Inst, I>(s: SpecRegistryState<Inst, I>, i: Inst) -> bool {
    s.in_call.dom().contains(i) && s.in_call[i]
}

/// Helper: stack length at `(reg, path)` in `reg_table` (0 if absent).
pub open spec fn spec_stack_len<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    r: SpecRegId,
    p: SpecPath,
) -> nat {
    if s.reg_table.dom().contains(r) && s.reg_table[r].dom().contains(p) {
        s.reg_table[r][p].len()
    } else {
        0
    }
}

/// `Registry.tla` `Init` restricted to registry and step variables.
pub open spec fn spec_registry_init<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    init_reg: SpecRegId,
    init_table: SpecPathTable<I>,
) -> bool {
    &&& s.reg_table =~= Map::empty().insert(init_reg, init_table)
    &&& s.used_regs =~= Set::empty().insert(init_reg)
    &&& s.retired_regs =~= Set::empty()
    &&& s.removed_entries =~= Set::empty()
    &&& s.serving_reg == init_reg
    &&& s.prev_reg.is_none()
    &&& s.trial_reg.is_none()
    &&& s.update_phase == UpdatePhase::Idle
    &&& !s.step_active
    &&& s.step_reg.is_none()
    &&& s.step_call_regs =~= Set::empty()
    &&& s.step_dispatches =~= Set::empty()
    &&& forall|i: Inst| !spec_reg_in_call(s, i)
}

/// `Registry.tla` `Prepare(r)`.
pub open spec fn spec_prepare<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    r: SpecRegId,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Idle
    &&& !pre.used_regs.contains(r)
    &&& post.reg_table == pre.reg_table.insert(r, pre.base_table)
    &&& post.used_regs == pre.used_regs.insert(r)
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == Some(r)
    &&& post.update_phase == UpdatePhase::Preparing
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Register(p, m)`.
pub open spec fn spec_register<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    p: SpecPath,
    m: I,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Preparing
    &&& pre.trial_reg.is_some()
    &&& {
        let tr = pre.trial_reg.unwrap();
        let old_t = if pre.reg_table.dom().contains(tr) { pre.reg_table[tr] } else { Map::empty() };
        let old_stack = if old_t.dom().contains(p) { old_t[p] } else { Seq::empty() };
        post.reg_table == pre.reg_table.insert(tr, old_t.insert(p, old_stack.push(m)))
    }
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `AbortPrepare`.
pub open spec fn spec_abort_prepare<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Preparing
    &&& pre.trial_reg.is_some()
    &&& {
        let tr = pre.trial_reg.unwrap();
        &&& post.reg_table == pre.reg_table.insert(tr, Map::empty())
        &&& post.retired_regs == pre.retired_regs.insert(tr)
    }
    &&& post.used_regs == pre.used_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg.is_none()
    &&& post.update_phase == UpdatePhase::Idle
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Switch` (step boundary, `Hazards = {}`).
pub open spec fn spec_switch<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Preparing
    &&& pre.trial_reg.is_some()
    &&& !pre.step_active
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.prev_reg == Some(pre.serving_reg)
    &&& post.serving_reg == pre.trial_reg.unwrap()
    &&& post.trial_reg.is_none()
    &&& post.update_phase == UpdatePhase::Trial
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Commit`.
pub open spec fn spec_commit<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Trial
    &&& pre.prev_reg.is_some()
    &&& !pre.step_active
    &&& {
        let pr = pre.prev_reg.unwrap();
        &&& post.reg_table == pre.reg_table.insert(pr, Map::empty())
        &&& post.retired_regs == pre.retired_regs.insert(pr)
    }
    &&& post.used_regs == pre.used_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg.is_none()
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == UpdatePhase::Idle
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Rollback` (step boundary, `Hazards = {}`).
pub open spec fn spec_rollback<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Trial
    &&& pre.prev_reg.is_some()
    &&& !pre.step_active
    &&& post.reg_table == pre.reg_table.insert(pre.serving_reg, Map::empty())
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs.insert(pre.serving_reg)
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.prev_reg.unwrap()
    &&& post.prev_reg.is_none()
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == UpdatePhase::Idle
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Unregister(k)` (`Hazards = {}`).
pub open spec fn spec_unregister<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    k: SpecPath,
) -> bool {
    &&& pre.update_phase == UpdatePhase::Idle
    &&& !pre.step_active
    &&& pre.reg_table.dom().contains(pre.serving_reg)
    &&& {
        let t = pre.reg_table[pre.serving_reg];
        let p = spec_best_path(t, k);
        let idx = t[p].len();
        let new_t = if idx > 1 {
            t.insert(p, spec_pop_top(t[p]))
        } else {
            t.remove(p)
        };
        &&& spec_resolves(t, k)
        &&& post.reg_table == pre.reg_table.insert(pre.serving_reg, new_t)
        &&& post.removed_entries == pre.removed_entries.insert(
            SpecRegEntry { reg: pre.serving_reg, path: p, idx }
        )
    }
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `BeginStep`.
pub open spec fn spec_begin_step<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& !pre.step_active
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active
    &&& post.step_reg == Some(pre.serving_reg)
    &&& post.step_call_regs =~= Set::empty()
    &&& post.step_dispatches =~= Set::empty()
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `EndStep`.
pub open spec fn spec_end_step<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    &&& pre.step_active
    &&& forall|i: Inst| !spec_reg_in_call(pre, i)
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& !post.step_active
    &&& post.step_reg.is_none()
    &&& post.step_call_regs =~= Set::empty()
    &&& post.step_dispatches =~= Set::empty()
    &&& post.in_call == pre.in_call
    &&& post.call_target == pre.call_target
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `Invoke(i, k)`.
pub open spec fn spec_invoke<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    i: Inst,
    k: SpecPath,
) -> bool {
    &&& pre.step_active
    &&& !spec_reg_in_call(pre, i)
    &&& pre.reg_table.dom().contains(pre.serving_reg)
    &&& {
        let t = pre.reg_table[pre.serving_reg];
        let p = spec_best_path(t, k);
        let idx = t[p].len();
        let target = SpecRegEntry { reg: pre.serving_reg, path: p, idx };
        &&& spec_resolves(t, k)
        &&& post.in_call == pre.in_call.insert(i, true)
        &&& post.call_target == pre.call_target.insert(i, Some(target))
        &&& post.step_call_regs == pre.step_call_regs.insert(pre.serving_reg)
        &&& post.step_dispatches == pre.step_dispatches.insert(target)
    }
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.base_table == pre.base_table
}

/// `Registry.tla` `EndCall(i)` effect on step/call tracking variables.
pub open spec fn spec_reg_end_call<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    i: Inst,
) -> bool {
    &&& spec_reg_in_call(pre, i)
    &&& post.in_call == pre.in_call.insert(i, false)
    &&& post.call_target == pre.call_target.insert(i, None)
    &&& post.reg_table == pre.reg_table
    &&& post.used_regs == pre.used_regs
    &&& post.retired_regs == pre.retired_regs
    &&& post.removed_entries == pre.removed_entries
    &&& post.serving_reg == pre.serving_reg
    &&& post.prev_reg == pre.prev_reg
    &&& post.trial_reg == pre.trial_reg
    &&& post.update_phase == pre.update_phase
    &&& post.step_active == pre.step_active
    &&& post.step_reg == pre.step_reg
    &&& post.step_call_regs == pre.step_call_regs
    &&& post.step_dispatches == pre.step_dispatches
    &&& post.base_table == pre.base_table
}

/// Disjunction of all `Registry.tla` registry and step-boundary actions (plus stuttering).
pub open spec fn spec_registry_next<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    ||| post == pre
    ||| (exists|r: SpecRegId| spec_prepare(pre, post, r))
    ||| (exists|p: SpecPath, m: I| spec_register(pre, post, p, m))
    ||| spec_abort_prepare(pre, post)
    ||| spec_switch(pre, post)
    ||| spec_commit(pre, post)
    ||| spec_rollback(pre, post)
    ||| (exists|k: SpecPath| spec_unregister(pre, post, k))
    ||| spec_begin_step(pre, post)
    ||| spec_end_step(pre, post)
    ||| (exists|i: Inst, k: SpecPath| spec_invoke(pre, post, i, k))
    ||| (exists|i: Inst| spec_reg_end_call(pre, post, i))
}

/// R3 (`RegistrySafety.tla` `R3_StepSingleRegistry`): every call in a step resolves in `step_reg`.
pub open spec fn r3_step_single_registry<Inst, I>(s: SpecRegistryState<Inst, I>) -> bool {
    s.step_active ==> (
        s.step_reg == Some(s.serving_reg)
        && forall|r: SpecRegId| s.step_call_regs.contains(r) ==> Some(r) == s.step_reg
    )
}

/// R4 (`RegistrySafety.tla` `R4_NoRemovedCall`): no active call or step dispatch reaches a
/// retired registry or unregistered entry.
pub open spec fn r4_no_removed_call<Inst, I>(s: SpecRegistryState<Inst, I>) -> bool {
    &&& forall|i: Inst| spec_reg_in_call(s, i) ==>
        s.call_target.dom().contains(i)
        && s.call_target[i].is_some()
        && !spec_is_removed(s, s.call_target[i].unwrap())
    &&& forall|c: SpecRegEntry| s.step_dispatches.contains(c) ==> !spec_is_removed(s, c)
}

/// Witness predicate for R5: removing the top entry at `p` leaves every previously resolving
/// key resolving unless `p` was its most specific match and covered nothing beneath it.
pub open spec fn spec_r5_witness<I>(
    old_t: SpecPathTable<I>,
    new_t: SpecPathTable<I>,
    p: SpecPath,
) -> bool {
    forall|x: SpecPath| spec_resolves(old_t, x) ==> (
        spec_resolves(new_t, x)
        || (spec_best_path(old_t, x) =~= p && !spec_has_covered(old_t, p))
    )
}

/// R5 (`RegistrySafety.tla` `UnregisterAction` / `R5_UnregisterFallback`): whenever `unregister`
/// removes an entry, every key that resolved before still resolves afterward unless the removed
/// entry was its most specific match and covered nothing beneath it.
pub open spec fn r5_unregister_fallback<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
) -> bool {
    !(post.removed_entries =~= pre.removed_entries) ==> {
        &&& pre.reg_table.dom().contains(pre.serving_reg)
        &&& post.reg_table.dom().contains(post.serving_reg)
        &&& exists|p: SpecPath|
            #[trigger] spec_r5_witness(
                pre.reg_table[pre.serving_reg],
                post.reg_table[post.serving_reg],
                p,
            )
    }
}

/// Inductive invariant matching `RegistryInductive.tla` (`RegInv /\ StepInv`).
pub open spec fn spec_registry_inv<Inst, I>(s: SpecRegistryState<Inst, I>) -> bool {
    // RegInv
    &&& s.used_regs.contains(s.serving_reg)
    &&& !s.retired_regs.contains(s.serving_reg)
    &&& s.reg_table.dom().contains(s.serving_reg)
    &&& s.retired_regs.subset_of(s.used_regs)
    &&& (s.update_phase == UpdatePhase::Idle ==> s.prev_reg.is_none() && s.trial_reg.is_none())
    &&& (s.update_phase == UpdatePhase::Preparing ==> {
        &&& s.prev_reg.is_none()
        &&& s.trial_reg.is_some()
        &&& s.used_regs.contains(s.trial_reg.unwrap())
        &&& s.trial_reg.unwrap() != s.serving_reg
        &&& !s.retired_regs.contains(s.trial_reg.unwrap())
        &&& s.reg_table.dom().contains(s.trial_reg.unwrap())
    })
    &&& (s.update_phase == UpdatePhase::Trial ==> {
        &&& s.trial_reg.is_none()
        &&& s.prev_reg.is_some()
        &&& s.used_regs.contains(s.prev_reg.unwrap())
        &&& s.prev_reg.unwrap() != s.serving_reg
        &&& !s.retired_regs.contains(s.prev_reg.unwrap())
        &&& s.reg_table.dom().contains(s.prev_reg.unwrap())
    })
    &&& forall|c: SpecRegEntry| s.removed_entries.contains(c) ==> {
        &&& s.used_regs.contains(c.reg)
        &&& ((c.reg == s.serving_reg || Some(c.reg) == s.prev_reg) ==>
                c.idx > spec_stack_len(s, c.reg, c.path))
        &&& (s.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != s.trial_reg)
    }
    // StepInv
    &&& (s.step_active ==> (
        s.step_reg == Some(s.serving_reg)
        && forall|r: SpecRegId| s.step_call_regs.contains(r) ==> Some(r) == s.step_reg
    ))
    &&& (!s.step_active ==> (
        s.step_reg.is_none()
        && s.step_call_regs =~= Set::empty()
        && s.step_dispatches =~= Set::empty()
        && forall|i: Inst| !spec_reg_in_call(s, i)
    ))
    &&& forall|i: Inst| spec_reg_in_call(s, i) ==> (
        s.step_active
        && s.call_target.dom().contains(i)
        && s.call_target[i].is_some()
        && s.step_dispatches.contains(s.call_target[i].unwrap())
    )
    &&& forall|c: SpecRegEntry| s.step_dispatches.contains(c) ==> (
        Some(c.reg) == s.step_reg
        && !spec_is_removed(s, c)
    )
}

/// Initiation: `spec_registry_init ==> spec_registry_inv`.
pub proof fn lemma_registry_init_inv<Inst, I>(
    s: SpecRegistryState<Inst, I>,
    init_reg: SpecRegId,
    init_table: SpecPathTable<I>,
)
    requires
        spec_registry_init(s, init_reg, init_table),
    ensures
        spec_registry_inv(s),
{
}

/// Safety implication: `spec_registry_inv ==> R3_StepSingleRegistry && R4_NoRemovedCall`.
pub proof fn lemma_registry_inv_implies_r3_r4<Inst, I>(s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(s),
    ensures
        r3_step_single_registry(s),
        r4_no_removed_call(s),
{
}

/// Action property R5 for `spec_unregister`.
pub proof fn lemma_unregister_implies_r5<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
    k: SpecPath,
)
    requires
        spec_registry_inv(pre),
        spec_unregister(pre, post, k),
    ensures
        r5_unregister_fallback(pre, post),
{
    let t = pre.reg_table[pre.serving_reg];
    lemma_best_path_prop_unique(t, k, spec_best_path(t, k));
    let best = spec_best_path(t, k);
    let new_t = post.reg_table[post.serving_reg];
    lemma_pop_table_r5(t, new_t, best);
    assert(spec_r5_witness(t, new_t, best));
}

/// Inductive step: every action in `spec_registry_next` preserves `spec_registry_inv` and R5.
pub proof fn lemma_registry_next_preserves_inv<Inst, I>(
    pre: SpecRegistryState<Inst, I>,
    post: SpecRegistryState<Inst, I>,
)
    requires
        spec_registry_inv(pre),
        spec_registry_next(pre, post),
    ensures
        spec_registry_inv(post),
        r5_unregister_fallback(pre, post),
{
    if post == pre {
        return;
    }
    if exists|r: SpecRegId| spec_prepare(pre, post, r) {
        let r = choose|r: SpecRegId| spec_prepare(pre, post, r);
        assert forall|i: Inst| spec_reg_in_call(post, i) <==> spec_reg_in_call(pre, i) by {};
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(pre.used_regs.contains(c.reg));
            assert(c.reg != r);
            if c.reg == post.serving_reg || Some(c.reg) == post.prev_reg {
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if exists|p: SpecPath, m: I| spec_register(pre, post, p, m) {
        let (p, m) = choose|p: SpecPath, m: I| spec_register(pre, post, p, m);
        let tr = pre.trial_reg.unwrap();
        assert(tr != pre.serving_reg);
        assert forall|i: Inst| spec_reg_in_call(post, i) <==> spec_reg_in_call(pre, i) by {};
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(c.reg != tr);
            if c.reg == post.serving_reg || Some(c.reg) == post.prev_reg {
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_abort_prepare(pre, post) {
        let tr = pre.trial_reg.unwrap();
        assert(tr != pre.serving_reg);
        assert forall|i: Inst| spec_reg_in_call(post, i) <==> spec_reg_in_call(pre, i) by {};
        assert forall|c: SpecRegEntry| post.step_dispatches.contains(c) implies !spec_is_removed(post, c) by {
            assert(Some(c.reg) == pre.step_reg);
            assert(c.reg == pre.serving_reg);
            assert(c.reg != tr);
            assert(!spec_is_removed(pre, c));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(c.reg != tr);
            if c.reg == post.serving_reg {
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_switch(pre, post) {
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(Some(c.reg) != pre.trial_reg);
            assert(c.reg != post.serving_reg);
            if Some(c.reg) == post.prev_reg {
                assert(c.reg == pre.serving_reg);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_commit(pre, post) {
        let pr = pre.prev_reg.unwrap();
        assert(pr != pre.serving_reg);
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            if c.reg == post.serving_reg {
                assert(c.reg != pr);
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_rollback(pre, post) {
        let pr = pre.prev_reg.unwrap();
        assert(pr != pre.serving_reg);
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            if c.reg == post.serving_reg {
                assert(Some(c.reg) == pre.prev_reg);
                assert(c.reg != pre.serving_reg);
                assert(post.reg_table[c.reg] == pre.reg_table[c.reg]);
                assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
            }
        };
        assert(spec_registry_inv(post));
    } else if exists|k: SpecPath| spec_unregister(pre, post, k) {
        let k = choose|k: SpecPath| spec_unregister(pre, post, k);
        let t = pre.reg_table[pre.serving_reg];
        lemma_best_path_prop_unique(t, k, spec_best_path(t, k));
        let best = spec_best_path(t, k);
        let idx = t[best].len();
        lemma_unregister_implies_r5(pre, post, k);
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            if c == (SpecRegEntry { reg: pre.serving_reg, path: best, idx }) {
                assert(spec_stack_len(post, pre.serving_reg, best) == idx - 1);
                assert(c.idx > spec_stack_len(post, c.reg, c.path));
            } else {
                assert(pre.removed_entries.contains(c));
                if c.reg == post.serving_reg {
                    assert(spec_stack_len(post, c.reg, c.path) <= spec_stack_len(pre, c.reg, c.path));
                }
            }
        };
        assert(spec_registry_inv(post));
    } else if spec_begin_step(pre, post) {
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert(spec_registry_inv(post));
    } else if spec_end_step(pre, post) {
        assert forall|i: Inst| !spec_reg_in_call(post, i) by {
            assert(!spec_reg_in_call(pre, i));
        };
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert(spec_registry_inv(post));
    } else if exists|i: Inst, k: SpecPath| spec_invoke(pre, post, i, k) {
        let (i, k) = choose|i: Inst, k: SpecPath| spec_invoke(pre, post, i, k);
        let t = pre.reg_table[pre.serving_reg];
        lemma_best_path_prop_unique(t, k, spec_best_path(t, k));
        let p = spec_best_path(t, k);
        let idx = t[p].len();
        let target = SpecRegEntry { reg: pre.serving_reg, path: p, idx };
        assert(!spec_is_removed(pre, target)) by {
            assert(!pre.retired_regs.contains(pre.serving_reg));
            if pre.removed_entries.contains(target) {
                assert(target.idx > spec_stack_len(pre, pre.serving_reg, p));
                assert(spec_stack_len(pre, pre.serving_reg, p) == idx);
                assert(false);
            }
        };
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert forall|j: Inst| spec_reg_in_call(post, j) implies (
            post.step_active
            && post.call_target.dom().contains(j)
            && post.call_target[j].is_some()
            && post.step_dispatches.contains(post.call_target[j].unwrap())
        ) by {
            if j == i {
                assert(post.call_target[i] == Some(target));
            } else {
                assert(spec_reg_in_call(pre, j));
                assert(post.call_target[j] == pre.call_target[j]);
            }
        };
        assert(spec_registry_inv(post));
    } else {
        assert(exists|i: Inst| spec_reg_end_call(pre, post, i));
        let i = choose|i: Inst| spec_reg_end_call(pre, post, i);
        assert forall|c: SpecRegEntry| spec_is_removed(post, c) <==> spec_is_removed(pre, c) by {};
        assert forall|c: SpecRegEntry| post.removed_entries.contains(c) implies {
            &&& post.used_regs.contains(c.reg)
            &&& ((c.reg == post.serving_reg || Some(c.reg) == post.prev_reg) ==>
                    c.idx > spec_stack_len(post, c.reg, c.path))
            &&& (post.update_phase == UpdatePhase::Preparing ==> Some(c.reg) != post.trial_reg)
        } by {
            assert(spec_stack_len(post, c.reg, c.path) == spec_stack_len(pre, c.reg, c.path));
        };
        assert forall|j: Inst| spec_reg_in_call(post, j) implies (
            post.step_active
            && post.call_target.dom().contains(j)
            && post.call_target[j].is_some()
            && post.step_dispatches.contains(post.call_target[j].unwrap())
        ) by {
            assert(j != i);
            assert(spec_reg_in_call(pre, j));
            assert(post.call_target[j] == pre.call_target[j]);
        };
        assert(spec_registry_inv(post));
    }
}

// ===========================================================================
// Refinement lemmas: concrete `Registry<I>` & `Binding<Registry<I>>` -> TLA+
// ===========================================================================

/// Abstraction predicate tying a `Binding<Registry<I>>` to a `SpecRegistryState<Inst, I>`
/// for a fixed interface `iface`.
pub open spec fn binding_refines_spec<Inst, I>(
    binding: &Binding<Registry<I>>,
    s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> bool {
    &&& s.reg_table.dom().contains(s.serving_reg)
    &&& binding.serving_spec().view_interface(iface) =~= s.reg_table[s.serving_reg]
    &&& match binding.kept_spec() {
        Some(kept) => s.update_phase == UpdatePhase::Trial
            && s.prev_reg.is_some()
            && s.reg_table.dom().contains(s.prev_reg.unwrap())
            && kept.view_interface(iface) =~= s.reg_table[s.prev_reg.unwrap()],
        None => s.prev_reg.is_none(),
    }
    &&& match binding.prepared_spec() {
        Some(prep) => s.update_phase == UpdatePhase::Preparing
            && s.trial_reg.is_some()
            && s.reg_table.dom().contains(s.trial_reg.unwrap())
            && prep.view_interface(iface) =~= s.reg_table[s.trial_reg.unwrap()],
        None => s.trial_reg.is_none(),
    }
}

/// Refinement: `Binding::prepare` on an idle binding performs `spec_prepare`.
pub proof fn lemma_binding_refines_prepare<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    new_reg_id: SpecRegId,
    candidate: Registry<I>,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Idle,
        !pre_s.used_regs.contains(new_reg_id),
        candidate.view_interface(iface) =~= pre_s.base_table,
        post_b.serving_spec() == pre_b.serving_spec(),
        post_b.kept_spec() == pre_b.kept_spec(),
        post_b.prepared_spec() == Some(candidate),
    ensures
        spec_prepare(pre_s, post_s, new_reg_id),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(new_reg_id, pre_s.base_table),
        used_regs: pre_s.used_regs.insert(new_reg_id),
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: Some(new_reg_id),
        update_phase: UpdatePhase::Preparing,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(new_reg_id != pre_s.serving_reg);
    assert(spec_prepare(pre_s, post_s, new_reg_id));
    post_s
}

/// Refinement: `Registry::register` on the prepared side performs `spec_register`.
pub proof fn lemma_registry_refines_register<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    key: SpecPath,
    imp: I,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Preparing,
        pre_b.prepared_spec().is_some(),
        post_b.serving_spec() == pre_b.serving_spec(),
        post_b.kept_spec() == pre_b.kept_spec(),
        post_b.prepared_spec().is_some(),
        ({
            let old_t = pre_b.prepared_spec().unwrap().view_interface(iface);
            let old_stack = if old_t.dom().contains(key) { old_t[key] } else { Seq::empty() };
            post_b.prepared_spec().unwrap().view_interface(iface) =~=
                old_t.insert(key, old_stack.push(imp))
        }),
    ensures
        spec_register(pre_s, post_s, key, imp),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let tr = pre_s.trial_reg.unwrap();
    let old_t = pre_s.reg_table[tr];
    let old_stack = if old_t.dom().contains(key) { old_t[key] } else { Seq::empty() };
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(tr, old_t.insert(key, old_stack.push(imp))),
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: pre_s.trial_reg,
        update_phase: pre_s.update_phase,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_register(pre_s, post_s, key, imp));
    post_s
}

/// Refinement: `Binding::switch` at a step boundary performs `spec_switch`.
pub proof fn lemma_binding_refines_switch<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Preparing,
        !pre_s.step_active,
        pre_b.kept_spec().is_none(),
        pre_b.prepared_spec().is_some(),
        post_b.serving_spec() == pre_b.prepared_spec().unwrap(),
        post_b.kept_spec() == Some(pre_b.serving_spec()),
        post_b.prepared_spec().is_none(),
    ensures
        spec_switch(pre_s, post_s),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table,
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.trial_reg.unwrap(),
        prev_reg: Some(pre_s.serving_reg),
        trial_reg: None,
        update_phase: UpdatePhase::Trial,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_switch(pre_s, post_s));
    post_s
}

/// Refinement: `Binding::commit` at a step boundary performs `spec_commit`.
pub proof fn lemma_binding_refines_commit<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Trial,
        !pre_s.step_active,
        pre_b.kept_spec().is_some(),
        post_b.serving_spec() == pre_b.serving_spec(),
        post_b.prepared_spec() == pre_b.prepared_spec(),
        post_b.kept_spec().is_none(),
    ensures
        spec_commit(pre_s, post_s),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let pr = pre_s.prev_reg.unwrap();
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(pr, Map::empty()),
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs.insert(pr),
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: None,
        trial_reg: pre_s.trial_reg,
        update_phase: UpdatePhase::Idle,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_commit(pre_s, post_s));
    post_s
}

/// Refinement: `Binding::rollback` during a trial performs `spec_rollback`;
/// during preparation performs `spec_abort_prepare`.
pub proof fn lemma_binding_refines_rollback<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Trial || pre_s.update_phase == UpdatePhase::Preparing,
        pre_s.update_phase == UpdatePhase::Trial ==> (
            !pre_s.step_active
            && pre_b.kept_spec().is_some()
            && post_b.serving_spec() == pre_b.kept_spec().unwrap()
            && post_b.kept_spec().is_none()
            && post_b.prepared_spec() == pre_b.prepared_spec()
        ),
        pre_s.update_phase == UpdatePhase::Preparing ==> (
            pre_b.kept_spec().is_none()
            && pre_b.prepared_spec().is_some()
            && post_b.serving_spec() == pre_b.serving_spec()
            && post_b.kept_spec().is_none()
            && post_b.prepared_spec().is_none()
        ),
    ensures
        pre_s.update_phase == UpdatePhase::Trial ==> spec_rollback(pre_s, post_s),
        pre_s.update_phase == UpdatePhase::Preparing ==> spec_abort_prepare(pre_s, post_s),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    if pre_s.update_phase == UpdatePhase::Trial {
        let post_s = SpecRegistryState {
            reg_table: pre_s.reg_table.insert(pre_s.serving_reg, Map::empty()),
            used_regs: pre_s.used_regs,
            retired_regs: pre_s.retired_regs.insert(pre_s.serving_reg),
            removed_entries: pre_s.removed_entries,
            serving_reg: pre_s.prev_reg.unwrap(),
            prev_reg: None,
            trial_reg: pre_s.trial_reg,
            update_phase: UpdatePhase::Idle,
            step_active: pre_s.step_active,
            step_reg: pre_s.step_reg,
            step_call_regs: pre_s.step_call_regs,
            step_dispatches: pre_s.step_dispatches,
            in_call: pre_s.in_call,
            call_target: pre_s.call_target,
            base_table: pre_s.base_table,
        };
        assert(spec_rollback(pre_s, post_s));
        post_s
    } else {
        let tr = pre_s.trial_reg.unwrap();
        let post_s = SpecRegistryState {
            reg_table: pre_s.reg_table.insert(tr, Map::empty()),
            used_regs: pre_s.used_regs,
            retired_regs: pre_s.retired_regs.insert(tr),
            removed_entries: pre_s.removed_entries,
            serving_reg: pre_s.serving_reg,
            prev_reg: pre_s.prev_reg,
            trial_reg: None,
            update_phase: UpdatePhase::Idle,
            step_active: pre_s.step_active,
            step_reg: pre_s.step_reg,
            step_call_regs: pre_s.step_call_regs,
            step_dispatches: pre_s.step_dispatches,
            in_call: pre_s.in_call,
            call_target: pre_s.call_target,
            base_table: pre_s.base_table,
        };
        assert(spec_abort_prepare(pre_s, post_s));
        post_s
    }
}

/// Refinement: `Registry::unregister` on the serving table performs `spec_unregister`.
pub proof fn lemma_registry_refines_unregister<Inst, I>(
    pre_b: &Binding<Registry<I>>,
    post_b: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    key: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(pre_b, pre_s, iface),
        pre_s.update_phase == UpdatePhase::Idle,
        !pre_s.step_active,
        post_b.prepared_spec() == pre_b.prepared_spec(),
        post_b.kept_spec() == pre_b.kept_spec(),
        ({
            let old_t = pre_b.serving_spec().view_interface(iface);
            let new_t = post_b.serving_spec().view_interface(iface);
            let best = spec_best_path(old_t, key);
            &&& spec_resolves(old_t, key)
            &&& if old_t[best].len() > 1 {
                new_t =~= old_t.insert(best, spec_pop_top(old_t[best]))
            } else {
                new_t =~= old_t.remove(best)
            }
        }),
    ensures
        spec_unregister(pre_s, post_s, key),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(post_b, post_s, iface),
{
    let t = pre_s.reg_table[pre_s.serving_reg];
    lemma_best_path_prop_unique(t, key, spec_best_path(t, key));
    let best = spec_best_path(t, key);
    let idx = t[best].len();
    let new_t = if idx > 1 {
        t.insert(best, spec_pop_top(t[best]))
    } else {
        t.remove(best)
    };
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table.insert(pre_s.serving_reg, new_t),
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries.insert(
            SpecRegEntry { reg: pre_s.serving_reg, path: best, idx }
        ),
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: pre_s.trial_reg,
        update_phase: pre_s.update_phase,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs,
        step_dispatches: pre_s.step_dispatches,
        in_call: pre_s.in_call,
        call_target: pre_s.call_target,
        base_table: pre_s.base_table,
    };
    assert(spec_unregister(pre_s, post_s, key));
    post_s
}

/// Refinement: resolving on the serving registry during an active step performs `spec_invoke`.
pub proof fn lemma_registry_refines_invoke<Inst, I>(
    binding: &Binding<Registry<I>>,
    pre_s: SpecRegistryState<Inst, I>,
    iface: SpecPath,
    inst: Inst,
    key: SpecPath,
) -> (post_s: SpecRegistryState<Inst, I>)
    requires
        spec_registry_inv(pre_s),
        binding_refines_spec(binding, pre_s, iface),
        pre_s.step_active,
        !spec_reg_in_call(pre_s, inst),
        spec_resolves(binding.serving_spec().view_interface(iface), key),
    ensures
        spec_invoke(pre_s, post_s, inst, key),
        spec_registry_next(pre_s, post_s),
        binding_refines_spec(binding, post_s, iface),
{
    let t = pre_s.reg_table[pre_s.serving_reg];
    let p = spec_best_path(t, key);
    let idx = t[p].len();
    let target = SpecRegEntry { reg: pre_s.serving_reg, path: p, idx };
    let post_s = SpecRegistryState {
        reg_table: pre_s.reg_table,
        used_regs: pre_s.used_regs,
        retired_regs: pre_s.retired_regs,
        removed_entries: pre_s.removed_entries,
        serving_reg: pre_s.serving_reg,
        prev_reg: pre_s.prev_reg,
        trial_reg: pre_s.trial_reg,
        update_phase: pre_s.update_phase,
        step_active: pre_s.step_active,
        step_reg: pre_s.step_reg,
        step_call_regs: pre_s.step_call_regs.insert(pre_s.serving_reg),
        step_dispatches: pre_s.step_dispatches.insert(target),
        in_call: pre_s.in_call.insert(inst, true),
        call_target: pre_s.call_target.insert(inst, Some(target)),
        base_table: pre_s.base_table,
    };
    assert(spec_invoke(pre_s, post_s, inst, key));
    post_s
}

} // verus!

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
mod tests {
    use super::*;

    #[test]
    fn a_lookup_takes_the_most_specific_path_and_its_latest_registration() {
        let mut registry = Registry::new();
        assert!(
            registry
                .register("Kernel", "gated_delta_rule", "qwen36")
                .is_ok()
        );
        assert!(
            registry
                .register("Kernel", "gated_delta_rule/prefill", "chunked-gated-delta")
                .is_ok()
        );
        assert!(registry.register("Schedule", "schedule", "arrival").is_ok());
        assert!(
            registry
                .register("Schedule", "schedule", "pd-schedule")
                .is_ok()
        );

        assert_eq!(
            registry.resolve("Kernel", "gated_delta_rule/prefill"),
            Some(&"chunked-gated-delta")
        );
        assert_eq!(
            registry.resolve("Kernel", "gated_delta_rule/decode"),
            Some(&"qwen36")
        );
        assert_eq!(registry.resolve("Kernel", "gemm/f16"), None);
        assert_eq!(
            registry.resolve("Schedule", "schedule"),
            Some(&"pd-schedule")
        );
    }

    #[test]
    fn an_unregistered_implementation_leaves_its_key_to_what_it_covered() {
        let mut registry = Registry::new();
        assert!(
            registry
                .register("Kernel", "gated_delta_rule", "qwen36")
                .is_ok()
        );
        assert!(
            registry
                .register("Kernel", "gated_delta_rule/prefill", "chunked-gated-delta")
                .is_ok()
        );
        assert!(registry.register("Schedule", "schedule", "arrival").is_ok());
        assert!(
            registry
                .register("Schedule", "schedule", "pd-schedule")
                .is_ok()
        );

        assert_eq!(
            registry.unregister("Kernel", "gated_delta_rule/prefill"),
            Some("chunked-gated-delta")
        );
        assert_eq!(
            registry.resolve("Kernel", "gated_delta_rule/prefill"),
            Some(&"qwen36")
        );

        assert_eq!(
            registry.unregister("Schedule", "schedule"),
            Some("pd-schedule")
        );
        assert_eq!(registry.resolve("Schedule", "schedule"), Some(&"arrival"));

        assert_eq!(registry.unregister("Schedule", "schedule"), Some("arrival"));
        assert_eq!(registry.resolve("Schedule", "schedule"), None);
    }

    #[test]
    fn a_sealed_registry_refuses_further_registrations() {
        let mut registry = Registry::new();
        assert!(registry.register("Schedule", "schedule", "arrival").is_ok());
        registry.seal();
        assert!(registry.is_sealed());
        assert_eq!(
            registry.register("Schedule", "schedule", "rogue"),
            Err(Fault::Sealed {
                interface: "Schedule".to_owned(),
                key: "schedule".to_owned(),
            })
        );
    }

    #[test]
    fn active_entries_and_interfaces_iterate_in_sorted_order() {
        let mut registry = Registry::new();
        assert!(registry.register("Schedule", "z", 1).is_ok());
        assert!(registry.register("Kernel", "b", 2).is_ok());
        assert!(registry.register("Kernel", "a", 3).is_ok());
        assert!(registry.register("Kernel", "a", 4).is_ok());

        let ifaces: Vec<&str> = registry.interfaces().collect();
        assert_eq!(ifaces, vec!["Kernel", "Schedule"]);

        let entries: Vec<(&str, &i32)> = registry.all("Kernel").collect();
        assert_eq!(entries, vec![("a", &4), ("b", &2)]);
    }
}
