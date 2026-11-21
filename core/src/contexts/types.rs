use core::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use crate::collections::FifoQueue;

verus! {

/// Token identifier in a request's token sequence.
pub type Token = u32;

/// How a declared context evolves across steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Positions are appended at the tail and never overwritten once written.
    Append,
    /// A single value is overwritten in place by every step and snapshotted at block boundaries.
    Overwrite,
}

/// Declaration of one context of a model (`Contexts.tla` `Kind`, `Window`, `ByContent`).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ContextDecl {
    /// Logical name declared by the model (e.g. `"kv"`, `"draft_kv"`, `"recurrent"`, `"vision"`).
    pub name: String,
    pub kind: Kind,
    /// Sliding window in positions; `0` means unbounded retention.
    pub window: usize,
    /// When true, each appended position depends only on its own token input (`content`).
    pub by_content: bool,
    /// Bytes per position (for `Append`) or bytes per value (for `Overwrite`).
    pub bytes_per_position: u64,
}

/// Lifecycle state of a request in the context layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RequestState {
    Waiting,
    Running,
    Done,
}

/// Ownership state of one pool block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockState {
    Free,
    Private,
    Shared,
}

/// Cache key form for a shared block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyForm {
    Content,
    Prefix,
    Snapshot,
}

/// Logical key identifying a shared block (`Contexts.tla` `BlockKey` / `SnapKey`).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct BlockKey {
    pub ver: usize,
    pub ctx: usize,
    pub form: KeyForm,
    pub tokens: Vec<Token>,
}

/// Specification view of a [`BlockKey`].
pub ghost struct SpecKey {
    pub ver: nat,
    pub ctx: nat,
    pub form: KeyForm,
    pub tokens: Seq<Token>,
}

/// Specification model of one context position's content.
pub ghost struct SpecContent {
    pub ver: nat,
    pub ctx: nat,
    pub tokens: Seq<Token>,
}

/// Sorted, duplicate-free set of committed token prefixes (`Contexts.tla` `ever`).
#[derive(Debug, PartialEq, Eq)]
pub struct PrefixSet {
    items: Vec<Vec<Token>>,
}

impl View for PrefixSet {
    type V = Set<Seq<Token>>;

    open spec fn view(&self) -> Set<Seq<Token>> {
        self.set_view()
    }
}

fn tokens_cmp_exec(a: &Vec<Token>, b: &Vec<Token>) -> (res: Ordering) {
    let alen = a.len();
    let blen = b.len();
    let min_len = if alen < blen { alen } else { blen };
    let mut i: usize = 0;
    while i < min_len
        invariant
            0 <= i <= min_len,
            min_len <= alen && min_len <= blen,
            alen == a@.len() && blen == b@.len(),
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
    if alen < blen {
        Ordering::Less
    } else if alen > blen {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

impl PrefixSet {
    /// Structural invariant for [`PrefixSet`].
    pub open(super) spec fn wf(&self) -> bool {
        true
    }

    /// Abstract mathematical set of committed token prefixes.
    #[verifier::opaque]
    pub closed spec fn set_view(&self) -> Set<Seq<Token>> {
        self.items@.map_values(|v: Vec<Token>| v@).to_set()
    }

    /// Creates an empty prefix set.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.set_view() =~= Set::empty(),
    {
        let res = Self { items: Vec::new() };
        proof {
            reveal(PrefixSet::set_view);
            assert(res.items@.map_values(|v: Vec<Token>| v@) =~= Seq::<Seq<Token>>::empty());
            assert(res.set_view() =~= Set::empty());
        }
        res
    }

    /// Number of stored prefixes.
    pub fn len(&self) -> (res: usize) {
        self.items.len()
    }

    /// Whether no prefix has been committed yet.
    pub fn is_empty(&self) -> (res: bool) {
        self.items.is_empty()
    }

    /// Whether `prefix` is present in the set.
    pub fn contains_vec(&self, prefix: &Vec<Token>) -> (res: bool)
        ensures
            res <==> self.set_view().contains(prefix@),
    {
        let n = self.items.len();
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == self.items@.len(),
                forall|j: int| 0 <= j < i as int ==> !((#[trigger] self.items@[j])@ =~= prefix@),
            decreases n - i,
        {
            if tokens_eq(&self.items[i], prefix) {
                proof {
                    reveal(PrefixSet::set_view);
                    let mapped = self.items@.map_values(|v: Vec<Token>| v@);
                    assert(mapped[i as int] == self.items@[i as int]@);
                    assert(mapped[i as int] =~= prefix@);
                    assert(mapped.contains(prefix@));
                    assert(self.set_view().contains(prefix@));
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            reveal(PrefixSet::set_view);
            let mapped = self.items@.map_values(|v: Vec<Token>| v@);
            if self.set_view().contains(prefix@) {
                let j = choose|j: int| 0 <= j < mapped.len() && mapped[j] == prefix@;
                assert(0 <= j < n as int);
                assert(mapped[j] == self.items@[j]@);
                assert(self.items@[j]@ =~= prefix@);
            }
        }
        false
    }

    /// Inserts `prefix` in lexicographical order if absent.
    pub fn insert(&mut self, prefix: Vec<Token>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).set_view() =~= old(self).set_view().insert(prefix@),
    {
        if self.contains_vec(&prefix) {
            proof {
                assert(self.set_view() =~= old(self).set_view().insert(prefix@));
            }
            return;
        }
        let n = self.items.len();
        let mut pos: usize = 0;
        while pos < n && matches!(tokens_cmp_exec(&self.items[pos], &prefix), Ordering::Less)
            invariant
                0 <= pos <= n,
                n == self.items@.len(),
            decreases n - pos,
        {
            pos = pos + 1;
        }
        let ghost pre_items = self.items@;
        let ghost pseq = prefix@;
        self.items.insert(pos, prefix);
        proof {
            reveal(PrefixSet::set_view);
            let old_mapped = pre_items.map_values(|v: Vec<Token>| v@);
            let new_mapped = self.items@.map_values(|v: Vec<Token>| v@);
            assert forall|s: Seq<Token>|
                self.set_view().contains(s) <==> old(self).set_view().insert(pseq).contains(s)
            by {
                if self.set_view().contains(s) {
                    let k = choose|k: int| 0 <= k < new_mapped.len() && new_mapped[k] == s;
                    assert(new_mapped[k] == self.items@[k]@);
                    if k == pos as int {
                        assert(self.items@[k]@ =~= pseq);
                        assert(s =~= pseq);
                    } else {
                        let ok = if k < pos as int { k } else { k - 1 };
                        assert(pre_items[ok] == self.items@[k]);
                        assert(old_mapped[ok] == pre_items[ok]@);
                        assert(old_mapped[ok] == s);
                        assert(old_mapped.contains(s));
                        assert(old(self).set_view().contains(s));
                    }
                }
                if old(self).set_view().insert(pseq).contains(s) {
                    if s == pseq {
                        assert(new_mapped[pos as int] == self.items@[pos as int]@);
                        assert(new_mapped[pos as int] == s);
                        assert(new_mapped.contains(s));
                        assert(self.set_view().contains(s));
                    } else {
                        let ok = choose|ok: int| 0 <= ok < old_mapped.len() && old_mapped[ok] == s;
                        assert(old_mapped[ok] == pre_items[ok]@);
                        let nk = if ok < pos as int { ok } else { ok + 1 };
                        assert(self.items@[nk] == pre_items[ok]);
                        assert(new_mapped[nk] == self.items@[nk]@);
                        assert(new_mapped[nk] == s);
                        assert(new_mapped.contains(s));
                        assert(self.set_view().contains(s));
                    }
                }
            };
        }
    }
}

pub(super) fn slice_token_slice(src: &[Token], start: usize, end: usize) -> (res: Vec<Token>)
    requires
        start <= end <= src@.len(),
    ensures
        res@ =~= src@.subrange(start as int, end as int),
{
    let mut out: Vec<Token> = Vec::new();
    let mut i: usize = start;
    while i < end
        invariant
            start <= i <= end <= src@.len(),
            out@.len() == (i - start) as int,
            forall|j: int| 0 <= j < out@.len() ==> out@[j] == src@[start as int + j],
        decreases end - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    proof {
        assert(out@ =~= src@.subrange(start as int, end as int));
    }
    out
}

pub(super) fn append_usizes(dst: &mut Vec<usize>, src: &Vec<usize>) {
    let n = src.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
        decreases n - i,
    {
        dst.push(src[i]);
        i = i + 1;
    }
}

pub(super) fn collect_live_pairs(live: &Vec<Option<usize>>) -> (out: Vec<(usize, usize)>) {
    let nc = live.len();
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut c: usize = 0;
    while c < nc
        invariant
            0 <= c <= nc,
            nc == live@.len(),
        decreases nc - c,
    {
        if let Some(b) = live[c] {
            out.push((c, b));
        }
        c = c + 1;
    }
    out
}

pub(super) fn collect_allocated_triples(
    old_tab: &Vec<Vec<Option<usize>>>,
    new_tab: &Vec<Vec<Option<usize>>>,
) -> (out: Vec<(usize, usize, usize)>)
    requires
        old_tab@.len() == new_tab@.len(),
        forall|c: int| 0 <= c < old_tab@.len() ==> old_tab@[c]@.len() == new_tab@[c]@.len(),
{
    let nc = old_tab.len();
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    let mut c: usize = 0;
    while c < nc
        invariant
            0 <= c <= nc,
            nc == old_tab@.len(),
            old_tab@.len() == new_tab@.len(),
            forall|cc: int| 0 <= cc < nc as int ==> old_tab@[cc]@.len() == new_tab@[cc]@.len(),
        decreases nc - c,
    {
        let ni = old_tab[c].len();
        let mut k: usize = 0;
        while k < ni
            invariant
                0 <= c < nc,
                0 <= k <= ni,
                nc == old_tab@.len(),
                old_tab@.len() == new_tab@.len(),
                ni == old_tab@[c as int]@.len(),
                ni == new_tab@[c as int]@.len(),
            decreases ni - k,
        {
            if old_tab[c][k].is_none() {
                if let Some(b) = new_tab[c][k] {
                    out.push((c, k, b));
                }
            }
            k = k + 1;
        }
        c = c + 1;
    }
    out
}

pub(super) fn snapshot_free_flags(blocks: &Vec<Block>) -> (flags: Vec<bool>)
    ensures
        flags@.len() == blocks@.len(),
{
    let nb = blocks.len();
    let mut flags: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < nb
        invariant
            0 <= i <= nb,
            nb == blocks@.len(),
            flags@.len() == i as int,
        decreases nb - i,
    {
        flags.push(matches!(blocks[i].state, BlockState::Free));
        i = i + 1;
    }
    flags
}

pub(super) fn collect_move_copies(
    old_tab: &Vec<Vec<Option<usize>>>,
    new_tab: &Vec<Vec<Option<usize>>>,
    old_live: &Vec<Option<usize>>,
    new_live: &Vec<Option<usize>>,
    was_free: &Vec<bool>,
) -> (copies: Vec<(usize, usize)>)
    requires
        old_tab@.len() == new_tab@.len(),
        old_live@.len() == new_live@.len(),
        forall|c: int| 0 <= c < old_tab@.len() ==> old_tab@[c]@.len() == new_tab@[c]@.len(),
{
    let mut copies: Vec<(usize, usize)> = Vec::new();
    let mut seen_src: Vec<usize> = Vec::new();
    let nc = old_tab.len();
    let mut c: usize = 0;
    while c < nc
        invariant
            0 <= c <= nc,
            nc == old_tab@.len(),
            old_tab@.len() == new_tab@.len(),
            forall|cc: int| 0 <= cc < nc as int ==> old_tab@[cc]@.len() == new_tab@[cc]@.len(),
        decreases nc - c,
    {
        let ni = old_tab[c].len();
        let mut k: usize = 0;
        while k < ni
            invariant
                0 <= c < nc,
                0 <= k <= ni,
                nc == old_tab@.len(),
                old_tab@.len() == new_tab@.len(),
                ni == old_tab@[c as int]@.len(),
                ni == new_tab@[c as int]@.len(),
            decreases ni - k,
        {
            if let Some(src) = old_tab[c][k] {
                if let Some(dst) = new_tab[c][k] {
                    if dst < was_free.len() && was_free[dst] && !usize_in_vec(&seen_src, src) {
                        seen_src.push(src);
                        copies.push((src, dst));
                    }
                }
            }
            k = k + 1;
        }
        c = c + 1;
    }
    let nl = old_live.len();
    let mut lc: usize = 0;
    while lc < nl
        invariant
            0 <= lc <= nl,
            nl == old_live@.len(),
            old_live@.len() == new_live@.len(),
        decreases nl - lc,
    {
        if let Some(src) = old_live[lc] {
            if let Some(dst) = new_live[lc] {
                if dst < was_free.len() && was_free[dst] && !usize_in_vec(&seen_src, src) {
                    seen_src.push(src);
                    copies.push((src, dst));
                }
            }
        }
        lc = lc + 1;
    }
    copies
}

fn usize_in_vec(v: &Vec<usize>, target: usize) -> (res: bool) {
    let n = v.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == v@.len(),
        decreases n - i,
    {
        if v[i] == target {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn collect_new_snap_publications(
    snap_blocks: &Vec<Option<usize>>,
    blocks: &Vec<Block>,
    was_free: &Vec<bool>,
    published: &mut Vec<(usize, BlockKey)>,
    protect_read_only: &mut Vec<usize>,
) {
    let nc = snap_blocks.len();
    let mut c: usize = 0;
    while c < nc
        invariant
            0 <= c <= nc,
            nc == snap_blocks@.len(),
        decreases nc - c,
    {
        if let Some(b) = snap_blocks[c] {
            if b < was_free.len() && was_free[b] && b < blocks.len() {
                if let Some(ref k) = blocks[b].key {
                    published.push((b, k.clone_key()));
                    protect_read_only.push(b);
                }
            }
        }
        c = c + 1;
    }
}

pub(super) fn append_publish_pairs(
    to_publish: &Vec<(usize, BlockKey)>,
    published: &mut Vec<(usize, BlockKey)>,
    protect_read_only: &mut Vec<usize>,
) {
    let n = to_publish.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == to_publish@.len(),
        decreases n - i,
    {
        let b = to_publish[i].0;
        let k = to_publish[i].1.clone_key();
        published.push((b, k));
        protect_read_only.push(b);
        i = i + 1;
    }
}

pub fn key_form_eq(a: KeyForm, b: KeyForm) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (KeyForm::Content, KeyForm::Content) => true,
        (KeyForm::Prefix, KeyForm::Prefix) => true,
        (KeyForm::Snapshot, KeyForm::Snapshot) => true,
        _ => false,
    }
}

impl BlockKey {
    pub open spec fn spec_view(&self) -> SpecKey {
        SpecKey {
            ver: self.ver as nat,
            ctx: self.ctx as nat,
            form: self.form,
            tokens: self.tokens@,
        }
    }

    pub fn clone_key(&self) -> (res: BlockKey)
        ensures
            res.spec_view() == self.spec_view(),
    {
        let toks = clone_tokens(&self.tokens);
        let res = BlockKey {
            ver: self.ver,
            ctx: self.ctx,
            form: self.form,
            tokens: toks,
        };
        proof {
            assert(res.tokens@ =~= self.tokens@);
        }
        res
    }
}

pub fn clone_tokens(src: &Vec<Token>) -> (res: Vec<Token>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<Token> = Vec::new();
    let n = src.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            out@.len() == i as int,
            forall|j: int| 0 <= j < i as int ==> out@[j] == src@[j],
        decreases n - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

pub fn tokens_eq(a: &Vec<Token>, b: &Vec<Token>) -> (res: bool)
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
            n == a@.len(),
            n == b@.len(),
            forall|j: int| 0 <= j < i as int ==> a@[j] == b@[j],
        decreases n - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i = i + 1;
    }
    true
}

pub fn key_eq(a: &BlockKey, b: &BlockKey) -> (res: bool)
    ensures
        res <==> (a.spec_view() == b.spec_view()),
{
    if a.ver != b.ver || a.ctx != b.ctx || !key_form_eq(a.form, b.form) {
        return false;
    }
    let eq = tokens_eq(&a.tokens, &b.tokens);
    proof {
        if eq {
            assert(a.tokens@ =~= b.tokens@);
        } else {
            assert(!(a.tokens@ =~= b.tokens@));
        }
    }
    eq
}

pub fn slice_tokens(src: &Vec<Token>, start: usize, end: usize) -> (res: Vec<Token>)
    requires
        start <= end <= src@.len(),
    ensures
        res@ =~= src@.subrange(start as int, end as int),
{
    let mut out: Vec<Token> = Vec::new();
    let mut i: usize = start;
    while i < end
        invariant
            start <= i <= end <= src@.len(),
            out@.len() == (i - start) as int,
            forall|j: int| 0 <= j < out@.len() ==> out@[j] == src@[start as int + j],
        decreases end - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    proof {
        assert(out@ =~= src@.subrange(start as int, end as int));
    }
    out
}
/// Pool block metadata held by [`Contexts`].
pub struct Block {
    pub state: BlockState,
    pub group: Option<usize>,
    pub key: Option<BlockKey>,
    pub(super) val: Ghost<Seq<Option<SpecContent>>>,
}

impl Block {
    /// Block ownership state (spec accessor).
    pub open(super) spec fn spec_state(&self) -> BlockState {
        self.state
    }

    /// Block hosting group (spec accessor).
    pub open(super) spec fn spec_group(&self) -> Option<usize> {
        self.group
    }

    /// Block cache key (spec accessor).
    pub open(super) spec fn spec_key(&self) -> Option<BlockKey> {
        self.key
    }

    /// Ghost slot-content sequence modeled for safety verification.
    pub open(super) spec fn spec_val(&self) -> Seq<Option<SpecContent>> {
        self.val@
    }
}

/// In-flight step state for one running request (`Contexts.tla` `Picked` / `Forward`).
pub struct Step {
    /// Maximum position advance reserved at `Pick` time (`1 <= bound <= max_bound`).
    pub bound: usize,
    /// Snapshot of `tab` at `Pick` time for every context.
    pub blocks: Vec<Vec<Option<usize>>>,
    /// Whether `Forward` has computed this step on device.
    pub forwarded: bool,
    /// Device committed position when this step ran (`0` until `forwarded`).
    pub base: usize,
    /// Exclusive upper position computed (`base + bound`, `0` until `forwarded`).
    pub top: usize,
    /// Committed position reached by this step (`base < committed_pos <= top`, `0` until `forwarded`).
    pub committed_pos: usize,
    /// Device token record left after this step (`empty` until `forwarded`).
    pub out: Vec<Token>,
    /// Ghost token sequence of length `top` computed during `Forward` (`Prefix(out, m) == Prefix(inputs, m)`).
    pub inputs: Ghost<Seq<Token>>,
}

impl Step {
    /// Ghost token inputs sequence computed during `Forward`.
    pub open(super) spec fn spec_inputs(&self) -> Seq<Token> {
        self.inputs@
    }
}

/// Request context record held inside [`Contexts`].
pub struct Request {
    pub state: RequestState,
    /// Committed token record (prompt followed by committed generated tokens).
    pub rec: Vec<Token>,
    /// Committed position currently held in this request's contexts.
    pub n: usize,
    /// Group currently hosting this request's contexts.
    pub group: usize,
    /// `[ctx][block_idx] -> block_id`: appended blocks and overwritten boundary snapshots.
    pub tab: Vec<Vec<Option<usize>>>,
    /// `[ctx] -> block_id`: private live block for each `Kind::Overwrite` context.
    pub live: Vec<Option<usize>>,
    /// FIFO queue of in-flight steps between `Pick` and `Commit`/`Discard`/`Fault`.
    pub steps: Vec<Step>,
}

/// Every input reaching [`Contexts`].
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// Register a waiting request with its home group and prompt tokens.
    AddRequest { home: usize, prompt: Vec<Token> },
    /// Admit waiting request `request`, mapping the deepest prefix all contexts reach.
    Admit { request: usize },
    /// Reserve private blocks for `request` to compute up to `bound` positions past `upper(r)`.
    Pick {
        request: usize,
        bound: usize,
    },
    /// Record device forward completion for `request`'s oldest unforwarded step, supplying the
    /// committed tokens emitted past `dev_rec(r)` (empty when `top < dev_rec.len()`, or
    /// `1..=(top - dev_rec.len() + 1)` tokens when `top >= dev_rec.len()`).
    Forward {
        request: usize,
        tokens: Vec<Token>,
    },
    /// Land `request`'s oldest forwarded step (`steps[0]`), publishing filled blocks, taking
    /// requested `snapshots` at the crossed committed boundary (if room allows), and releasing
    /// blocks past the remaining in-flight reservation.
    Commit {
        request: usize,
        snapshots: Vec<usize>,
    },
    /// End running request `request` while steps are in flight, releasing all private blocks.
    Discard { request: usize },
    /// Preempt idle running request `request`, releasing private blocks while keeping its token record.
    Preempt { request: usize },
    /// Reclaim unheld shared block `block`.
    Reclaim { block: usize },
    /// Handle a step fault (package trap or lost engine): discard in-flight step writes; running
    /// requests keep committed positions unless a forwarded step overwrote an `Overwrite` context.
    Fault,
    /// Replace the package declaration version at a step boundary, dropping all running contexts.
    Replace {
        /// Optional updated context declarations; `None` keeps existing declarations under `ver + 1`.
        decls: Option<Vec<ContextDecl>>,
    },
    /// Move `request` to `group`, deduplicating shared blocks and copying private/missing blocks.
    MoveGroup { request: usize, group: usize },
}

/// Every action [`Contexts`] emits to its backing pool and runner.
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// Request `request` was registered with identifier `request`.
    Added { request: usize },
    /// Request `request` was admitted at committed prefix depth `prefix` in `group`.
    Admitted {
        request: usize,
        group: usize,
        prefix: usize,
        live_blocks: Vec<(usize, usize)>,
    },
    /// Private blocks were allocated for `request`'s reserved range `[base, top)`.
    Picked {
        request: usize,
        base: usize,
        top: usize,
        allocated: Vec<(usize, usize, usize)>,
    },
    /// Step forward completed for `request`.
    Forwarded { request: usize },
    /// Step committed for `request`.
    Committed {
        request: usize,
        committed_pos: usize,
        done: bool,
        published: Vec<(usize, BlockKey)>,
        freed: Vec<usize>,
        /// Blocks whose protection must become read-only on device (`V1`).
        protect_read_only: Vec<usize>,
    },
    /// Running request `request` ended with steps in flight and its private blocks were freed.
    Discarded { request: usize, freed: Vec<usize> },
    /// Request `request` was preempted and its private blocks freed.
    Preempted { request: usize, freed: Vec<usize> },
    /// Unheld shared block `block` was reclaimed.
    Reclaimed { block: usize },
    /// Fault recovery completed: requests returned to waiting (`reset`), requests preserved
    /// (`kept`), and blocks freed (`freed`).
    FaultRecovered {
        reset: Vec<usize>,
        kept: Vec<usize>,
        freed: Vec<usize>,
    },
    /// Declaration version advanced to `ver`; running requests returned to waiting.
    Replaced { ver: usize, freed: Vec<usize> },
    /// Request `request` moved from `from` to `to`, copying `copies` `(src_block, dst_block)`.
    MovedGroup {
        request: usize,
        from: usize,
        to: usize,
        copies: Vec<(usize, usize)>,
        freed: Vec<usize>,
    },
    /// Input could not run in the current state (no state changed).
    Rejected { reason: &'static str },
}

/// Pure, deterministic context layer state machine (`Contexts.tla`).
pub struct Contexts {
    pub(super) block_size: usize,
    pub(super) max_len: usize,
    pub(super) max_bound: usize,
    pub(super) max_in_flight: usize,
    pub(super) num_indices: usize,
    pub(super) decls: Vec<ContextDecl>,
    pub(super) caps: Vec<usize>,
    pub(super) used: Vec<usize>,
    pub(super) free_count: usize,
    pub(super) blocks: Vec<Block>,
    pub(super) reqs: Vec<Request>,
    pub(super) ver: usize,
    pub(super) ever: PrefixSet,
    pub(super) outputs: FifoQueue<Output>,
}


} // verus!

// ---------------------------------------------------------------------------
// Plain-Rust trait impls, constructors, runtime `check()`, and unit tests
// (outside `verus!`, zero `external_body`, zero `serde`, zero exec `.unwrap()`)
// ---------------------------------------------------------------------------

impl Clone for ContextDecl {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            kind: self.kind,
            window: self.window,
            by_content: self.by_content,
            bytes_per_position: self.bytes_per_position,
        }
    }
}

impl ContextDecl {
    /// Constructs a declaration with default byte width (used by formal model alignment).
    pub fn new(name: impl Into<String>, kind: Kind, window: usize, by_content: bool) -> Self {
        Self {
            name: name.into(),
            kind,
            window,
            by_content,
            bytes_per_position: 0,
        }
    }
}

impl Clone for BlockKey {
    fn clone(&self) -> Self {
        Self {
            ver: self.ver,
            ctx: self.ctx,
            form: self.form,
            tokens: self.tokens.clone(),
        }
    }
}

impl PartialOrd for Kind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Kind {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Append, Self::Append) | (Self::Overwrite, Self::Overwrite) => Ordering::Equal,
            (Self::Append, Self::Overwrite) => Ordering::Less,
            (Self::Overwrite, Self::Append) => Ordering::Greater,
        }
    }
}

impl PartialOrd for RequestState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RequestState {
    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |s: Self| match s {
            Self::Waiting => 0u8,
            Self::Running => 1,
            Self::Done => 2,
        };
        rank(*self).cmp(&rank(*other))
    }
}

impl PartialOrd for BlockState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BlockState {
    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |s: Self| match s {
            Self::Free => 0u8,
            Self::Private => 1,
            Self::Shared => 2,
        };
        rank(*self).cmp(&rank(*other))
    }
}

impl PartialOrd for KeyForm {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeyForm {
    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |f: Self| match f {
            Self::Content => 0u8,
            Self::Prefix => 1,
            Self::Snapshot => 2,
        };
        rank(*self).cmp(&rank(*other))
    }
}

impl PartialOrd for BlockKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BlockKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.ver
            .cmp(&other.ver)
            .then_with(|| self.ctx.cmp(&other.ctx))
            .then_with(|| self.form.cmp(&other.form))
            .then_with(|| self.tokens.cmp(&other.tokens))
    }
}

impl Clone for Block {
    fn clone(&self) -> Self {
        Self {
            state: self.state,
            group: self.group,
            key: self.key.clone(),
            val: self.val,
        }
    }
}

impl core::fmt::Debug for Block {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Block")
            .field("state", &self.state)
            .field("group", &self.group)
            .field("key", &self.key)
            .finish()
    }
}

impl PartialEq for Block {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state && self.group == other.group && self.key == other.key
    }
}

impl Eq for Block {}

impl Clone for Step {
    fn clone(&self) -> Self {
        Self {
            bound: self.bound,
            blocks: self.blocks.clone(),
            forwarded: self.forwarded,
            base: self.base,
            top: self.top,
            committed_pos: self.committed_pos,
            out: self.out.clone(),
            inputs: self.inputs,
        }
    }
}

impl core::fmt::Debug for Step {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Step")
            .field("bound", &self.bound)
            .field("blocks", &self.blocks)
            .field("forwarded", &self.forwarded)
            .field("base", &self.base)
            .field("top", &self.top)
            .field("committed_pos", &self.committed_pos)
            .field("out", &self.out)
            .finish()
    }
}

impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        self.bound == other.bound
            && self.blocks == other.blocks
            && self.forwarded == other.forwarded
            && self.base == other.base
            && self.top == other.top
            && self.committed_pos == other.committed_pos
            && self.out == other.out
    }
}

impl Eq for Step {}

impl Clone for Request {
    fn clone(&self) -> Self {
        Self {
            state: self.state,
            rec: self.rec.clone(),
            n: self.n,
            group: self.group,
            tab: self.tab.clone(),
            live: self.live.clone(),
            steps: self.steps.clone(),
        }
    }
}

impl core::fmt::Debug for Request {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Request")
            .field("state", &self.state)
            .field("rec", &self.rec)
            .field("n", &self.n)
            .field("group", &self.group)
            .field("tab", &self.tab)
            .field("live", &self.live)
            .field("steps", &self.steps)
            .finish()
    }
}

impl PartialEq for Request {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
            && self.rec == other.rec
            && self.n == other.n
            && self.group == other.group
            && self.tab == other.tab
            && self.live == other.live
            && self.steps == other.steps
    }
}

impl Eq for Request {}

impl Clone for PrefixSet {
    fn clone(&self) -> Self {
        Self {
            items: self.items.clone(),
        }
    }
}

impl Default for PrefixSet {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixSet {
    /// Iterates over committed prefixes in lexicographical order.
    pub fn iter(&self) -> core::slice::Iter<'_, Vec<Token>> {
        self.items.iter()
    }

    /// Whether `prefix` is in the committed prefix set.
    pub fn contains(&self, prefix: &[Token]) -> bool {
        self.items.iter().any(|p| p.as_slice() == prefix)
    }
}

impl PartialEq<BTreeSet<Vec<Token>>> for PrefixSet {
    fn eq(&self, other: &BTreeSet<Vec<Token>>) -> bool {
        self.items.len() == other.len() && self.items.iter().eq(other.iter())
    }
}

impl PartialEq<PrefixSet> for BTreeSet<Vec<Token>> {
    fn eq(&self, other: &PrefixSet) -> bool {
        other == self
    }
}

impl<'a> IntoIterator for &'a PrefixSet {
    type Item = &'a Vec<Token>;
    type IntoIter = core::slice::Iter<'a, Vec<Token>>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

impl Clone for Input {
    fn clone(&self) -> Self {
        match self {
            Self::AddRequest { home, prompt } => Self::AddRequest {
                home: *home,
                prompt: prompt.clone(),
            },
            Self::Admit { request } => Self::Admit { request: *request },
            Self::Pick { request, bound } => Self::Pick {
                request: *request,
                bound: *bound,
            },
            Self::Forward { request, tokens } => Self::Forward {
                request: *request,
                tokens: tokens.clone(),
            },
            Self::Commit { request, snapshots } => Self::Commit {
                request: *request,
                snapshots: snapshots.clone(),
            },
            Self::Discard { request } => Self::Discard { request: *request },
            Self::Preempt { request } => Self::Preempt { request: *request },
            Self::Reclaim { block } => Self::Reclaim { block: *block },
            Self::Fault => Self::Fault,
            Self::Replace { decls } => Self::Replace {
                decls: decls.clone(),
            },
            Self::MoveGroup { request, group } => Self::MoveGroup {
                request: *request,
                group: *group,
            },
        }
    }
}

impl Clone for Output {
    fn clone(&self) -> Self {
        match self {
            Self::Added { request } => Self::Added { request: *request },
            Self::Admitted {
                request,
                group,
                prefix,
                live_blocks,
            } => Self::Admitted {
                request: *request,
                group: *group,
                prefix: *prefix,
                live_blocks: live_blocks.clone(),
            },
            Self::Picked {
                request,
                base,
                top,
                allocated,
            } => Self::Picked {
                request: *request,
                base: *base,
                top: *top,
                allocated: allocated.clone(),
            },
            Self::Forwarded { request } => Self::Forwarded { request: *request },
            Self::Committed {
                request,
                committed_pos,
                done,
                published,
                freed,
                protect_read_only,
            } => Self::Committed {
                request: *request,
                committed_pos: *committed_pos,
                done: *done,
                published: published.clone(),
                freed: freed.clone(),
                protect_read_only: protect_read_only.clone(),
            },
            Self::Discarded { request, freed } => Self::Discarded {
                request: *request,
                freed: freed.clone(),
            },
            Self::Preempted { request, freed } => Self::Preempted {
                request: *request,
                freed: freed.clone(),
            },
            Self::Reclaimed { block } => Self::Reclaimed { block: *block },
            Self::FaultRecovered { reset, kept, freed } => Self::FaultRecovered {
                reset: reset.clone(),
                kept: kept.clone(),
                freed: freed.clone(),
            },
            Self::Replaced { ver, freed } => Self::Replaced {
                ver: *ver,
                freed: freed.clone(),
            },
            Self::MovedGroup {
                request,
                from,
                to,
                copies,
                freed,
            } => Self::MovedGroup {
                request: *request,
                from: *from,
                to: *to,
                copies: copies.clone(),
                freed: freed.clone(),
            },
            Self::Rejected { reason } => Self::Rejected { reason },
        }
    }
}

impl Clone for Contexts {
    fn clone(&self) -> Self {
        Self {
            block_size: self.block_size,
            max_len: self.max_len,
            max_bound: self.max_bound,
            max_in_flight: self.max_in_flight,
            num_indices: self.num_indices,
            decls: self.decls.clone(),
            caps: self.caps.clone(),
            used: self.used.clone(),
            free_count: self.free_count,
            blocks: self.blocks.clone(),
            reqs: self.reqs.clone(),
            ver: self.ver,
            ever: self.ever.clone(),
            outputs: self.outputs.clone(),
        }
    }
}

impl core::fmt::Debug for Contexts {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Contexts")
            .field("block_size", &self.block_size)
            .field("max_len", &self.max_len)
            .field("max_bound", &self.max_bound)
            .field("max_in_flight", &self.max_in_flight)
            .field("num_indices", &self.num_indices)
            .field("decls", &self.decls)
            .field("caps", &self.caps)
            .field("used", &self.used)
            .field("free_count", &self.free_count)
            .field("blocks", &self.blocks)
            .field("reqs", &self.reqs)
            .field("ver", &self.ver)
            .field("ever", &self.ever)
            .field("outputs", &self.outputs)
            .finish()
    }
}

impl PartialEq for Contexts {
    fn eq(&self, other: &Self) -> bool {
        self.block_size == other.block_size
            && self.max_len == other.max_len
            && self.max_bound == other.max_bound
            && self.max_in_flight == other.max_in_flight
            && self.num_indices == other.num_indices
            && self.decls == other.decls
            && self.caps == other.caps
            && self.used == other.used
            && self.free_count == other.free_count
            && self.blocks == other.blocks
            && self.reqs == other.reqs
            && self.ver == other.ver
            && self.ever == other.ever
            && self.outputs == other.outputs
    }
}

impl Eq for Contexts {}

impl Contexts {
    /// Creates a new context machine with `total_blocks` pool blocks, per-group capacities `caps`,
    /// context declarations `decls`, block size `block_size >= 1`, maximum length `max_len >= 1`,
    /// per-step position bound `max_bound >= 1`, and per-request in-flight step limit
    /// `max_in_flight >= 1`.
    ///
    /// # Panics
    ///
    /// Panics if any dimension is `0`, `caps.is_empty()`, or size arithmetic overflows.
    pub fn new(
        block_size: usize,
        max_len: usize,
        max_bound: usize,
        max_in_flight: usize,
        decls: Vec<ContextDecl>,
        caps: Vec<usize>,
        total_blocks: usize,
    ) -> Self {
        assert!(block_size >= 1, "block_size must be >= 1");
        assert!(max_len >= 1, "max_len must be >= 1");
        assert!(max_bound >= 1, "max_bound must be >= 1");
        assert!(max_in_flight >= 1, "max_in_flight must be >= 1");
        assert!(!caps.is_empty(), "at least one group is required");
        match Self::try_new(
            block_size,
            max_len,
            max_bound,
            max_in_flight,
            decls,
            caps,
            total_blocks,
        ) {
            Some(m) => m,
            None => panic!("invalid Contexts parameters (size arithmetic overflow)"),
        }
    }

    /// Checks all state safety invariants (`C1–C6`, `C9`, `C10`, `C12`) against the current state.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check(&self) -> Result<(), String> {
        let mut actual_free = 0usize;
        let mut actual_used = vec![0usize; self.caps.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            match blk.state {
                BlockState::Free => {
                    actual_free += 1;
                    if blk.group.is_some() || blk.key.is_some() {
                        return Err(format!("free block {b} carries group or key"));
                    }
                }
                BlockState::Private => {
                    let g = blk
                        .group
                        .ok_or_else(|| format!("private block {b} missing group"))?;
                    if g >= self.caps.len() || blk.key.is_some() {
                        return Err(format!("private block {b} invalid group or key"));
                    }
                    actual_used[g] += 1;
                }
                BlockState::Shared => {
                    let g = blk
                        .group
                        .ok_or_else(|| format!("shared block {b} missing group"))?;
                    if g >= self.caps.len() {
                        return Err(format!("shared block {b} group out of bounds"));
                    }
                    let key = blk
                        .key
                        .as_ref()
                        .ok_or_else(|| format!("shared block {b} missing key (C3)"))?;
                    if key.ver == 0 || key.ver > self.ver {
                        return Err(format!("shared block {b} key version out of range (C3)"));
                    }
                    if key.form == KeyForm::Snapshot && !self.ever.contains(&key.tokens) {
                        return Err(format!("snapshot block {b} prefix never committed (C4)"));
                    }
                    if key.form == KeyForm::Prefix && !self.ever.contains(&key.tokens) {
                        return Err(format!("prefix block {b} prefix never committed (C10)"));
                    }
                    actual_used[g] += 1;
                }
            }
        }
        if actual_free != self.free_count {
            return Err(format!(
                "free_count mismatch: {} vs {} (C6)",
                self.free_count, actual_free
            ));
        }
        for (g, (&used, &cap)) in actual_used.iter().zip(&self.caps).enumerate() {
            if used != self.used[g] || used > cap {
                return Err(format!(
                    "group {g} used={used} tracked={} cap={cap} (C6)",
                    self.used[g]
                ));
            }
        }

        // C2 (retained), C5 (isolated), C9 (reserved), C12 (released).
        let mut priv_owners: BTreeMap<usize, (usize, usize, Option<usize>)> = BTreeMap::new();
        for (r, req) in self.reqs.iter().enumerate() {
            if req.state != RequestState::Running {
                if req.n != 0 || !req.steps.is_empty() {
                    return Err(format!(
                        "non-running request {r} retains n or steps (C12)"
                    ));
                }
                for (c, row) in req.tab.iter().enumerate() {
                    for (k, &cell) in row.iter().enumerate() {
                        if let Some(b) = cell {
                            return Err(format!(
                                "non-running request {r} still holds block {b} at ({c},{k}) (C12)"
                            ));
                        }
                    }
                }
                for (c, &cell) in req.live.iter().enumerate() {
                    if let Some(b) = cell {
                        return Err(format!(
                            "non-running request {r} still holds live block {b} at {c} (C12)"
                        ));
                    }
                }
                continue;
            }
            if req.steps.len() > self.max_in_flight {
                return Err(format!(
                    "request {r} has {} steps > max_in_flight {}",
                    req.steps.len(),
                    self.max_in_flight
                ));
            }
            let mut sum_bounds = 0usize;
            let mut seen_unforwarded = false;
            let mut prev_n = req.n;
            let mut prev_rec: &[Token] = &req.rec;
            for (j, st) in req.steps.iter().enumerate() {
                if st.bound == 0 || st.bound > self.max_bound {
                    return Err(format!("request {r} step {j} invalid bound {}", st.bound));
                }
                sum_bounds = sum_bounds.saturating_add(st.bound);
                if st.forwarded {
                    if seen_unforwarded {
                        return Err(format!("request {r} step {j} forwarded out of order"));
                    }
                    if st.base != prev_n
                        || st.top != st.base + st.bound
                        || st.committed_pos <= st.base
                        || st.committed_pos > st.top
                        || st.out.len() <= st.committed_pos
                        || st.out.len() < prev_rec.len()
                        || &st.out[..prev_rec.len()] != prev_rec
                    {
                        return Err(format!("request {r} step {j} malformed forwarded record"));
                    }
                    prev_n = st.committed_pos;
                    prev_rec = &st.out;
                } else {
                    seen_unforwarded = true;
                }
            }
            let upper = req.n.saturating_add(sum_bounds);
            if upper > self.max_len {
                return Err(format!(
                    "request {r} upper {upper} > max_len {}",
                    self.max_len
                ));
            }
            for (c, decl) in self.decls.iter().enumerate() {
                match decl.kind {
                    Kind::Append => {
                        if req.live[c].is_some() {
                            return Err(format!("append context {c} has live block"));
                        }
                        for i in 0..req.n {
                            let in_window = decl.window == 0 || i + decl.window >= req.n;
                            if in_window && req.tab[c][i / self.block_size].is_none() {
                                return Err(format!(
                                    "request {r} ctx {c} missing retained position {i} (C2)"
                                ));
                            }
                        }
                        for (k, &cell) in req.tab[c].iter().enumerate() {
                            let in_reserved =
                                k * self.block_size < upper && (k + 1) * self.block_size > req.n;
                            if in_reserved {
                                match cell {
                                    Some(b) if self.blocks[b].state == BlockState::Private => {}
                                    _ => {
                                        return Err(format!(
                                            "request {r} ctx {c} idx {k} missing private reservation (C9)"
                                        ));
                                    }
                                }
                            }
                            if let Some(b) = cell {
                                if k * self.block_size >= upper {
                                    return Err(format!(
                                        "request {r} ctx {c} idx {k} holds block {b} past upper {upper} (C12)"
                                    ));
                                }
                                if self.blocks[b].group != Some(req.group) {
                                    return Err(format!(
                                        "request {r} holds block {b} in wrong group (C5)"
                                    ));
                                }
                                if self.blocks[b].state == BlockState::Private
                                    && priv_owners.insert(b, (r, c, Some(k))).is_some()
                                {
                                    return Err(format!(
                                        "private block {b} held by multiple slots (C5)"
                                    ));
                                }
                            }
                        }
                        let mut pref_bound = 0usize;
                        for (j, st) in req.steps.iter().enumerate() {
                            pref_bound = pref_bound.saturating_add(st.bound);
                            let step_upper = req.n + pref_bound;
                            for k in 0..self.num_indices {
                                if k * self.block_size < step_upper
                                    && (k + 1) * self.block_size > req.n
                                {
                                    if st.blocks[c][k] != req.tab[c][k] {
                                        return Err(format!(
                                            "request {r} step {j} ctx {c} idx {k} blocks diverge from tab (C5)"
                                        ));
                                    }
                                    if let Some(b) = st.blocks[c][k] {
                                        if self.blocks[b].state != BlockState::Private {
                                            return Err(format!(
                                                "request {r} step {j} block {b} not private (C5)"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Kind::Overwrite => {
                        let Some(lb) = req.live[c] else {
                            return Err(format!("overwrite ctx {c} missing live block"));
                        };
                        if self.blocks[lb].state != BlockState::Private
                            || self.blocks[lb].group != Some(req.group)
                        {
                            return Err(format!("live block {lb} not private in request group"));
                        }
                        if priv_owners.insert(lb, (r, c, None)).is_some() {
                            return Err(format!("live private block {lb} aliased (C5)"));
                        }
                        for &cell in &req.tab[c] {
                            if let Some(b) = cell
                                && (self.blocks[b].state != BlockState::Shared
                                    || self.blocks[b].group != Some(req.group))
                            {
                                return Err(format!("snapshot block {b} not shared in group"));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

