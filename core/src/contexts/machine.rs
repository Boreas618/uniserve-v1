#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

impl Contexts {
    // -----------------------------------------------------------------------
    // 8. Public getters, verified tier loading, and Machine::take dispatch
    // -----------------------------------------------------------------------

    /// Block size in positions.
    pub fn block_size(&self) -> (res: usize)
        ensures
            res == self.spec_block_size(),
    {
        self.block_size
    }

    /// Maximum sequence length.
    pub fn max_len(&self) -> (res: usize)
        ensures
            res == self.spec_max_len(),
    {
        self.max_len
    }

    /// Maximum position advance per in-flight step (`Contexts.tla` `MaxBound`).
    pub fn max_bound(&self) -> (res: usize)
        ensures
            res == self.spec_max_bound(),
    {
        self.max_bound
    }

    /// Maximum concurrent steps in flight per request (`Contexts.tla` `MaxInFlight`).
    pub fn max_in_flight(&self) -> (res: usize)
        ensures
            res == self.spec_max_in_flight(),
    {
        self.max_in_flight
    }

    /// Number of steps currently in flight for `request` (`0` if out of range).
    pub fn in_flight(&self, request: usize) -> (res: usize)
        ensures
            (request as int) < self.spec_reqs().len() ==>
                res as nat == self.spec_reqs()[request as int].steps@.len(),
            (request as int) >= self.spec_reqs().len() ==> res == 0,
    {
        if request < self.reqs.len() {
            self.reqs[request].steps.len()
        } else {
            0
        }
    }

    /// Total positions reserved by in-flight steps of `request` (`Contexts.tla` `SumBounds`).
    pub fn in_flight_positions(&self, request: usize) -> (res: usize)
        requires
            self.wf(),
        ensures
            (request as int) < self.spec_reqs().len()
                && self.spec_reqs()[request as int].state == RequestState::Running ==>
                res as nat == spec_sum_bounds(self.spec_reqs()[request as int].steps@),
            !((request as int) < self.spec_reqs().len()
                && self.spec_reqs()[request as int].state == RequestState::Running) ==>
                res == 0,
    {
        if request < self.reqs.len() && matches!(self.reqs[request].state, RequestState::Running) {
            self.req_sum_bounds(request)
        } else {
            0
        }
    }

    /// Exclusive upper reserved position for running `request` (`Contexts.tla` `Upper`).
    pub fn upper(&self, request: usize) -> (res: usize)
        requires
            self.wf(),
        ensures
            (request as int) < self.spec_reqs().len()
                && self.spec_reqs()[request as int].state == RequestState::Running ==>
                res as int == spec_upper(self.spec_reqs()[request as int]),
            !((request as int) < self.spec_reqs().len()
                && self.spec_reqs()[request as int].state == RequestState::Running) ==>
                res == 0,
    {
        if request < self.reqs.len() && matches!(self.reqs[request].state, RequestState::Running) {
            let sum = self.req_sum_bounds(request);
            self.reqs[request].n + sum
        } else {
            0
        }
    }

    /// Device committed position for running `request` (`Contexts.tla` `DevN`).
    pub fn dev_n(&self, request: usize) -> (res: usize)
        requires
            self.wf(),
        ensures
            (request as int) < self.spec_reqs().len()
                && self.spec_reqs()[request as int].state == RequestState::Running ==>
                res as int == spec_dev_n(self.spec_reqs()[request as int]),
            !((request as int) < self.spec_reqs().len()
                && self.spec_reqs()[request as int].state == RequestState::Running) ==>
                res == 0,
    {
        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            return 0;
        }
        let rc = self.req_ran_count(request);
        if rc == 0 {
            self.reqs[request].n
        } else {
            self.reqs[request].steps[rc - 1].committed_pos
        }
    }

    /// Device token record for `request` (`Contexts.tla` `DevRec`).
    pub fn dev_rec(&self, request: usize) -> (res: Option<&[Token]>)
        requires
            self.wf(),
        ensures
            (request as int) < self.spec_reqs().len() ==> match res {
                Some(s) => s@ == spec_dev_rec(self.spec_reqs()[request as int]),
                None => false,
            },
            (request as int) >= self.spec_reqs().len() ==> res.is_none(),
    {
        if request >= self.reqs.len() {
            return None;
        }
        if !matches!(self.reqs[request].state, RequestState::Running) {
            return Some(self.reqs[request].rec.as_slice());
        }
        let rc = self.req_ran_count(request);
        if rc == 0 {
            Some(self.reqs[request].rec.as_slice())
        } else {
            Some(self.reqs[request].steps[rc - 1].out.as_slice())
        }
    }

    /// Current declaration version.
    pub fn version(&self) -> (res: usize)
        ensures
            res == self.spec_ver(),
    {
        self.ver
    }

    /// Context declarations currently active.
    pub fn decls(&self) -> (res: &[ContextDecl])
        ensures
            res@ == self.spec_decls(),
    {
        self.decls.as_slice()
    }

    /// Pool blocks.
    pub fn blocks(&self) -> (res: &[Block])
        ensures
            res@ == self.spec_blocks(),
    {
        self.blocks.as_slice()
    }

    /// Requests tracked by the machine.
    pub fn requests(&self) -> (res: &[Request])
        ensures
            res@ == self.spec_reqs(),
    {
        self.reqs.as_slice()
    }

    /// Committed token prefixes recorded across all requests (`Contexts.tla` `ever`).
    pub fn committed_prefixes(&self) -> (res: &PrefixSet)
        ensures
            res@ =~= self.spec_ever(),
    {
        &self.ever
    }

    /// Number of free pool blocks.
    pub fn free_blocks(&self) -> (res: usize)
        ensures
            res == self.spec_free_count(),
    {
        self.free_count
    }

    /// Blocks currently used in `group`.
    pub fn group_used(&self, group: usize) -> (res: usize)
        ensures
            (group as int) < self.spec_used().len() ==> res == self.spec_used()[group as int],
            (group as int) >= self.spec_used().len() ==> res == 0,
    {
        if group < self.used.len() {
            self.used[group]
        } else {
            0
        }
    }

    /// Shared block index in `group` matching `key`, if any.
    pub fn lookup(&self, group: usize, key: &BlockKey) -> (res: Option<usize>)
        ensures
            match res {
                Some(b) => {
                    &&& (b as int) < self.spec_blocks().len()
                    &&& self.spec_blocks()[b as int].spec_state() == BlockState::Shared
                    &&& self.spec_blocks()[b as int].spec_group() == Some(group)
                    &&& self.spec_blocks()[b as int].spec_key().is_some()
                    &&& self.spec_blocks()[b as int].spec_key().unwrap().spec_view() == key.spec_view()
                }
                None => !self.has_shared_key(group, key.spec_view()),
            },
    {
        let nb = self.blocks.len();
        let mut b: usize = 0;
        while b < nb
            invariant
                0 <= b <= nb,
                nb == self.blocks@.len(),
                forall|i: int| 0 <= i < b as int ==> !(
                    self.blocks@[i].state == BlockState::Shared
                    && self.blocks@[i].group == Some(group)
                    && match self.blocks@[i].key {
                        Some(bk) => bk.spec_view() == key.spec_view(),
                        None => false,
                    }
                ),
            decreases nb - b,
        {
            if matches!(self.blocks[b].state, BlockState::Shared) {
                if let Some(bg) = self.blocks[b].group {
                    if bg == group {
                        if let Some(ref bk) = self.blocks[b].key {
                            if key_eq(bk, key) {
                                return Some(b);
                            }
                        }
                    }
                }
            }
            b = b + 1;
        }
        None
    }

    /// Computes the logical [`BlockKey`] for context `ctx`, token sequence `tokens`, and block
    /// index `block_idx` (`Append` prefix/content block or `Overwrite` boundary snapshot).
    pub fn key_for(&self, ctx: usize, tokens: &[Token], block_idx: usize) -> (res: Option<BlockKey>)
        requires
            self.wf(),
    {
        if ctx >= self.decls.len() {
            return None;
        }
        let bs = self.block_size;
        let max_idx = usize::MAX / bs;
        if block_idx >= max_idx {
            return None;
        }
        let next_idx = block_idx + 1;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(usize::MAX as int, bs as int);
            vstd::arithmetic::div_mod::lemma_mod_bound(usize::MAX as int, bs as int);
            assert((next_idx as int) * (bs as int) <= usize::MAX as int) by (nonlinear_arith)
                requires
                    bs >= 1,
                    next_idx <= max_idx,
                    (bs as int) * (max_idx as int) <= usize::MAX as int;
            assert((block_idx as int) * (bs as int) <= (next_idx as int) * (bs as int)) by (nonlinear_arith)
                requires bs >= 1, next_idx == block_idx + 1;
        }
        let end = next_idx * bs;
        if end > tokens.len() {
            return None;
        }
        match self.decls[ctx].kind {
            Kind::Append => {
                if self.decls[ctx].by_content {
                    let start = block_idx * bs;
                    let toks = slice_token_slice(tokens, start, end);
                    Some(BlockKey {
                        ver: self.ver,
                        ctx,
                        form: KeyForm::Content,
                        tokens: toks,
                    })
                } else {
                    let toks = slice_token_slice(tokens, 0, end);
                    Some(BlockKey {
                        ver: self.ver,
                        ctx,
                        form: KeyForm::Prefix,
                        tokens: toks,
                    })
                }
            }
            Kind::Overwrite => {
                let toks = slice_token_slice(tokens, 0, end);
                Some(BlockKey {
                    ver: self.ver,
                    ctx,
                    form: KeyForm::Snapshot,
                    tokens: toks,
                })
            }
        }
    }

    /// Whether `request` holds `block` in either `tab` or `live`.
    pub fn holds(&self, request: usize, block: usize) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> ((request as int) < self.spec_reqs().len() && self.spec_holds(request as int, block as int)),
    {
        if request >= self.reqs.len() {
            return false;
        }
        let nc = self.decls.len();
        let ni = self.num_indices;
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                (request as int) < self.reqs@.len(),
                forall|cc: int| 0 <= cc < c as int ==> self.reqs@[request as int].live@[cc] != Some(block),
                forall|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int ==>
                    self.reqs@[request as int].tab@[cc]@[kk] != Some(block),
            decreases nc - c,
        {
            if let Some(lb) = self.reqs[request].live[c] {
                if lb == block {
                    proof {
                        assert(self.spec_holds_live(request as int, block as int));
                    }
                    return true;
                }
            }
            let mut k: usize = 0;
            while k < ni
                invariant
                    self.wf(),
                    0 <= c < nc,
                    0 <= k <= ni,
                    nc == self.decls@.len(),
                    ni == self.num_indices,
                    (request as int) < self.reqs@.len(),
                    forall|kk: int| 0 <= kk < k as int ==>
                        self.reqs@[request as int].tab@[c as int]@[kk] != Some(block),
                decreases ni - k,
            {
                if let Some(tb) = self.reqs[request].tab[c][k] {
                    if tb == block {
                        proof {
                            assert(self.spec_holds_tab(request as int, block as int));
                        }
                        return true;
                    }
                }
                k = k + 1;
            }
            c = c + 1;
        }
        false
    }

    fn key_is_well_formed(&self, key: &BlockKey) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok ==> {
                &&& 1 <= key.ver <= self.ver
                &&& match key.form {
                    KeyForm::Content => {
                        &&& key.tokens@.len() == self.block_size as nat
                        &&& (key.ver == self.ver ==> (
                            (key.ctx as int) < self.decls@.len()
                            && self.decls@[key.ctx as int].kind == Kind::Append
                            && self.decls@[key.ctx as int].by_content
                        ))
                    }
                    KeyForm::Prefix => {
                        &&& key.tokens@.len() >= self.block_size as nat
                        &&& key.tokens@.len() % (self.block_size as nat) == 0
                        &&& (key.ver == self.ver ==> (
                            (key.ctx as int) < self.decls@.len()
                            && self.decls@[key.ctx as int].kind == Kind::Append
                            && !self.decls@[key.ctx as int].by_content
                        ))
                    }
                    KeyForm::Snapshot => {
                        &&& key.tokens@.len() >= self.block_size as nat
                        &&& key.tokens@.len() % (self.block_size as nat) == 0
                        &&& (key.ver == self.ver ==> (
                            (key.ctx as int) < self.decls@.len()
                            && self.decls@[key.ctx as int].kind == Kind::Overwrite
                        ))
                    }
                }
            },
    {
        if key.ver == 0 || key.ver > self.ver {
            return false;
        }
        let bs = self.block_size;
        let tlen = key.tokens.len();
        match key.form {
            KeyForm::Content => {
                if tlen != bs {
                    return false;
                }
                if key.ver == self.ver {
                    if key.ctx >= self.decls.len()
                        || !matches!(self.decls[key.ctx].kind, Kind::Append)
                        || !self.decls[key.ctx].by_content
                    {
                        return false;
                    }
                }
                true
            }
            KeyForm::Prefix => {
                if tlen < bs || tlen % bs != 0 {
                    return false;
                }
                if key.ver == self.ver {
                    if key.ctx >= self.decls.len()
                        || !matches!(self.decls[key.ctx].kind, Kind::Append)
                        || self.decls[key.ctx].by_content
                    {
                        return false;
                    }
                }
                true
            }
            KeyForm::Snapshot => {
                if tlen < bs || tlen % bs != 0 {
                    return false;
                }
                if key.ver == self.ver {
                    if key.ctx >= self.decls.len()
                        || !matches!(self.decls[key.ctx].kind, Kind::Overwrite)
                    {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Materializes a shared block fetched from an external tier (`"host"`, `"mock"`, or remote
    /// store) directly into `group` under `key`, preserving C1–C6, C9, C10, C12 invariants.
    /// Returns the existing block if already cached on device, or `None` if `group` lacks capacity
    /// or `key` is invalid.
    pub fn load_tier_block(&mut self, group: usize, key: BlockKey) -> (res: Option<usize>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).coherent(),
            final(self).retained(),
            final(self).keyed(),
            final(self).snapshotted(),
            final(self).isolated(),
            final(self).bounded(),
            final(self).reserved(),
            final(self).published(),
            final(self).released(),
    {
        if group >= self.caps.len() {
            proof { self.lemma_wf_implies_safety(); }
            return None;
        }
        if let Some(existing) = self.lookup_shared(group, &key) {
            proof { self.lemma_wf_implies_safety(); }
            return Some(existing);
        }
        if !self.key_is_well_formed(&key) {
            proof { self.lemma_wf_implies_safety(); }
            return None;
        }
        if self.used[group] >= self.caps[group] || self.free_count == 0 {
            proof { self.lemma_wf_implies_safety(); }
            return None;
        }
        if matches!(key.form, KeyForm::Prefix | KeyForm::Snapshot) {
            let ghost pre = *self;
            let pref = clone_tokens(&key.tokens);
            self.ever.insert(pref);
            proof {
                assert(self.state_config_wf());
                assert(self.config_wf());
                assert(self.block_inv()) by {
                    assert forall|b: int| 0 <= b < self.blocks@.len() implies {
                        let blk = #[trigger] self.blocks@[b];
                        blk.state == BlockState::Shared ==> match blk.key {
                            Some(k) => self.valid_key(k.spec_view()),
                            None => false,
                        }
                    } by {
                        let blk = self.blocks@[b];
                        if blk.state == BlockState::Shared {
                            let k = blk.key.unwrap();
                            assert(pre.valid_key(k.spec_view()));
                        }
                    };
                };
                assert(self.count_inv());
                assert(self.req_inv());
                assert(self.step_inv()) by { reveal(Contexts::step_inv); };
                assert(self.content_inv()) by { reveal(Contexts::content_inv); };
                Self::lemma_same_holds_preserves_retained_priv(&pre, self);
            }
        }
        let b = self.alloc_shared_block(group, key);
        proof { self.lemma_wf_implies_safety(); }
        Some(b)
    }

    fn emit(&mut self, out: Output)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_stutter(*old(self), *final(self)),
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).blocks@ == old(self).blocks@,
            final(self).reqs@ == old(self).reqs@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
    {
        self.outputs.push_back(out);
        proof {
            assert(self.state_config_wf());
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            assert(self.step_inv()) by { reveal(Contexts::step_inv); };
            assert(self.content_inv()) by { reveal(Contexts::content_inv); };
            assert(self.retained_inv()) by { reveal(Contexts::retained_inv); };
            assert forall|rr: int, bb: int| 0 <= rr < self.reqs@.len() && 0 <= bb < self.blocks@.len()
                implies self.spec_holds(rr, bb) == old(self).spec_holds(rr, bb)
            by {};
            assert(self.priv_unique()) by { reveal(Contexts::priv_unique); };
        }
    }

    proof fn lemma_stutter_same_sets(pre: Contexts, mid: Contexts, post: Contexts)
        requires
            spec_stutter(mid, post),
        ensures
            post.free_set() =~= mid.free_set(),
            forall|g: int| 0 <= g < mid.caps@.len() ==>
                (#[trigger] post.group_used_set(g)) =~= mid.group_used_set(g),
            spec_counters_match(mid) ==> spec_counters_match(post),
            pre.blocks@.len() == mid.blocks@.len() ==>
                spec_alloc_set(pre, post) =~= spec_alloc_set(pre, mid),
    {
        assert(post.free_set() =~= mid.free_set());
        assert forall|g: int| 0 <= g < mid.caps@.len() implies
            (#[trigger] post.group_used_set(g)) =~= mid.group_used_set(g)
        by {};
        if pre.blocks@.len() == mid.blocks@.len() {
            assert(spec_alloc_set(pre, post) =~= spec_alloc_set(pre, mid));
        }
    }

    proof fn lemma_stutter_right_add_request(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        home: usize,
        prompt: Seq<Token>,
    )
        requires
            spec_add_request(pre, mid, home, prompt),
            spec_stutter(mid, post),
        ensures
            spec_add_request(pre, post, home, prompt),
    {
        reveal(spec_add_request);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_admit(pre: Contexts, mid: Contexts, post: Contexts, r: usize)
        requires
            spec_admit(pre, mid, r),
            spec_stutter(mid, post),
        ensures
            spec_admit(pre, post, r),
    {
        reveal(spec_admit);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_pick(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        r: usize,
        bound: usize,
    )
        requires
            spec_pick(pre, mid, r, bound),
            spec_stutter(mid, post),
        ensures
            spec_pick(pre, post, r, bound),
    {
        reveal(spec_pick);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_forward(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        r: usize,
        tokens: Seq<Token>,
    )
        requires
            spec_forward(pre, mid, r, tokens),
            spec_stutter(mid, post),
        ensures
            spec_forward(pre, post, r, tokens),
    {
        reveal(spec_forward);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_commit(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        r: usize,
        take_snaps: Seq<bool>,
    )
        requires
            spec_commit(pre, mid, r, take_snaps),
            spec_stutter(mid, post),
        ensures
            spec_commit(pre, post, r, take_snaps),
    {
        reveal(spec_commit);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_discard(pre: Contexts, mid: Contexts, post: Contexts, r: usize)
        requires
            spec_discard(pre, mid, r),
            spec_stutter(mid, post),
        ensures
            spec_discard(pre, post, r),
    {
        reveal(spec_discard);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_preempt(pre: Contexts, mid: Contexts, post: Contexts, r: usize)
        requires
            spec_preempt(pre, mid, r),
            spec_stutter(mid, post),
        ensures
            spec_preempt(pre, post, r),
    {
        reveal(spec_preempt);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_reclaim(pre: Contexts, mid: Contexts, post: Contexts, b: usize)
        requires
            spec_reclaim(pre, mid, b),
            spec_stutter(mid, post),
        ensures
            spec_reclaim(pre, post, b),
    {
        reveal(spec_reclaim);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_fault(pre: Contexts, mid: Contexts, post: Contexts)
        requires
            spec_fault(pre, mid),
            spec_stutter(mid, post),
        ensures
            spec_fault(pre, post),
    {
        reveal(spec_fault);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_stutter_right_replace(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        decls: Option<Seq<ContextDecl>>,
    )
        requires
            spec_replace(pre, mid, decls),
            spec_stutter(mid, post),
        ensures
            spec_replace(pre, post, decls),
    {
        reveal(spec_replace);
        Self::lemma_stutter_same_sets(pre, mid, post);
    }

    proof fn lemma_spec_move_priv_distinct_eq(mid: Contexts, post: Contexts, r: usize)
        requires
            spec_move_priv_distinct(mid, r),
            post.spec_decls() == mid.spec_decls(),
            post.spec_num_indices() == mid.spec_num_indices(),
            post.spec_reqs() == mid.spec_reqs(),
            post.spec_blocks() == mid.spec_blocks(),
        ensures
            spec_move_priv_distinct(post, r),
    {
        reveal(spec_move_priv_distinct);
    }

    proof fn lemma_stutter_right_move(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        r: usize,
        g2: usize,
    )
        requires
            spec_move(pre, mid, r, g2),
            spec_stutter(mid, post),
        ensures
            spec_move(pre, post, r, g2),
    {
        reveal(spec_move);
        Self::lemma_stutter_same_sets(pre, mid, post);
        assert(post.spec_reqs() == mid.spec_reqs());
        assert(post.spec_blocks() == mid.spec_blocks());
        assert(post.spec_decls() == mid.spec_decls());
        assert(post.spec_num_indices() == mid.spec_num_indices());
        assert forall|b: int| 0 <= b < mid.blocks@.len() implies
            post.spec_holds(r as int, b) == mid.spec_holds(r as int, b)
        by {};
        if pre.reqs@[r as int].state != RequestState::Waiting {
            Self::lemma_spec_move_priv_distinct_eq(mid, post, r);
        }
    }

    fn take_add_request(&mut self, home: usize, prompt: Vec<Token>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_add_request(*old(self), *final(self), home, prompt@) || spec_stutter(*old(self), *final(self)),
    {
        let ghost prompt_spec = prompt@;
        if home >= self.caps.len()
            || prompt.is_empty()
            || prompt.len() >= self.max_len
            || self.reqs.len() == usize::MAX
        {
            self.emit(Output::Rejected {
                reason: "invalid home group or prompt length",
            });
            return;
        }
        let id = self.add_request(home, prompt);
        let ghost mid = *self;
        self.emit(Output::Added { request: id });
        proof {
            Self::lemma_stutter_right_add_request(*old(self), mid, *self, home, prompt_spec);
        }
    }

    fn take_admit(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_admit(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        match self.admit_inner(request) {
            Some((group, prefix, live_blocks)) => {
                let ghost mid = *self;
                self.emit(Output::Admitted {
                    request,
                    group,
                    prefix,
                    live_blocks,
                });
                proof {
                    Self::lemma_stutter_right_admit(*old(self), mid, *self, request);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "cannot admit request",
                });
            }
        }
    }

    fn take_pick(&mut self, request: usize, bound: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_pick(*old(self), *final(self), request, bound) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        match self.pick_inner(request, bound) {
            Some((base, top, allocated)) => {
                let ghost mid = *self;
                self.emit(Output::Picked {
                    request,
                    base,
                    top,
                    allocated,
                });
                proof {
                    Self::lemma_stutter_right_pick(*old(self), mid, *self, request, bound);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "cannot pick step",
                });
            }
        }
    }

    fn take_forward(&mut self, request: usize, tokens: Vec<Token>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_forward(*old(self), *final(self), request, tokens@) || spec_stutter(*old(self), *final(self)),
    {
        let ghost tokens_spec = tokens@;
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        if self.forward(request, tokens) {
            let ghost mid = *self;
            self.emit(Output::Forwarded { request });
            proof {
                Self::lemma_stutter_right_forward(*old(self), mid, *self, request, tokens_spec);
            }
        } else {
            self.emit(Output::Rejected {
                reason: "cannot forward step",
            });
        }
    }

    fn take_commit(&mut self, request: usize, snapshots: Vec<usize>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            (exists|take_snaps: Seq<bool>|
                spec_commit(*old(self), *final(self), request, take_snaps))
            || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        match self.commit_inner(request, &snapshots) {
            Some((committed_pos, done, published, freed, protect_read_only)) => {
                let ghost mid = *self;
                self.emit(Output::Committed {
                    request,
                    committed_pos,
                    done,
                    published,
                    freed,
                    protect_read_only,
                });
                proof {
                    let take_snaps = choose|take_snaps: Seq<bool>|
                        spec_commit(*old(self), mid, request, take_snaps);
                    Self::lemma_stutter_right_commit(
                        *old(self), mid, *self, request, take_snaps,
                    );
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "cannot commit step",
                });
            }
        }
    }

    fn take_discard(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_discard(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        match self.discard_inner(request) {
            Some(freed) => {
                let ghost mid = *self;
                self.emit(Output::Discarded { request, freed });
                proof {
                    Self::lemma_stutter_right_discard(*old(self), mid, *self, request);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "cannot discard request without in-flight steps",
                });
            }
        }
    }

    fn take_preempt(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_preempt(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        match self.preempt_inner(request) {
            Some(freed) => {
                let ghost mid = *self;
                self.emit(Output::Preempted { request, freed });
                proof {
                    Self::lemma_stutter_right_preempt(*old(self), mid, *self, request);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "cannot preempt request that is not idle running",
                });
            }
        }
    }

    fn take_reclaim(&mut self, block: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_reclaim(*old(self), *final(self), block) || spec_stutter(*old(self), *final(self)),
    {
        if block >= self.blocks.len() {
            self.emit(Output::Rejected {
                reason: "block is not an unheld shared block",
            });
            return;
        }
        if self.reclaim(block) {
            let ghost mid = *self;
            self.emit(Output::Reclaimed { block });
            proof {
                Self::lemma_stutter_right_reclaim(*old(self), mid, *self, block);
            }
        } else {
            self.emit(Output::Rejected {
                reason: "block is not an unheld shared block",
            });
        }
    }

    fn take_fault(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_fault(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        match self.fault_inner() {
            Some((reset, kept, freed)) => {
                let ghost mid = *self;
                self.emit(Output::FaultRecovered { reset, kept, freed });
                proof {
                    Self::lemma_stutter_right_fault(*old(self), mid, *self);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "no in-flight steps to fault",
                });
            }
        }
    }

    fn take_replace(&mut self, decls: Option<Vec<ContextDecl>>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_replace(
                *old(self),
                *final(self),
                match decls {
                    Some(ds) => Some(ds@),
                    None => None,
                },
            ) || spec_stutter(*old(self), *final(self)),
    {
        let ghost decls_spec: Option<Seq<ContextDecl>> = match &decls {
            Some(ds) => Some(ds@),
            None => None,
        };
        if self.ver == usize::MAX {
            self.emit(Output::Rejected {
                reason: "declaration version overflow",
            });
            return;
        }
        match self.replace_inner(decls) {
            Some((ver, freed)) => {
                let ghost mid = *self;
                self.emit(Output::Replaced { ver, freed });
                proof {
                    Self::lemma_stutter_right_replace(*old(self), mid, *self, decls_spec);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "cannot replace declarations while a step is in flight",
                });
            }
        }
    }

    fn take_move_group(&mut self, request: usize, group: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_move(*old(self), *final(self), request, group) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        if group >= self.caps.len() {
            self.emit(Output::Rejected {
                reason: "invalid group move",
            });
            return;
        }
        match self.move_group_inner(request, group) {
            Some((from, copies, freed)) => {
                let ghost mid = *self;
                self.emit(Output::MovedGroup {
                    request,
                    from,
                    to: group,
                    copies,
                    freed,
                });
                proof {
                    Self::lemma_stutter_right_move(*old(self), mid, *self, request, group);
                }
            }
            None => {
                self.emit(Output::Rejected {
                    reason: "invalid group move",
                });
            }
        }
    }
}

impl Machine for Contexts {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        match input {
            Input::AddRequest { home, prompt } =>
                spec_add_request(pre, post, home, prompt@) || spec_stutter(pre, post),
            Input::Admit { request } =>
                spec_admit(pre, post, request) || spec_stutter(pre, post),
            Input::Pick { request, bound } =>
                spec_pick(pre, post, request, bound) || spec_stutter(pre, post),
            Input::Forward { request, tokens } =>
                spec_forward(pre, post, request, tokens@) || spec_stutter(pre, post),
            Input::Commit { request, snapshots: _ } =>
                (exists|take_snaps: Seq<bool>|
                    spec_commit(pre, post, request, take_snaps))
                || spec_stutter(pre, post),
            Input::Discard { request } =>
                spec_discard(pre, post, request) || spec_stutter(pre, post),
            Input::Preempt { request } =>
                spec_preempt(pre, post, request) || spec_stutter(pre, post),
            Input::Reclaim { block } =>
                spec_reclaim(pre, post, block) || spec_stutter(pre, post),
            Input::Fault =>
                spec_fault(pre, post) || spec_stutter(pre, post),
            Input::Replace { decls } =>
                spec_replace(
                    pre,
                    post,
                    match decls {
                        Some(ds) => Some(ds@),
                        None => None,
                    },
                ) || spec_stutter(pre, post),
            Input::MoveGroup { request, group } =>
                spec_move(pre, post, request, group) || spec_stutter(pre, post),
        }
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::AddRequest { home, prompt } => self.take_add_request(home, prompt),
            Input::Admit { request } => self.take_admit(request),
            Input::Pick { request, bound } => self.take_pick(request, bound),
            Input::Forward { request, tokens } => self.take_forward(request, tokens),
            Input::Commit { request, snapshots } => self.take_commit(request, snapshots),
            Input::Discard { request } => self.take_discard(request),
            Input::Preempt { request } => self.take_preempt(request),
            Input::Reclaim { block } => self.take_reclaim(block),
            Input::Fault => self.take_fault(),
            Input::Replace { decls } => self.take_replace(decls),
            Input::MoveGroup { request, group } => self.take_move_group(request, group),
        }
    }

    fn next(&mut self) -> Option<Output> {
        let out = self.outputs.pop_front();
        proof {
            assert(self.state_config_wf());
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            assert(self.step_inv()) by { reveal(Contexts::step_inv); };
            assert(self.content_inv()) by { reveal(Contexts::content_inv); };
            assert(self.retained_inv()) by { reveal(Contexts::retained_inv); };
            assert forall|rr: int, bb: int| 0 <= rr < self.reqs@.len() && 0 <= bb < self.blocks@.len()
                implies self.spec_holds(rr, bb) == old(self).spec_holds(rr, bb)
            by {};
            assert(self.priv_unique()) by { reveal(Contexts::priv_unique); };
        }
        out
    }
}


} // verus!
