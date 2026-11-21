#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

#[cfg(verus_keep_ghost)]
use super::proofs::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

impl Contexts {
    // -----------------------------------------------------------------------
    // 7. Commit (`Commit(r)`)
    // -----------------------------------------------------------------------

    pub open(super) spec fn commit_unheld(&self, c: int, k: int, m: int) -> bool {
        self.decls@[c].window > 0
            && (k + 1) * (self.block_size as int) + (self.decls@[c].window as int) <= m
    }

    pub open(super) spec fn count_new_snaps_from(
        &self,
        g: usize,
        inp: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
        c: int,
    ) -> nat
        decreases (if 0 <= c <= self.spec_decls().len() { self.spec_decls().len() - c } else { 0 }),
    {
        if c < 0 || c >= self.decls@.len() {
            0
        } else {
            let rest = self.count_new_snaps_from(g, inp, boundary, take_snaps, c + 1);
            if take_snaps[c]
                && !self.has_shared_key(g, snap_key_spec(self.ver as nat, c as nat, inp, boundary))
            {
                rest + 1
            } else {
                rest
            }
        }
    }

    proof fn lemma_count_new_snaps_same_after_snap(
        &self,
        after: &Self,
        g: usize,
        inp: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
        c0: int,
        c: int,
        b_new: int,
    )
        requires
            self.decls@ == after.decls@,
            self.ver == after.ver,
            self.blocks@.len() == after.blocks@.len(),
            0 <= b_new < self.blocks@.len(),
            forall|i: int| 0 <= i < self.blocks@.len() && i != b_new ==>
                after.blocks@[i] == self.blocks@[i],
            self.blocks@[b_new].state == BlockState::Free,
            after.blocks@[b_new].state == BlockState::Shared,
            after.blocks@[b_new].key.is_some(),
            after.blocks@[b_new].key.unwrap().ctx as int == c0,
            0 <= c0 < c,
            c <= self.decls@.len(),
            take_snaps.len() == self.decls@.len(),
        ensures
            after.count_new_snaps_from(g, inp, boundary, take_snaps, c)
                == self.count_new_snaps_from(g, inp, boundary, take_snaps, c),
        decreases self.decls@.len() - c,
    {
        if c < self.decls@.len() {
            let key = snap_key_spec(self.ver as nat, c as nat, inp, boundary);
            assert(after.has_shared_key(g, key) == self.has_shared_key(g, key)) by {
                if after.has_shared_key(g, key) {
                    let b = choose|b: int| 0 <= b < after.blocks@.len()
                        && after.blocks@[b].state == BlockState::Shared
                        && after.blocks@[b].group == Some(g)
                        && match after.blocks@[b].key {
                            Some(bk) => bk.spec_view() == key,
                            None => false,
                        };
                    assert(b != b_new);
                    assert(self.blocks@[b] == after.blocks@[b]);
                }
                if self.has_shared_key(g, key) {
                    let b = choose|b: int| 0 <= b < self.blocks@.len()
                        && self.blocks@[b].state == BlockState::Shared
                        && self.blocks@[b].group == Some(g)
                        && match self.blocks@[b].key {
                            Some(bk) => bk.spec_view() == key,
                            None => false,
                        };
                    assert(b != b_new);
                    assert(after.blocks@[b] == self.blocks@[b]);
                }
            };
            self.lemma_count_new_snaps_same_after_snap(
                after, g, inp, boundary, take_snaps, c0, c + 1, b_new,
            );
        }
    }

    fn commit_count_new_snaps(
        &self,
        g: usize,
        inp: &Vec<Token>,
        boundary: usize,
        take_snaps: &Vec<bool>,
    ) -> (cnt: usize)
        requires
            self.wf(),
            (g as int) < self.caps@.len(),
            take_snaps@.len() == self.decls@.len(),
            (boundary as int) <= inp@.len(),
            forall|c: int| 0 <= c < self.decls@.len() && take_snaps@[c] ==>
                self.decls@[c].kind == Kind::Overwrite && boundary > 0,
        ensures
            cnt as nat == self.count_new_snaps_from(g, inp@, boundary as int, take_snaps@, 0),
    {
        let nc = self.decls.len();
        let mut c: usize = nc;
        let mut cnt: usize = 0;
        while c > 0
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                (g as int) < self.caps@.len(),
                take_snaps@.len() == nc as int,
                (boundary as int) <= inp@.len(),
                cnt <= nc - c,
                cnt as nat == self.count_new_snaps_from(g, inp@, boundary as int, take_snaps@, c as int),
                forall|cc: int| 0 <= cc < nc as int && take_snaps@[cc] ==>
                    self.decls@[cc].kind == Kind::Overwrite && boundary > 0,
            decreases c,
        {
            c = c - 1;
            if take_snaps[c] {
                let key = self.make_snap_key(c, inp, boundary);
                if self.lookup_shared(g, &key).is_none() {
                    cnt = cnt + 1;
                }
            }
        }
        cnt
    }

    proof fn lemma_count_new_snaps_same_state(
        &self,
        other: &Self,
        g: usize,
        inp: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
        c: int,
    )
        requires
            self.decls@ == other.decls@,
            self.ver == other.ver,
            self.blocks@ == other.blocks@,
            0 <= c <= self.decls@.len(),
            take_snaps.len() == self.decls@.len(),
        ensures
            other.count_new_snaps_from(g, inp, boundary, take_snaps, c)
                == self.count_new_snaps_from(g, inp, boundary, take_snaps, c),
        decreases self.decls@.len() - c,
    {
        if c < self.decls@.len() {
            let key = snap_key_spec(self.ver as nat, c as nat, inp, boundary);
            assert(other.has_shared_key(g, key) == self.has_shared_key(g, key));
            self.lemma_count_new_snaps_same_state(other, g, inp, boundary, take_snaps, c + 1);
        }
    }

    fn commit_extend_ever(&mut self, r2: &Vec<Token>, m: usize)
        requires
            old(self).wf(),
            (m as int) <= r2@.len(),
        ensures
            final(self).wf(),
            final(self).ever@ =~= add_prefixes(old(self).ever@, r2@, m as nat),
            forall|p: Seq<Token>| old(self).ever@.contains(p) ==> final(self).ever@.contains(p),
            forall|d: int| 1 <= d <= m as int ==> final(self).ever@.contains(r2@.subrange(0, d)),
            final(self).reqs@ == old(self).reqs@,
            final(self).blocks@ == old(self).blocks@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).ver == old(self).ver,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
    {
        let mut d: usize = 0;
        while d < m
            invariant
                0 <= d <= m,
                (m as int) <= r2@.len(),
                self.ever.wf(),
                self.ever@ =~= add_prefixes(old(self).ever@, r2@, d as nat),
                self.reqs@ == old(self).reqs@,
                self.blocks@ == old(self).blocks@,
                self.decls@ == old(self).decls@,
                self.caps@ == old(self).caps@,
                self.used@ == old(self).used@,
                self.free_count == old(self).free_count,
                self.ver == old(self).ver,
                self.block_size == old(self).block_size,
                self.max_len == old(self).max_len,
                self.max_bound == old(self).max_bound,
                self.max_in_flight == old(self).max_in_flight,
                self.num_indices == old(self).num_indices,
                self.outputs == old(self).outputs,
            decreases m - d,
        {
            let next_d = d + 1;
            let pref = slice_tokens(r2, 0, next_d);
            self.ever.insert(pref);
            d = next_d;
        }
        proof {
            lemma_add_prefixes_props(old(self).ever@, r2@, m as nat);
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
                        assert(old(self).valid_key(k.spec_view()));
                    }
                };
            };
            assert(self.count_inv());
            assert(self.req_inv());
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
            };
            assert forall|rr: int, bb: int| 0 <= rr < self.reqs@.len() && 0 <= bb < self.blocks@.len()
                implies self.spec_holds(rr, bb) == old(self).spec_holds(rr, bb)
            by {};
            assert(self.priv_unique()) by {
                reveal(Contexts::priv_unique);
            };
        }
    }

    #[verifier::opaque]
    spec fn spec_commit_snaps_frame(
        old_m: Contexts,
        new_m: Contexts,
        g: usize,
        r2: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
    ) -> bool {
        let nc = old_m.decls@.len() as int;
        let nb = old_m.blocks@.len() as int;
        let bs = old_m.block_size as nat;
        &&& new_m.blocks@.len() == nb
        &&& forall|b: int| 0 <= b < nb && old_m.blocks@[b].state != BlockState::Free ==>
            new_m.blocks@[b] == old_m.blocks@[b]
        &&& forall|b: int| 0 <= b < nb && (#[trigger] new_m.blocks@[b]) != old_m.blocks@[b] ==> {
            &&& old_m.blocks@[b].state == BlockState::Free
            &&& exists|c: int|
                0 <= c < nc
                && take_snaps[c]
                && !old_m.has_shared_key(g, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary))
                && new_m.blocks@[b].state == BlockState::Shared
                && new_m.blocks@[b].group == Some(g)
                && new_m.blocks@[b].key.is_some()
                && new_m.blocks@[b].key.unwrap().spec_view() == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                && new_m.blocks@[b].val@ =~= key_content(snap_key_spec(old_m.ver as nat, c as nat, r2, boundary), bs)
        }
    }

    proof fn lemma_commit_snaps_step(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        g: usize,
        r2: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
        c: int,
        b_alloc: usize,
    )
        requires
            0 <= c < init.decls@.len(),
            take_snaps.len() == init.decls@.len(),
            take_snaps[c],
            (b_alloc as int) < init.blocks@.len(),
            pre.blocks@.len() == init.blocks@.len(),
            cur.blocks@.len() == init.blocks@.len(),
            Self::spec_commit_snaps_frame(init, pre, g, r2, boundary, take_snaps),
            !pre.has_shared_key(g, snap_key_spec(init.ver as nat, c as nat, r2, boundary)),
            pre.blocks@[b_alloc as int].state == BlockState::Free,
            forall|j: int| 0 <= j < init.blocks@.len() && j != b_alloc as int ==>
                cur.blocks@[j] == pre.blocks@[j],
            cur.blocks@[b_alloc as int].state == BlockState::Shared,
            cur.blocks@[b_alloc as int].group == Some(g),
            cur.blocks@[b_alloc as int].key.is_some(),
            cur.blocks@[b_alloc as int].key.unwrap().spec_view() == snap_key_spec(init.ver as nat, c as nat, r2, boundary),
            cur.blocks@[b_alloc as int].val@ =~= key_content(snap_key_spec(init.ver as nat, c as nat, r2, boundary), init.block_size as nat),
        ensures
            Self::spec_commit_snaps_frame(init, cur, g, r2, boundary, take_snaps),
    {
        reveal(Contexts::spec_commit_snaps_frame);
        let nc = init.decls@.len() as int;
        let nb = init.blocks@.len() as int;
        let bs = init.block_size as nat;
        let sk = snap_key_spec(init.ver as nat, c as nat, r2, boundary);
        assert(!init.has_shared_key(g, sk)) by {
            if init.has_shared_key(g, sk) {
                let sb = choose|sb: int| 0 <= sb < nb
                    && init.blocks@[sb].state == BlockState::Shared
                    && init.blocks@[sb].group == Some(g)
                    && init.blocks@[sb].key.is_some()
                    && init.blocks@[sb].key.unwrap().spec_view() == sk;
                assert(pre.blocks@[sb] == init.blocks@[sb]);
                assert(pre.has_shared_key(g, sk));
            }
        };
        assert(init.blocks@[b_alloc as int].state == BlockState::Free) by {
            if init.blocks@[b_alloc as int].state != BlockState::Free {
                assert(pre.blocks@[b_alloc as int] == init.blocks@[b_alloc as int]);
            }
        };
        assert forall|b: int| 0 <= b < nb && (#[trigger] cur.blocks@[b]) != init.blocks@[b] implies {
            &&& init.blocks@[b].state == BlockState::Free
            &&& exists|cc: int|
                0 <= cc < nc
                && take_snaps[cc]
                && !init.has_shared_key(g, snap_key_spec(init.ver as nat, cc as nat, r2, boundary))
                && cur.blocks@[b].state == BlockState::Shared
                && cur.blocks@[b].group == Some(g)
                && cur.blocks@[b].key.is_some()
                && cur.blocks@[b].key.unwrap().spec_view() == snap_key_spec(init.ver as nat, cc as nat, r2, boundary)
                && cur.blocks@[b].val@ =~= key_content(snap_key_spec(init.ver as nat, cc as nat, r2, boundary), bs)
        } by {
            if b == b_alloc as int {
                assert(0 <= c < nc && take_snaps[c]);
            } else {
                assert(cur.blocks@[b] == pre.blocks@[b]);
            }
        };
    }

    #[verifier::rlimit(30)]
    fn commit_alloc_snaps(
        &mut self,
        g: usize,
        r2: &Vec<Token>,
        boundary: usize,
        take_snaps: &Vec<bool>,
    ) -> (snap_blocks: Vec<Option<usize>>)
        requires
            old(self).wf(),
            (g as int) < old(self).caps@.len(),
            take_snaps@.len() == old(self).decls@.len(),
            (boundary as int) <= r2@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() && take_snaps@[c] ==>
                old(self).decls@[c].kind == Kind::Overwrite && boundary > 0,
            boundary > 0 ==> {
                &&& boundary >= old(self).block_size
                &&& (boundary as nat) % (old(self).block_size as nat) == 0
                &&& old(self).ever@.contains(r2@.subrange(0, boundary as int))
            },
            old(self).count_new_snaps_from(g, r2@, boundary as int, take_snaps@, 0)
                <= (old(self).caps@[g as int] - old(self).used@[g as int]) as nat,
            old(self).count_new_snaps_from(g, r2@, boundary as int, take_snaps@, 0)
                <= old(self).free_count as nat,
        ensures
            final(self).wf(),
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            Self::spec_commit_snaps_frame(*old(self), *final(self), g, r2@, boundary as int, take_snaps@),
            snap_blocks@.len() == final(self).decls@.len(),
            forall|c: int| 0 <= c < final(self).decls@.len() ==> match #[trigger] snap_blocks@[c] {
                Some(b) => {
                    &&& take_snaps@[c]
                    &&& final(self).decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[b as int].state == BlockState::Shared
                    &&& final(self).blocks@[b as int].group == Some(g)
                    &&& final(self).blocks@[b as int].key.is_some()
                    &&& final(self).blocks@[b as int].key.unwrap().spec_view()
                        == snap_key_spec(final(self).ver as nat, c as nat, r2@, boundary as int)
                }
                None => !take_snaps@[c],
            },
    {
        let nc = self.decls.len();
        let mut snap_blocks: Vec<Option<usize>> = Vec::new();
        let mut c: usize = 0;
        proof {
            assert(Self::spec_commit_snaps_frame(*old(self), *self, g, r2@, boundary as int, take_snaps@)) by {
                reveal(Contexts::spec_commit_snaps_frame);
            };
        }
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                (g as int) < self.caps@.len(),
                take_snaps@.len() == nc as int,
                (boundary as int) <= r2@.len(),
                self.reqs@ == old(self).reqs@,
                self.decls@ == old(self).decls@,
                self.caps@ == old(self).caps@,
                self.ver == old(self).ver,
                self.ever == old(self).ever,
                self.block_size == old(self).block_size,
                self.max_len == old(self).max_len,
                self.max_bound == old(self).max_bound,
                self.max_in_flight == old(self).max_in_flight,
                self.num_indices == old(self).num_indices,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                    self.blocks@[b] == old(self).blocks@[b],
                Self::spec_commit_snaps_frame(*old(self), *self, g, r2@, boundary as int, take_snaps@),
                forall|cc: int| 0 <= cc < nc as int && take_snaps@[cc] ==>
                    self.decls@[cc].kind == Kind::Overwrite && boundary > 0,
                boundary > 0 ==> {
                    &&& boundary >= self.block_size
                    &&& (boundary as nat) % (self.block_size as nat) == 0
                    &&& self.ever@.contains(r2@.subrange(0, boundary as int))
                },
                self.count_new_snaps_from(g, r2@, boundary as int, take_snaps@, c as int)
                    <= (self.caps@[g as int] - self.used@[g as int]) as nat,
                self.count_new_snaps_from(g, r2@, boundary as int, take_snaps@, c as int)
                    <= self.free_count as nat,
                snap_blocks@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> match #[trigger] snap_blocks@[cc] {
                    Some(b) => {
                        &&& take_snaps@[cc]
                        &&& self.decls@[cc].kind == Kind::Overwrite
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state == BlockState::Shared
                        &&& self.blocks@[b as int].group == Some(g)
                        &&& self.blocks@[b as int].key.is_some()
                        &&& self.blocks@[b as int].key.unwrap().spec_view()
                            == snap_key_spec(self.ver as nat, cc as nat, r2@, boundary as int)
                    }
                    None => !take_snaps@[cc],
                },
            decreases nc - c,
        {
            if take_snaps[c] {
                let key = self.make_snap_key(c, r2, boundary);
                let sb = match self.lookup_shared(g, &key) {
                    Some(b) => b,
                    None => {
                        let ghost pre = *self;
                        let b = self.alloc_shared_block(g, key);
                        proof {
                            Self::lemma_commit_snaps_step(
                                *old(self), pre, *self, g, r2@, boundary as int, take_snaps@, c as int, b,
                            );
                            pre.lemma_count_new_snaps_same_after_snap(
                                self,
                                g,
                                r2@,
                                boundary as int,
                                take_snaps@,
                                c as int,
                                (c as int) + 1,
                                b as int,
                            );
                            assert forall|cc: int| 0 <= cc < c as int implies match #[trigger] snap_blocks@[cc] {
                                Some(b2) => {
                                    &&& take_snaps@[cc]
                                    &&& self.decls@[cc].kind == Kind::Overwrite
                                    &&& (b2 as int) < self.blocks@.len()
                                    &&& self.blocks@[b2 as int].state == BlockState::Shared
                                    &&& self.blocks@[b2 as int].group == Some(g)
                                    &&& self.blocks@[b2 as int].key.is_some()
                                    &&& self.blocks@[b2 as int].key.unwrap().spec_view()
                                        == snap_key_spec(self.ver as nat, cc as nat, r2@, boundary as int)
                                }
                                None => !take_snaps@[cc],
                            } by {
                                if let Some(b2) = snap_blocks@[cc] {
                                    assert(b2 != b);
                                    assert(self.blocks@[b2 as int] == pre.blocks@[b2 as int]);
                                }
                            };
                        }
                        b
                    }
                };
                snap_blocks.push(Some(sb));
            } else {
                snap_blocks.push(None);
            }
            c = c + 1;
        }
        snap_blocks
    }

    fn commit_rest_bounds(&self, r: usize) -> (res: usize)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            self.reqs@[r as int].steps@.len() >= 1,
            self.reqs@[r as int].steps@[0].forwarded,
        ensures
            res as nat == spec_sum_bounds(
                self.reqs@[r as int].steps@.subrange(1, self.reqs@[r as int].steps@.len() as int),
            ),
            (self.reqs@[r as int].steps@[0].committed_pos as int) + (res as int)
                <= spec_upper(self.reqs@[r as int]),
            (self.reqs@[r as int].steps@[0].committed_pos as int) + (res as int)
                <= self.max_len as int,
    {
        let n = self.reqs[r].steps.len();
        let ghost steps = self.reqs@[r as int].steps@;
        let ghost rest = steps.subrange(1, n as int);
        let ghost m = steps[0].committed_pos as int;
        proof {
            reveal(Contexts::step_inv);
            lemma_sum_bounds_tail(steps);
            assert(steps[0].base == self.reqs@[r as int].n);
            assert(steps[0].top as int == steps[0].base as int + steps[0].bound as int);
            assert(m <= steps[0].top as int);
            assert(m + (spec_sum_bounds(rest) as int) <= spec_upper(self.reqs@[r as int]));
        }
        let mut sum: usize = 0;
        let mut j: usize = 1;
        while j < n
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                1 <= j <= n,
                n == steps.len(),
                steps == self.reqs@[r as int].steps@,
                rest == steps.subrange(1, n as int),
                m == steps[0].committed_pos as int,
                m + (spec_sum_bounds(rest) as int) <= spec_upper(self.reqs@[r as int]),
                spec_upper(self.reqs@[r as int]) <= self.max_len as int,
                sum as nat == spec_sum_bounds(rest.subrange(0, (j as int) - 1)),
                m + (sum as int) <= spec_upper(self.reqs@[r as int]),
            decreases n - j,
        {
            let b = self.reqs[r].steps[j].bound;
            proof {
                let sub_next = rest.subrange(0, j as int);
                assert(sub_next.drop_last() =~= rest.subrange(0, (j as int) - 1));
                assert(sub_next.last() == steps[j as int]);
                lemma_sum_bounds_subrange_mono(rest, j as int, rest.len() as int);
                assert(rest.subrange(0, rest.len() as int) =~= rest);
                assert(spec_sum_bounds(sub_next) == (sum as nat) + (b as nat));
                assert(m + (sum as int) + (b as int) <= spec_upper(self.reqs@[r as int]));
            }
            sum = sum + b;
            j = j + 1;
        }
        proof {
            assert(rest.subrange(0, (n as int) - 1) =~= rest);
        }
        sum
    }

    fn commit_rest_written(&self, r: usize, m: usize) -> (res: usize)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            self.reqs@[r as int].steps@.len() >= 1,
            self.reqs@[r as int].steps@[0].forwarded,
            m == self.reqs@[r as int].steps@[0].committed_pos,
        ensures
            res as int == spec_written_max(
                m as int,
                self.reqs@[r as int].steps@.subrange(1, self.reqs@[r as int].steps@.len() as int),
            ),
            res as int >= m as int,
            res as int >= spec_dev_n(self.reqs@[r as int]),
            res <= self.max_len,
    {
        let n = self.reqs[r].steps.len();
        let ghost steps = self.reqs@[r as int].steps@;
        let ghost rest = steps.subrange(1, n as int);
        proof {
            reveal(Contexts::step_inv);
            lemma_ran_count_props(steps);
            lemma_step_chain_bounds(self.reqs@[r as int], self.max_len as int);
            assert(spec_ran_count(steps) >= 1);
            assert(steps[0].committed_pos <= steps[0].top);
            assert((steps[0].top as int) <= spec_upper(self.reqs@[r as int]));
            assert(rest.subrange(0, 0) =~= Seq::empty());
        }
        let mut w: usize = m;
        let mut j: usize = 1;
        while j < n
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                1 <= j <= n,
                n == steps.len(),
                steps == self.reqs@[r as int].steps@,
                steps[0].forwarded,
                m == steps[0].committed_pos,
                rest == steps.subrange(1, n as int),
                w as int == spec_written_max(m as int, rest.subrange(0, (j as int) - 1)),
                m <= w <= self.max_len,
            decreases n - j,
        {
            let ghost prev_sub = rest.subrange(0, (j as int) - 1);
            let ghost next_sub = rest.subrange(0, j as int);
            proof {
                reveal(Contexts::step_inv);
                lemma_ran_count_props(steps);
                lemma_step_chain_bounds(self.reqs@[r as int], self.max_len as int);
                assert(next_sub.drop_last() =~= prev_sub);
                assert(next_sub.last() == steps[j as int]);
                if steps[j as int].forwarded {
                    assert((j as int) < spec_ran_count(steps) as int);
                    assert(steps[j as int].top <= self.max_len);
                }
            }
            if self.reqs[r].steps[j].forwarded && self.reqs[r].steps[j].top > w {
                w = self.reqs[r].steps[j].top;
            }
            j = j + 1;
        }
        proof {
            reveal(Contexts::step_inv);
            assert(rest.subrange(0, (n as int) - 1) =~= rest);
            lemma_written_max_props(m as int, rest);
            lemma_ran_count_props(steps);
            lemma_ran_count_tail_fwd(steps);
            lemma_step_chain_bounds(self.reqs@[r as int], self.max_len as int);
            let rc = spec_ran_count(steps) as int;
            if rc == 1 {
                assert(spec_dev_n(self.reqs@[r as int]) == m as int);
            } else {
                assert(2 <= rc <= n as int);
                assert(rest[rc - 2] == steps[rc - 1]);
                assert(steps[rc - 1].forwarded);
                assert(rest[rc - 2].forwarded);
                assert(spec_dev_n(self.reqs@[r as int]) == steps[rc - 1].committed_pos as int);
                assert(steps[rc - 1].committed_pos <= steps[rc - 1].top);
                assert((rest[rc - 2].top as int) <= w as int);
            }
        }
        w
    }

    proof fn lemma_commit_full_block_matches_key(
        &self,
        r: int,
        c: int,
        k: int,
        m: int,
        r2: Seq<Token>,
    )
        requires
            self.wf(),
            0 <= r < self.reqs@.len(),
            self.reqs@[r].state == RequestState::Running,
            self.reqs@[r].steps@.len() >= 1,
            self.reqs@[r].steps@[0].forwarded,
            m == self.reqs@[r].steps@[0].committed_pos as int,
            r2 == self.reqs@[r].steps@[0].out@,
            forall|d: int| 1 <= d <= m ==> self.ever@.contains(r2.subrange(0, d)),
            0 <= c < self.decls@.len(),
            self.decls@[c].kind == Kind::Append,
            0 <= k < self.num_indices as int,
            self.reqs@[r].tab@[c]@[k].is_some(),
            (k + 1) * (self.block_size as int) <= m,
        ensures
            self.valid_key(
                block_key_spec(
                    self.ver as nat,
                    c as nat,
                    self.decls@[c].by_content,
                    r2,
                    k,
                    self.block_size as int,
                )
            ),
            self.blocks@[self.reqs@[r].tab@[c]@[k].unwrap() as int].val@
                =~= key_content(
                    block_key_spec(
                        self.ver as nat,
                        c as nat,
                        self.decls@[c].by_content,
                        r2,
                        k,
                        self.block_size as int,
                    ),
                    self.block_size as nat,
                ),
    {
        let bs = self.block_size as int;
        let req = self.reqs@[r];
        let b = req.tab@[c]@[k].unwrap() as int;
        let by_c = self.decls@[c].by_content;
        let key = block_key_spec(self.ver as nat, c as nat, by_c, r2, k, bs);
        let kc = key_content(key, bs as nat);

        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        lemma_step_chain_bounds(req, self.max_len as int);
        lemma_ran_count_tail_fwd(req.steps@);
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        assert(m <= dn);
        assert(m < r2.len());
        assert(r2.len() <= drec.len());
        assert(drec.subrange(0, r2.len() as int) =~= r2);

        assert(k * bs >= 0) by (nonlinear_arith) requires k >= 0, bs >= 1;
        assert((k + 1) * bs == k * bs + bs) by (nonlinear_arith) requires k >= 0, bs >= 1;
        assert((k + 1) * bs >= bs) by (nonlinear_arith) requires k >= 0, bs >= 1;
        lemma_block_slot_roundtrip(k + 1, 0, bs);
        assert(((k + 1) * bs) % bs == 0);
        if !by_c {
            assert(1 <= (k + 1) * bs <= m);
            assert(self.ever@.contains(r2.subrange(0, (k + 1) * bs)));
        }
        assert(self.valid_key(key));

        lemma_block_key_content_match(self.ver as nat, c as nat, by_c, r2, k, bs);

        assert forall|j: int| 0 <= j < bs implies self.blocks@[b].val@[j] == kc[j] by {
            lemma_block_slot_roundtrip(k, j, bs);
            let i = k * bs + j;
            assert(block_of(i, bs) == k);
            assert(slot_of(i, bs) == j);
            assert(0 <= i < m);
            assert(i < dn);
            assert(self.blocks@[b].val@[j] == Some(pos_content(self.ver as nat, c as nat, by_c, drec, i)));
            if by_c {
                assert(drec[i] == drec.subrange(0, r2.len() as int)[i]);
                assert(drec[i] == r2[i]);
            } else {
                assert(drec.subrange(0, i + 1) =~= r2.subrange(0, i + 1));
            }
            assert(pos_content(self.ver as nat, c as nat, by_c, drec, i)
                == pos_content(self.ver as nat, c as nat, by_c, r2, i));
        };
        assert(self.blocks@[b].val@.len() == bs);
        assert(kc.len() == bs);
    }

    pub open(super) spec fn commit_append_cell_post(
        &self,
        r: int,
        c: int,
        k: int,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        cell: Option<usize>,
    ) -> bool {
        let old_cell = self.reqs@[r].tab@[c]@[k];
        let bs = self.block_size as int;
        let g = self.reqs@[r].group;
        match old_cell {
            None => cell.is_none(),
            Some(b) => {
                let is_priv = self.blocks@[b as int].state == BlockState::Private;
                let unheld = self.commit_unheld(c, k, m);
                let dropped = is_priv && (k * bs >= reserved || unheld);
                let full = is_priv && (k + 1) * bs <= m && !unheld;
                if dropped || unheld {
                    cell.is_none()
                } else if full {
                    let kv = block_key_spec(
                        self.ver as nat,
                        c as nat,
                        self.decls@[c].by_content,
                        r2,
                        k,
                        bs,
                    );
                    if self.has_shared_key(g, kv) {
                        match cell {
                            Some(nb) => {
                                &&& (nb as int) < self.blocks@.len()
                                &&& self.blocks@[nb as int].state == BlockState::Shared
                                &&& self.blocks@[nb as int].group == Some(g)
                                &&& self.blocks@[nb as int].key.is_some()
                                &&& self.blocks@[nb as int].key.unwrap().spec_view() == kv
                            }
                            None => false,
                        }
                    } else {
                        cell == Some(b)
                    }
                } else {
                    cell == Some(b)
                }
            }
        }
    }

    spec fn spec_commit_plan_sound_pub_at(
        m: Contexts,
        r: int,
        m_pos: int,
        r2: Seq<Token>,
        c_lim: int,
        k_lim: int,
        b: usize,
        key: BlockKey,
    ) -> bool {
        let ni = m.num_indices as int;
        let bs = m.block_size as int;
        let nb = m.blocks@.len() as int;
        &&& (b as int) < nb
        &&& exists|cc: int, kk: int|
            ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
            && m.decls@[cc].kind == Kind::Append
            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
            && spec_commit_full(m, r, cc, kk, m_pos)
            && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
            && key.spec_view() == block_key_spec(
                m.ver as nat,
                cc as nat,
                m.decls@[cc].by_content,
                r2,
                kk,
                bs,
            )
    }

    spec fn spec_commit_plan_sound_free_at(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        c_lim: int,
        k_lim: int,
        b: usize,
    ) -> bool {
        let ni = m.num_indices as int;
        exists|cc: int, kk: int|
            ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
            && m.decls@[cc].kind == Kind::Append
            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
            && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                || spec_commit_dup(m, r, cc, kk, m_pos, r2))
    }

    #[verifier::opaque]
    spec fn spec_commit_plan_sound(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        c_lim: int,
        k_lim: int,
    ) -> bool {
        &&& forall|i: int| 0 <= i < to_publish.len() ==> {
            let (b, key) = #[trigger] to_publish[i];
            Self::spec_commit_plan_sound_pub_at(m, r, m_pos, r2, c_lim, k_lim, b, key)
        }
        &&& (!done ==> forall|i: int| 0 <= i < to_free.len() ==>
            Self::spec_commit_plan_sound_free_at(m, r, m_pos, reserved, r2, c_lim, k_lim, #[trigger] to_free[i]))
    }

    #[verifier::opaque]
    spec fn spec_commit_plan_complete(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        c_lim: int,
        k_lim: int,
        done_live_lim: int,
    ) -> bool {
        let ni = m.num_indices as int;
        let nb = m.blocks@.len() as int;
        &&& forall|cc: int, kk: int|
            ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
            && spec_commit_full(m, r, cc, kk, m_pos)
            && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some() ==>
            exists|i: int| 0 <= i < to_publish.len() && to_publish[i].0 == m.reqs@[r].tab@[cc]@[kk].unwrap()
        &&& if !done {
            forall|cc: int, kk: int|
                ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
                && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                    || spec_commit_dup(m, r, cc, kk, m_pos, r2))
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some() ==>
                exists|i: int| 0 <= i < to_free.len() && to_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap()
        } else {
            &&& forall|cc: int, kk: int|
                ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
                && m.decls@[cc].kind == Kind::Append
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
                && (m.reqs@[r].tab@[cc]@[kk].unwrap() as int) < nb
                && m.blocks@[m.reqs@[r].tab@[cc]@[kk].unwrap() as int].state == BlockState::Private
                && !(spec_commit_full(m, r, cc, kk, m_pos) && !spec_commit_dup(m, r, cc, kk, m_pos, r2)) ==>
                exists|i: int| 0 <= i < to_free.len() && to_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap()
            &&& forall|cc: int|
                0 <= cc < done_live_lim
                && m.decls@[cc].kind == Kind::Overwrite
                && (#[trigger] m.reqs@[r].live@[cc]).is_some() ==>
                exists|i: int| 0 <= i < to_free.len() && to_free[i] == m.reqs@[r].live@[cc].unwrap()
        }
    }

    spec fn spec_commit_plan_lists(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        c_lim: int,
        k_lim: int,
        done_live_lim: int,
    ) -> bool {
        &&& Self::spec_commit_plan_sound(m, r, m_pos, reserved, r2, done, to_free, to_publish, c_lim, k_lim)
        &&& Self::spec_commit_plan_complete(m, r, m_pos, reserved, r2, done, to_free, to_publish, c_lim, k_lim, done_live_lim)
    }

    proof fn lemma_commit_plan_lists_init(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
    )
        ensures
            Self::spec_commit_plan_lists(m, r, m_pos, reserved, r2, done, Seq::empty(), Seq::empty(), 0, 0, 0),
    {
        reveal(Contexts::spec_commit_plan_sound);
        reveal(Contexts::spec_commit_plan_complete);
    }

    proof fn lemma_commit_plan_lists_append_step(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        prev_free: Seq<usize>,
        next_free: Seq<usize>,
        prev_pub: Seq<(usize, BlockKey)>,
        next_pub: Seq<(usize, BlockKey)>,
        c: int,
        k: int,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= c < m.decls@.len(),
            m.decls@[c].kind == Kind::Append,
            0 <= k < m.num_indices as int,
            m.block_size >= 1,
            m_pos <= reserved,
            m.reqs@[r].tab@.len() == m.decls@.len(),
            forall|cc: int| 0 <= cc < m.decls@.len() ==> (#[trigger] m.reqs@[r].tab@[cc])@.len() == m.num_indices as int,
            Self::spec_commit_plan_lists(m, r, m_pos, reserved, r2, done, prev_free, prev_pub, c, k, 0),
            match m.reqs@[r].tab@[c]@[k] {
                None => next_free == prev_free && next_pub == prev_pub,
                Some(b) => {
                    &&& (b as int) < m.blocks@.len()
                    &&& if spec_commit_dropped(m, r, c, k, m_pos, reserved) {
                        next_free == prev_free.push(b) && next_pub == prev_pub
                    } else if m.commit_unheld(c, k, m_pos) {
                        next_free == prev_free && next_pub == prev_pub
                    } else if spec_commit_full(m, r, c, k, m_pos) {
                        if spec_commit_dup(m, r, c, k, m_pos, r2) {
                            next_free == prev_free.push(b) && next_pub == prev_pub
                        } else {
                            next_free == prev_free
                            && next_pub.len() == prev_pub.len() + 1
                            && (forall|i: int| 0 <= i < prev_pub.len() ==> next_pub[i] == prev_pub[i])
                            && next_pub[prev_pub.len() as int].0 == b
                            && next_pub[prev_pub.len() as int].1.spec_view() == block_key_spec(
                                m.ver as nat,
                                c as nat,
                                m.decls@[c].by_content,
                                r2,
                                k,
                                m.block_size as int,
                            )
                        }
                    } else {
                        next_pub == prev_pub
                        && if done && m.blocks@[b as int].state == BlockState::Private {
                            next_free == prev_free.push(b)
                        } else {
                            next_free == prev_free
                        }
                    }
                }
            },
        ensures
            Self::spec_commit_plan_lists(m, r, m_pos, reserved, r2, done, next_free, next_pub, c, k + 1, 0),
    {
        let ni = m.num_indices as int;
        let bs = m.block_size as int;
        let nb = m.blocks@.len() as int;
        assert(m.spec_decls() == m.decls@);
        assert(m.spec_reqs() == m.reqs@);
        assert(m.spec_blocks() == m.blocks@);

        assert(Self::spec_commit_plan_sound(m, r, m_pos, reserved, r2, done, next_free, next_pub, c, k + 1)) by {
            reveal(Contexts::spec_commit_plan_sound);
            assert forall|i: int| 0 <= i < next_pub.len() implies {
                let (b, key) = #[trigger] next_pub[i];
                &&& (b as int) < nb
                &&& exists|cc: int, kk: int|
                    ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                    && m.decls@[cc].kind == Kind::Append
                    && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
                    && spec_commit_full(m, r, cc, kk, m_pos)
                    && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
                    && key.spec_view() == block_key_spec(m.ver as nat, cc as nat, m.decls@[cc].by_content, r2, kk, bs)
            } by {
                if i < prev_pub.len() {
                    assert(next_pub[i] == prev_pub[i]);
                    let (b, key) = prev_pub[i];
                    let (cc, kk) = choose|cc: int, kk: int|
                        ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k))
                        && m.decls@[cc].kind == Kind::Append
                        && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
                        && spec_commit_full(m, r, cc, kk, m_pos)
                        && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
                        && key.spec_view() == block_key_spec(m.ver as nat, cc as nat, m.decls@[cc].by_content, r2, kk, bs);
                    assert(m.reqs@[r].tab@[cc]@[kk] == Some(b));
                    assert((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1));
                } else {
                    assert(0 <= c && 0 <= k < k + 1);
                    assert(m.reqs@[r].tab@[c]@[k] == Some(next_pub[i].0));
                }
            };
            if !done {
                assert forall|i: int| 0 <= i < next_free.len() implies {
                    let b = #[trigger] next_free[i];
                    exists|cc: int, kk: int|
                        ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                        && m.decls@[cc].kind == Kind::Append
                        && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
                        && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                            || spec_commit_dup(m, r, cc, kk, m_pos, r2))
                } by {
                    let b = next_free[i];
                    if i < prev_free.len() {
                        assert(next_free[i] == prev_free[i]);
                        let (cc, kk) = choose|cc: int, kk: int|
                            ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k))
                            && m.decls@[cc].kind == Kind::Append
                            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
                            && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                                || spec_commit_dup(m, r, cc, kk, m_pos, r2));
                        assert(m.reqs@[r].tab@[cc]@[kk] == Some(b));
                        assert((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1));
                    } else {
                        assert(i == prev_free.len() as int);
                        assert(0 <= c && 0 <= k < k + 1);
                        assert(m.decls@[c].kind == Kind::Append);
                        assert(m.reqs@[r].tab@[c]@[k] == Some(b));
                        assert(spec_commit_dropped(m, r, c, k, m_pos, reserved) || spec_commit_dup(m, r, c, k, m_pos, r2));
                    }
                };
            }
        };

        assert(Self::spec_commit_plan_complete(m, r, m_pos, reserved, r2, done, next_free, next_pub, c, k + 1, 0)) by {
            reveal(Contexts::spec_commit_plan_complete);
            assert forall|cc: int, kk: int|
                ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                && spec_commit_full(m, r, cc, kk, m_pos)
                && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
            implies exists|i: int| 0 <= i < next_pub.len() && next_pub[i].0 == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
                let b = m.reqs@[r].tab@[cc]@[kk].unwrap();
                if cc == c && kk == k {
                    assert(!spec_commit_dropped(m, r, c, k, m_pos, reserved)) by {
                        assert(k * bs < (k + 1) * bs) by (nonlinear_arith) requires bs >= 1;
                    };
                    assert(next_pub[prev_pub.len() as int].0 == b);
                } else {
                    let i = choose|i: int| 0 <= i < prev_pub.len() && prev_pub[i].0 == b;
                    assert(next_pub[i] == prev_pub[i]);
                }
            };
            if !done {
                assert forall|cc: int, kk: int|
                    ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                    && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                        || spec_commit_dup(m, r, cc, kk, m_pos, r2))
                    && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
                implies exists|i: int| 0 <= i < next_free.len() && next_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
                    let b = m.reqs@[r].tab@[cc]@[kk].unwrap();
                    if cc == c && kk == k {
                        if spec_commit_dup(m, r, c, k, m_pos, r2) && !spec_commit_dropped(m, r, c, k, m_pos, reserved) {
                            assert(!m.commit_unheld(c, k, m_pos));
                        }
                        assert(next_free[prev_free.len() as int] == b);
                    } else {
                        let i = choose|i: int| 0 <= i < prev_free.len() && prev_free[i] == b;
                        assert(next_free[i] == prev_free[i]);
                    }
                };
            } else {
                assert forall|cc: int, kk: int|
                    ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                    && m.decls@[cc].kind == Kind::Append
                    && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
                    && (m.reqs@[r].tab@[cc]@[kk].unwrap() as int) < nb
                    && m.blocks@[m.reqs@[r].tab@[cc]@[kk].unwrap() as int].state == BlockState::Private
                    && !(spec_commit_full(m, r, cc, kk, m_pos) && !spec_commit_dup(m, r, cc, kk, m_pos, r2))
                implies exists|i: int| 0 <= i < next_free.len() && next_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
                    let b = m.reqs@[r].tab@[cc]@[kk].unwrap();
                    if cc == c && kk == k {
                        if m.commit_unheld(c, k, m_pos) {
                            assert(spec_commit_dropped(m, r, c, k, m_pos, reserved));
                        }
                        assert(next_free[prev_free.len() as int] == b);
                    } else {
                        let i = choose|i: int| 0 <= i < prev_free.len() && prev_free[i] == b;
                        assert(next_free[i] == prev_free[i]);
                    }
                };
            }
        };
    }

    proof fn lemma_commit_plan_sound_next_row(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        c: int,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= c < m.decls@.len(),
            m.reqs@[r].tab@.len() == m.decls@.len(),
            forall|cc: int| 0 <= cc < m.decls@.len() ==> (#[trigger] m.reqs@[r].tab@[cc])@.len() == m.num_indices as int,
            Self::spec_commit_plan_sound(
                m, r, m_pos, reserved, r2, done, to_free, to_publish,
                c, if m.decls@[c].kind == Kind::Append { m.num_indices as int } else { 0 },
            ),
        ensures
            Self::spec_commit_plan_sound(m, r, m_pos, reserved, r2, done, to_free, to_publish, c + 1, 0),
    {
        reveal(Contexts::spec_commit_plan_sound);
        let ni = m.num_indices as int;
        let bs = m.block_size as int;
        let k_lim = if m.decls@[c].kind == Kind::Append { ni } else { 0 };
        assert forall|i: int| 0 <= i < to_publish.len() implies ({
            let (b, key) = #[trigger] to_publish[i];
            Self::spec_commit_plan_sound_pub_at(m, r, m_pos, r2, c + 1, 0, b, key)
        }) by {
            let (b, key) = to_publish[i];
            assert(Self::spec_commit_plan_sound_pub_at(m, r, m_pos, r2, c, k_lim, b, key));
            let (cc, kk) = choose|cc: int, kk: int|
                ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k_lim))
                && m.decls@[cc].kind == Kind::Append
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
                && spec_commit_full(m, r, cc, kk, m_pos)
                && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
                && key.spec_view() == block_key_spec(m.ver as nat, cc as nat, m.decls@[cc].by_content, r2, kk, bs);
            assert(m.reqs@[r].tab@[cc]@[kk] == Some(b));
            assert(0 <= cc < c + 1 && 0 <= kk < ni);
        };
        if !done {
            assert forall|i: int| 0 <= i < to_free.len() implies
                Self::spec_commit_plan_sound_free_at(m, r, m_pos, reserved, r2, c + 1, 0, #[trigger] to_free[i])
            by {
                let b = to_free[i];
                assert(Self::spec_commit_plan_sound_free_at(m, r, m_pos, reserved, r2, c, k_lim, b));
                let (cc, kk) = choose|cc: int, kk: int|
                    ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k_lim))
                    && m.decls@[cc].kind == Kind::Append
                    && (#[trigger] m.reqs@[r].tab@[cc]@[kk]) == Some(b)
                    && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                        || spec_commit_dup(m, r, cc, kk, m_pos, r2));
                assert(m.reqs@[r].tab@[cc]@[kk] == Some(b));
                assert(0 <= cc < c + 1 && 0 <= kk < ni);
            };
        }
    }

    proof fn lemma_commit_plan_complete_next_row(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        c: int,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= c < m.decls@.len(),
            m.reqs@[r].tab@.len() == m.decls@.len(),
            forall|cc: int| 0 <= cc < m.decls@.len() ==> (#[trigger] m.reqs@[r].tab@[cc])@.len() == m.num_indices as int,
            Self::spec_commit_plan_complete(
                m, r, m_pos, reserved, r2, done, to_free, to_publish,
                c, if m.decls@[c].kind == Kind::Append { m.num_indices as int } else { 0 }, 0,
            ),
        ensures
            Self::spec_commit_plan_complete(m, r, m_pos, reserved, r2, done, to_free, to_publish, c + 1, 0, 0),
    {
        reveal(Contexts::spec_commit_plan_complete);
        let ni = m.num_indices as int;
        let nb = m.blocks@.len() as int;
        let k_lim = if m.decls@[c].kind == Kind::Append { ni } else { 0 };
        assert forall|cc: int, kk: int|
            ((0 <= cc < c + 1 && 0 <= kk < ni) || (cc == c + 1 && 0 <= kk < 0))
            && spec_commit_full(m, r, cc, kk, m_pos)
            && !spec_commit_dup(m, r, cc, kk, m_pos, r2)
            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
        implies exists|i: int| 0 <= i < to_publish.len() && to_publish[i].0 == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
            assert(m.decls@[cc].kind == Kind::Append);
            assert((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k_lim));
        };
        if !done {
            assert forall|cc: int, kk: int|
                ((0 <= cc < c + 1 && 0 <= kk < ni) || (cc == c + 1 && 0 <= kk < 0))
                && (spec_commit_dropped(m, r, cc, kk, m_pos, reserved)
                    || spec_commit_dup(m, r, cc, kk, m_pos, r2))
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
            implies exists|i: int| 0 <= i < to_free.len() && to_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
                assert(m.decls@[cc].kind == Kind::Append);
                assert((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k_lim));
            };
        } else {
            assert forall|cc: int, kk: int|
                ((0 <= cc < c + 1 && 0 <= kk < ni) || (cc == c + 1 && 0 <= kk < 0))
                && m.decls@[cc].kind == Kind::Append
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
                && (m.reqs@[r].tab@[cc]@[kk].unwrap() as int) < nb
                && m.blocks@[m.reqs@[r].tab@[cc]@[kk].unwrap() as int].state == BlockState::Private
                && !(spec_commit_full(m, r, cc, kk, m_pos) && !spec_commit_dup(m, r, cc, kk, m_pos, r2))
            implies exists|i: int| 0 <= i < to_free.len() && to_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
                assert((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k_lim));
            };
        }
    }

    proof fn lemma_commit_plan_lists_next_row(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        done: bool,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        c: int,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= c < m.decls@.len(),
            m.reqs@[r].tab@.len() == m.decls@.len(),
            forall|cc: int| 0 <= cc < m.decls@.len() ==> (#[trigger] m.reqs@[r].tab@[cc])@.len() == m.num_indices as int,
            Self::spec_commit_plan_lists(
                m, r, m_pos, reserved, r2, done, to_free, to_publish,
                c, if m.decls@[c].kind == Kind::Append { m.num_indices as int } else { 0 }, 0,
            ),
        ensures
            Self::spec_commit_plan_lists(m, r, m_pos, reserved, r2, done, to_free, to_publish, c + 1, 0, 0),
    {
        Self::lemma_commit_plan_sound_next_row(m, r, m_pos, reserved, r2, done, to_free, to_publish, c);
        Self::lemma_commit_plan_complete_next_row(m, r, m_pos, reserved, r2, done, to_free, to_publish, c);
    }

    proof fn lemma_commit_plan_lists_done_live_step(
        m: Contexts,
        r: int,
        m_pos: int,
        reserved: int,
        r2: Seq<Token>,
        prev_free: Seq<usize>,
        next_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        lc: int,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= lc < m.decls@.len(),
            Self::spec_commit_plan_lists(
                m, r, m_pos, reserved, r2, true, prev_free, to_publish, m.decls@.len() as int, 0, lc,
            ),
            if m.decls@[lc].kind == Kind::Overwrite {
                m.reqs@[r].live@[lc].is_some()
                && next_free == prev_free.push(m.reqs@[r].live@[lc].unwrap())
            } else {
                next_free == prev_free
            },
        ensures
            Self::spec_commit_plan_lists(
                m, r, m_pos, reserved, r2, true, next_free, to_publish, m.decls@.len() as int, 0, lc + 1,
            ),
    {
        let nc = m.decls@.len() as int;
        let ni = m.num_indices as int;
        let nb = m.blocks@.len() as int;
        assert(Self::spec_commit_plan_sound(m, r, m_pos, reserved, r2, true, next_free, to_publish, nc, 0)) by {
            reveal(Contexts::spec_commit_plan_sound);
        };
        assert(Self::spec_commit_plan_complete(m, r, m_pos, reserved, r2, true, next_free, to_publish, nc, 0, lc + 1)) by {
            reveal(Contexts::spec_commit_plan_complete);
            assert forall|cc: int, kk: int|
                ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
                && m.decls@[cc].kind == Kind::Append
                && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
                && (m.reqs@[r].tab@[cc]@[kk].unwrap() as int) < nb
                && m.blocks@[m.reqs@[r].tab@[cc]@[kk].unwrap() as int].state == BlockState::Private
                && !(spec_commit_full(m, r, cc, kk, m_pos) && !spec_commit_dup(m, r, cc, kk, m_pos, r2))
            implies exists|i: int| 0 <= i < next_free.len() && next_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
                let b = m.reqs@[r].tab@[cc]@[kk].unwrap();
                let i = choose|i: int| 0 <= i < prev_free.len() && prev_free[i] == b;
                assert(next_free[i] == prev_free[i]);
            };
            assert forall|cc: int|
                0 <= cc < lc + 1
                && m.decls@[cc].kind == Kind::Overwrite
                && (#[trigger] m.reqs@[r].live@[cc]).is_some()
            implies exists|i: int| 0 <= i < next_free.len() && next_free[i] == m.reqs@[r].live@[cc].unwrap() by {
                let lb = m.reqs@[r].live@[cc].unwrap();
                if cc == lc {
                    assert(next_free[prev_free.len() as int] == lb);
                } else {
                    let i = choose|i: int| 0 <= i < prev_free.len() && prev_free[i] == lb;
                    assert(next_free[i] == prev_free[i]);
                }
            };
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(40)]
    fn commit_plan_append_row(
        &self,
        r: usize,
        c: usize,
        m: usize,
        reserved: usize,
        r2: &Vec<Token>,
        done: bool,
        to_free: &mut Vec<usize>,
        to_publish: &mut Vec<(usize, BlockKey)>,
        free_coords: Ghost<Seq<(int, int)>>,
        pub_coords: Ghost<Seq<(int, int)>>,
    ) -> (res: (Vec<Option<usize>>, Ghost<Seq<(int, int)>>, Ghost<Seq<(int, int)>>))
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            self.reqs@[r as int].steps@.len() >= 1,
            self.reqs@[r as int].steps@[0].forwarded,
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Append,
            m == self.reqs@[r as int].steps@[0].committed_pos,
            r2@ == self.reqs@[r as int].steps@[0].out@,
            m <= reserved,
            forall|d: int| 1 <= d <= m as int ==> self.ever@.contains(r2@.subrange(0, d)),
            Self::spec_commit_plan_lists(*self, r as int, m as int, reserved as int, r2@, done, old(to_free)@, old(to_publish)@, c as int, 0, 0),
            free_coords@.len() == old(to_free)@.len(),
            pub_coords@.len() == old(to_publish)@.len(),
            forall|i: int| 0 <= i < old(to_free)@.len() ==> {
                let b = (#[trigger] old(to_free)@[i]) as int;
                let (cc, kk) = free_coords@[i];
                &&& 0 <= cc < c as int
                &&& 0 <= kk < self.num_indices as int
                &&& self.decls@[cc].kind == Kind::Append
                &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
            },
            forall|i: int, j: int|
                0 <= i < old(to_free)@.len() && 0 <= j < old(to_free)@.len() && i != j ==>
                    old(to_free)@[i] != old(to_free)@[j],
            forall|i: int| 0 <= i < old(to_publish)@.len() ==> {
                let (b, key) = #[trigger] old(to_publish)@[i];
                let (cc, kk) = pub_coords@[i];
                &&& 0 <= cc < c as int
                &&& 0 <= kk < self.num_indices as int
                &&& self.decls@[cc].kind == Kind::Append
                &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                &&& (kk + 1) * (self.block_size as int) <= m as int
                &&& (b as int) < self.blocks@.len()
                &&& self.blocks@[b as int].state == BlockState::Private
                &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                &&& self.valid_key(key.spec_view())
                &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
            },
            forall|i: int, j: int|
                0 <= i < old(to_publish)@.len() && 0 <= j < old(to_publish)@.len() && i != j ==>
                    old(to_publish)@[i].0 != old(to_publish)@[j].0,
            forall|i: int, j: int|
                0 <= i < old(to_publish)@.len() && 0 <= j < old(to_free)@.len() ==>
                    old(to_publish)@[i].0 != old(to_free)@[j],
        ensures
            res.0@.len() == self.num_indices as int,
            forall|k: int| 0 <= k < self.num_indices as int ==>
                self.commit_append_cell_post(r as int, c as int, k, m as int, reserved as int, r2@, #[trigger] res.0@[k]),
            Self::spec_commit_plan_lists(
                *self, r as int, m as int, reserved as int, r2@, done, final(to_free)@, final(to_publish)@, c as int, self.num_indices as int, 0,
            ),
            final(to_free)@.len() >= old(to_free)@.len(),
            forall|i: int| 0 <= i < old(to_free)@.len() ==> final(to_free)@[i] == old(to_free)@[i],
            res.1@.len() == final(to_free)@.len(),
            forall|i: int| 0 <= i < old(to_free)@.len() ==> res.1@[i] == free_coords@[i],
            forall|i: int| old(to_free)@.len() <= i < final(to_free)@.len() ==> {
                let b = (#[trigger] final(to_free)@[i]) as int;
                let (cc, kk) = res.1@[i];
                &&& cc == c as int
                &&& 0 <= kk < self.num_indices as int
                &&& self.reqs@[r as int].tab@[c as int]@[kk] == Some(b as usize)
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
                &&& (!done ==> res.0@[kk] != Some(b as usize))
            },
            forall|i: int| 0 <= i < final(to_free)@.len() ==> {
                let b = (#[trigger] final(to_free)@[i]) as int;
                let (cc, kk) = res.1@[i];
                &&& 0 <= cc <= c as int
                &&& 0 <= kk < self.num_indices as int
                &&& self.decls@[cc].kind == Kind::Append
                &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
            },
            forall|i: int, j: int|
                0 <= i < final(to_free)@.len() && 0 <= j < final(to_free)@.len() && i != j ==>
                    final(to_free)@[i] != final(to_free)@[j],
            final(to_publish)@.len() >= old(to_publish)@.len(),
            forall|i: int| 0 <= i < old(to_publish)@.len() ==> final(to_publish)@[i] == old(to_publish)@[i],
            res.2@.len() == final(to_publish)@.len(),
            forall|i: int| 0 <= i < final(to_publish)@.len() ==> {
                let (b, key) = #[trigger] final(to_publish)@[i];
                let (cc, kk) = res.2@[i];
                &&& 0 <= cc <= c as int
                &&& 0 <= kk < self.num_indices as int
                &&& self.decls@[cc].kind == Kind::Append
                &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                &&& (kk + 1) * (self.block_size as int) <= m as int
                &&& (b as int) < self.blocks@.len()
                &&& self.blocks@[b as int].state == BlockState::Private
                &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                &&& self.valid_key(key.spec_view())
                &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
            },
            forall|i: int, j: int|
                0 <= i < final(to_publish)@.len() && 0 <= j < final(to_publish)@.len() && i != j ==>
                    final(to_publish)@[i].0 != final(to_publish)@[j].0,
            forall|i: int, j: int|
                0 <= i < final(to_publish)@.len() && 0 <= j < final(to_free)@.len() ==>
                    final(to_publish)@[i].0 != final(to_free)@[j],
    {
        let ni = self.num_indices;
        let bs = self.block_size;
        let g = self.reqs[r].group;
        let win = self.decls[c].window;
        let mut row: Vec<Option<usize>> = Vec::new();
        let mut fc: Ghost<Seq<(int, int)>> = free_coords;
        let mut pc: Ghost<Seq<(int, int)>> = pub_coords;
        let mut k: usize = 0;
        proof {
            reveal(Contexts::step_inv);
            assert((m as int) < r2@.len());
        }
        while k < ni
            invariant
                self.wf(),
                0 <= k <= ni,
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                self.reqs@[r as int].steps@.len() >= 1,
                self.reqs@[r as int].steps@[0].forwarded,
                g == self.reqs@[r as int].group,
                (c as int) < self.decls@.len(),
                self.decls@[c as int].kind == Kind::Append,
                win == self.decls@[c as int].window,
                m == self.reqs@[r as int].steps@[0].committed_pos,
                r2@ == self.reqs@[r as int].steps@[0].out@,
                (m as int) < r2@.len(),
                m <= reserved,
                forall|d: int| 1 <= d <= m as int ==> self.ever@.contains(r2@.subrange(0, d)),
                Self::spec_commit_plan_lists(*self, r as int, m as int, reserved as int, r2@, done, to_free@, to_publish@, c as int, k as int, 0),
                row@.len() == k as int,
                forall|kk: int| 0 <= kk < k as int ==>
                    self.commit_append_cell_post(r as int, c as int, kk, m as int, reserved as int, r2@, #[trigger] row@[kk]),
                to_free@.len() >= old(to_free)@.len(),
                forall|i: int| 0 <= i < old(to_free)@.len() ==> to_free@[i] == old(to_free)@[i],
                fc@.len() == to_free@.len(),
                forall|i: int| 0 <= i < old(to_free)@.len() ==> fc@[i] == free_coords@[i],
                forall|i: int| old(to_free)@.len() <= i < to_free@.len() ==> {
                    let b = (#[trigger] to_free@[i]) as int;
                    let (cc, kk) = fc@[i];
                    &&& cc == c as int
                    &&& 0 <= kk < k as int
                    &&& self.reqs@[r as int].tab@[c as int]@[kk] == Some(b as usize)
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state == BlockState::Private
                    &&& (!done ==> row@[kk] != Some(b as usize))
                },
                forall|i: int| 0 <= i < to_free@.len() ==> {
                    let b = (#[trigger] to_free@[i]) as int;
                    let (cc, kk) = fc@[i];
                    &&& 0 <= cc <= c as int
                    &&& 0 <= kk < self.num_indices as int
                    &&& (cc < c as int || kk < k as int)
                    &&& self.decls@[cc].kind == Kind::Append
                    &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state == BlockState::Private
                },
                forall|i: int, j: int|
                    0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                        to_free@[i] != to_free@[j],
                to_publish@.len() >= old(to_publish)@.len(),
                forall|i: int| 0 <= i < old(to_publish)@.len() ==> to_publish@[i] == old(to_publish)@[i],
                pc@.len() == to_publish@.len(),
                forall|i: int| 0 <= i < to_publish@.len() ==> {
                    let (b, key) = #[trigger] to_publish@[i];
                    let (cc, kk) = pc@[i];
                    &&& 0 <= cc <= c as int
                    &&& 0 <= kk < self.num_indices as int
                    &&& (cc < c as int || kk < k as int)
                    &&& self.decls@[cc].kind == Kind::Append
                    &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                    &&& (kk + 1) * (self.block_size as int) <= m as int
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Private
                    &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                    &&& self.valid_key(key.spec_view())
                    &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
                },
                forall|i: int, j: int|
                    0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                        to_publish@[i].0 != to_publish@[j].0,
                forall|i: int, j: int|
                    0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                        to_publish@[i].0 != to_free@[j],
            decreases ni - k,
        {
            let ghost prev_free = to_free@;
            let ghost prev_pub = to_publish@;
            proof {
                assert((k as int) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                    requires 0 <= (k as int) < (ni as int), bs >= 1;
                assert(((k as int) + 1) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                    requires 0 <= (k as int) < (ni as int), bs >= 1;
            }
            let start = k * bs;
            let end = (k + 1) * bs;
            match self.reqs[r].tab[c][k] {
                None => {
                    row.push(None);
                }
                Some(b) => {
                    let is_priv = matches!(self.blocks[b].state, BlockState::Private);
                    let unheld = win > 0 && win <= m && end <= m - win;
                    let dropped = is_priv && (start >= reserved || unheld);
                    let full = is_priv && end <= m && !unheld;

                    proof {
                        assert(unheld == self.commit_unheld(c as int, k as int, m as int));
                        assert(dropped == spec_commit_dropped(*self, r as int, c as int, k as int, m as int, reserved as int));
                        assert(full == spec_commit_full(*self, r as int, c as int, k as int, m as int));
                        if is_priv {
                            reveal(Contexts::priv_unique);
                            assert forall|i: int| 0 <= i < to_free@.len() implies to_free@[i] != b by {
                                let bf = to_free@[i];
                                let (cc, kk) = fc@[i];
                                assert(cc < c as int || kk < k as int);
                                if bf == b {
                                    assert(cc == c as int && kk == k as int);
                                }
                            };
                            assert forall|i: int| 0 <= i < to_publish@.len() implies to_publish@[i].0 != b by {
                                let (bp, _kp) = to_publish@[i];
                                let (cc, kk) = pc@[i];
                                assert(cc < c as int || kk < k as int);
                                if bp == b {
                                    assert(cc == c as int && kk == k as int);
                                }
                            };
                        }
                    }

                    if dropped || unheld {
                        row.push(None);
                        if dropped {
                            to_free.push(b);
                            fc = Ghost(fc@.push((c as int, k as int)));
                        }
                    } else if full {
                        let key = self.make_block_key(c, r2, k);
                        proof {
                            self.lemma_commit_full_block_matches_key(r as int, c as int, k as int, m as int, r2@);
                        }
                        match self.lookup_shared(g, &key) {
                            Some(sb) => {
                                proof {
                                    assert(self.has_shared_key(g, key.spec_view()));
                                    assert(spec_commit_dup(*self, r as int, c as int, k as int, m as int, r2@));
                                }
                                row.push(Some(sb));
                                to_free.push(b);
                                fc = Ghost(fc@.push((c as int, k as int)));
                            }
                            None => {
                                proof {
                                    assert(!spec_commit_dup(*self, r as int, c as int, k as int, m as int, r2@));
                                }
                                row.push(Some(b));
                                to_publish.push((b, key));
                                pc = Ghost(pc@.push((c as int, k as int)));
                            }
                        }
                    } else {
                        row.push(Some(b));
                        if done && is_priv {
                            to_free.push(b);
                            fc = Ghost(fc@.push((c as int, k as int)));
                        }
                    }
                }
            }
            proof {
                Self::lemma_commit_plan_lists_append_step(
                    *self, r as int, m as int, reserved as int, r2@, done, prev_free, to_free@, prev_pub, to_publish@, c as int, k as int,
                );
            }
            k = k + 1;
        }
        (row, fc, pc)
    }

    fn commit_plan_overwrite_row(
        &self,
        r: usize,
        c: usize,
        boundary: usize,
        take_snaps: &Vec<bool>,
        snap_blocks: &Vec<Option<usize>>,
    ) -> (row: Vec<Option<usize>>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Overwrite,
            take_snaps@.len() == self.decls@.len(),
            snap_blocks@.len() == self.decls@.len(),
        ensures
            row@.len() == self.num_indices as int,
            forall|k: int| 0 <= k < self.num_indices as int ==>
                (#[trigger] row@[k]) == (
                    if take_snaps@[c as int] && (k + 1) * (self.block_size as int) == boundary as int {
                        snap_blocks@[c as int]
                    } else {
                        self.reqs@[r as int].tab@[c as int]@[k]
                    }
                ),
    {
        let ni = self.num_indices;
        let bs = self.block_size;
        let mut row: Vec<Option<usize>> = Vec::new();
        let mut k: usize = 0;
        while k < ni
            invariant
                self.wf(),
                0 <= k <= ni,
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                (c as int) < self.decls@.len(),
                take_snaps@.len() == self.decls@.len(),
                snap_blocks@.len() == self.decls@.len(),
                row@.len() == k as int,
                forall|kk: int| 0 <= kk < k as int ==>
                    (#[trigger] row@[kk]) == (
                        if take_snaps@[c as int] && (kk + 1) * (bs as int) == boundary as int {
                            snap_blocks@[c as int]
                        } else {
                            self.reqs@[r as int].tab@[c as int]@[kk]
                        }
                    ),
            decreases ni - k,
        {
            proof {
                assert(((k as int) + 1) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                    requires 0 <= (k as int) < (ni as int), bs >= 1;
            }
            if take_snaps[c] && (k + 1) * bs == boundary {
                row.push(snap_blocks[c]);
            } else {
                row.push(self.reqs[r].tab[c][k]);
            }
            k = k + 1;
        }
        row
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(100)]
    fn commit_plan(
        &self,
        r: usize,
        m: usize,
        reserved: usize,
        r2: &Vec<Token>,
        done: bool,
        boundary: usize,
        take_snaps: &Vec<bool>,
        snap_blocks: &Vec<Option<usize>>,
    ) -> (res: (Vec<Vec<Option<usize>>>, Vec<usize>, Vec<(usize, BlockKey)>))
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            self.reqs@[r as int].steps@.len() >= 1,
            self.reqs@[r as int].steps@[0].forwarded,
            m == self.reqs@[r as int].steps@[0].committed_pos,
            r2@ == self.reqs@[r as int].steps@[0].out@,
            m <= reserved,
            forall|d: int| 1 <= d <= m as int ==> self.ever@.contains(r2@.subrange(0, d)),
            take_snaps@.len() == self.decls@.len(),
            snap_blocks@.len() == self.decls@.len(),
            forall|c: int| 0 <= c < self.decls@.len() ==> match #[trigger] snap_blocks@[c] {
                Some(b) => {
                    &&& take_snaps@[c]
                    &&& self.decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Shared
                    &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                }
                None => !take_snaps@[c],
            },
        ensures
            res.0@.len() == self.decls@.len(),
            forall|c: int| 0 <= c < self.decls@.len() ==> (#[trigger] res.0@[c])@.len() == self.num_indices as int,
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= k < self.num_indices as int ==>
                self.commit_append_cell_post(r as int, c, k, m as int, reserved as int, r2@, #[trigger] res.0@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Overwrite
                && 0 <= k < self.num_indices as int ==>
                (#[trigger] res.0@[c]@[k]) == (
                    if take_snaps@[c] && (k + 1) * (self.block_size as int) == boundary as int {
                        snap_blocks@[c]
                    } else {
                        self.reqs@[r as int].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < res.1@.len() ==> {
                let b = (#[trigger] res.1@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
                &&& self.spec_holds(r as int, b)
                &&& (!done ==> (
                    !self.spec_holds_live(r as int, b)
                    && forall|cc: int, kk: int|
                        0 <= cc < self.decls@.len() && 0 <= kk < self.num_indices as int ==>
                            res.0@[cc]@[kk] != Some(b as usize)
                ))
            },
            forall|i: int, j: int|
                0 <= i < res.1@.len() && 0 <= j < res.1@.len() && i != j ==>
                    res.1@[i] != res.1@[j],
            forall|i: int| 0 <= i < res.2@.len() ==> {
                let (b, key) = #[trigger] res.2@[i];
                &&& (b as int) < self.blocks@.len()
                &&& self.blocks@[b as int].state == BlockState::Private
                &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                &&& self.valid_key(key.spec_view())
                &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
                &&& exists|cc: int, kk: int|
                    0 <= cc < self.decls@.len()
                    && self.decls@[cc].kind == Kind::Append
                    && 0 <= kk < self.num_indices as int
                    && self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                    && (kk + 1) * (self.block_size as int) <= m as int
            },
            forall|i: int, j: int|
                0 <= i < res.2@.len() && 0 <= j < res.2@.len() && i != j ==>
                    res.2@[i].0 != res.2@[j].0,
            forall|i: int, j: int|
                0 <= i < res.2@.len() && 0 <= j < res.1@.len() ==>
                    res.2@[i].0 != res.1@[j],
            Self::spec_commit_plan_lists(
                *self,
                r as int,
                m as int,
                reserved as int,
                r2@,
                done,
                res.1@,
                res.2@,
                self.decls@.len() as int,
                0,
                if done { self.decls@.len() as int } else { 0 },
            ),
    {
        let nc = self.decls.len();
        let mut new_tab: Vec<Vec<Option<usize>>> = Vec::new();
        let mut to_free: Vec<usize> = Vec::new();
        let mut to_publish: Vec<(usize, BlockKey)> = Vec::new();
        let mut fc: Ghost<Seq<(int, int)>> = Ghost(Seq::empty());
        let mut pc: Ghost<Seq<(int, int)>> = Ghost(Seq::empty());
        let mut c: usize = 0;
        proof {
            Self::lemma_commit_plan_lists_init(*self, r as int, m as int, reserved as int, r2@, done);
        }

        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                self.reqs@[r as int].steps@.len() >= 1,
                self.reqs@[r as int].steps@[0].forwarded,
                m == self.reqs@[r as int].steps@[0].committed_pos,
                r2@ == self.reqs@[r as int].steps@[0].out@,
                m <= reserved,
                forall|d: int| 1 <= d <= m as int ==> self.ever@.contains(r2@.subrange(0, d)),
                Self::spec_commit_plan_lists(*self, r as int, m as int, reserved as int, r2@, done, to_free@, to_publish@, c as int, 0, 0),
                take_snaps@.len() == nc as int,
                snap_blocks@.len() == nc as int,
                new_tab@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> (#[trigger] new_tab@[cc])@.len() == self.num_indices as int,
                forall|cc: int, kk: int|
                    0 <= cc < c as int
                    && self.decls@[cc].kind == Kind::Append
                    && 0 <= kk < self.num_indices as int ==>
                    self.commit_append_cell_post(r as int, cc, kk, m as int, reserved as int, r2@, #[trigger] new_tab@[cc]@[kk]),
                forall|cc: int, kk: int|
                    0 <= cc < c as int
                    && self.decls@[cc].kind == Kind::Overwrite
                    && 0 <= kk < self.num_indices as int ==>
                    (#[trigger] new_tab@[cc]@[kk]) == (
                        if take_snaps@[cc] && (kk + 1) * (self.block_size as int) == boundary as int {
                            snap_blocks@[cc]
                        } else {
                            self.reqs@[r as int].tab@[cc]@[kk]
                        }
                    ),
                fc@.len() == to_free@.len(),
                forall|i: int| 0 <= i < to_free@.len() ==> {
                    let b = (#[trigger] to_free@[i]) as int;
                    let (cc, kk) = fc@[i];
                    &&& 0 <= cc < c as int
                    &&& 0 <= kk < self.num_indices as int
                    &&& self.decls@[cc].kind == Kind::Append
                    &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state == BlockState::Private
                    &&& (!done ==> new_tab@[cc]@[kk] != Some(b as usize))
                },
                forall|i: int, j: int|
                    0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                        to_free@[i] != to_free@[j],
                pc@.len() == to_publish@.len(),
                forall|i: int| 0 <= i < to_publish@.len() ==> {
                    let (b, key) = #[trigger] to_publish@[i];
                    let (cc, kk) = pc@[i];
                    &&& 0 <= cc < c as int
                    &&& 0 <= kk < self.num_indices as int
                    &&& self.decls@[cc].kind == Kind::Append
                    &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                    &&& (kk + 1) * (self.block_size as int) <= m as int
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Private
                    &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                    &&& self.valid_key(key.spec_view())
                    &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
                },
                forall|i: int, j: int|
                    0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                        to_publish@[i].0 != to_publish@[j].0,
                forall|i: int, j: int|
                    0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                        to_publish@[i].0 != to_free@[j],
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let (row, fc2, pc2) = self.commit_plan_append_row(
                    r, c, m, reserved, r2, done, &mut to_free, &mut to_publish, fc, pc,
                );
                new_tab.push(row);
                fc = fc2;
                pc = pc2;
            } else {
                let row = self.commit_plan_overwrite_row(r, c, boundary, take_snaps, snap_blocks);
                new_tab.push(row);
            }
            proof {
                Self::lemma_commit_plan_lists_next_row(*self, r as int, m as int, reserved as int, r2@, done, to_free@, to_publish@, c as int);
            }
            c = c + 1;
        }

        if done {
            let ghost tab_free_len = to_free@.len();
            let mut lc: usize = 0;
            while lc < nc
                invariant
                    self.wf(),
                    0 <= lc <= nc,
                    nc == self.decls@.len(),
                    (r as int) < self.reqs@.len(),
                    self.reqs@[r as int].state == RequestState::Running,
                    Self::spec_commit_plan_lists(*self, r as int, m as int, reserved as int, r2@, true, to_free@, to_publish@, nc as int, 0, lc as int),
                    to_free@.len() >= tab_free_len,
                    fc@.len() == tab_free_len,
                    forall|i: int| 0 <= i < tab_free_len ==> {
                        let b = (#[trigger] to_free@[i]) as int;
                        let (cc, kk) = fc@[i];
                        &&& 0 <= cc < nc as int
                        &&& 0 <= kk < self.num_indices as int
                        &&& self.decls@[cc].kind == Kind::Append
                        &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                        &&& 0 <= b < self.blocks@.len()
                        &&& self.blocks@[b].state == BlockState::Private
                    },
                    forall|i: int| tab_free_len <= i < to_free@.len() ==> {
                        let b = (#[trigger] to_free@[i]) as int;
                        &&& 0 <= b < self.blocks@.len()
                        &&& self.blocks@[b].state == BlockState::Private
                        &&& exists|cc: int| 0 <= cc < lc as int
                            && self.reqs@[r as int].live@[cc] == Some(b as usize)
                    },
                    forall|i: int, j: int|
                        0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                            to_free@[i] != to_free@[j],
                    pc@.len() == to_publish@.len(),
                    forall|i: int| 0 <= i < to_publish@.len() ==> {
                        let (b, key) = #[trigger] to_publish@[i];
                        let (cc, kk) = pc@[i];
                        &&& 0 <= cc < nc as int
                        &&& 0 <= kk < self.num_indices as int
                        &&& self.decls@[cc].kind == Kind::Append
                        &&& self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                        &&& (kk + 1) * (self.block_size as int) <= m as int
                        &&& (b as int) < self.blocks@.len()
                        &&& self.blocks@[b as int].state == BlockState::Private
                        &&& self.blocks@[b as int].group == Some(self.reqs@[r as int].group)
                        &&& self.valid_key(key.spec_view())
                        &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
                    },
                    forall|i: int, j: int|
                        0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                            to_publish@[i].0 != to_free@[j],
                decreases nc - lc,
            {
                let ghost prev_free = to_free@;
                if matches!(self.decls[lc].kind, Kind::Overwrite) {
                    let lb = match self.reqs[r].live[lc] {
                        Some(lb) => lb,
                        None => {
                            proof { assert(false); }
                            0
                        }
                    };
                    proof {
                        reveal(Contexts::priv_unique);
                        assert(self.reqs@[r as int].live@[lc as int] == Some(lb));
                        assert forall|i: int| 0 <= i < to_free@.len() implies to_free@[i] != lb by {
                            let bf = to_free@[i];
                            if i < tab_free_len {
                                let (cc, kk) = fc@[i];
                                assert(self.reqs@[r as int].tab@[cc]@[kk] == Some(bf));
                                assert(self.reqs@[r as int].tab@[cc]@[kk] != Some(lb));
                            } else {
                                let cc = choose|cc: int| 0 <= cc < lc as int
                                    && self.reqs@[r as int].live@[cc] == Some(bf);
                                if bf == lb {
                                    assert(cc == lc as int);
                                }
                            }
                        };
                        assert forall|i: int| 0 <= i < to_publish@.len() implies to_publish@[i].0 != lb by {
                            let (bp, _kp) = to_publish@[i];
                            let (cc, kk) = pc@[i];
                            assert(self.reqs@[r as int].tab@[cc]@[kk] == Some(bp));
                            assert(self.reqs@[r as int].tab@[cc]@[kk] != Some(lb));
                        };
                    }
                    to_free.push(lb);
                }
                proof {
                    Self::lemma_commit_plan_lists_done_live_step(
                        *self, r as int, m as int, reserved as int, r2@, prev_free, to_free@, to_publish@, lc as int,
                    );
                }
                lc = lc + 1;
            }
        }

        proof {
            reveal(Contexts::priv_unique);
            assert forall|i: int| 0 <= i < to_free@.len() implies {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
                &&& self.spec_holds(r as int, b)
                &&& (!done ==> (
                    !self.spec_holds_live(r as int, b)
                    && forall|cc: int, kk: int|
                        0 <= cc < self.decls@.len() && 0 <= kk < self.num_indices as int ==>
                            new_tab@[cc]@[kk] != Some(b as usize)
                ))
            } by {
                let b = to_free@[i] as int;
                if !done {
                    let (c0, k0) = fc@[i];
                    assert(self.reqs@[r as int].tab@[c0]@[k0] == Some(b as usize));
                    assert(self.spec_holds_tab(r as int, b));
                    assert(!self.spec_holds_live(r as int, b));
                    assert forall|cc: int, kk: int|
                        0 <= cc < self.decls@.len() && 0 <= kk < self.num_indices as int
                    implies new_tab@[cc]@[kk] != Some(b as usize) by {
                        if new_tab@[cc]@[kk] == Some(b as usize) {
                            if self.decls@[cc].kind == Kind::Overwrite {
                                if take_snaps@[cc] && (kk + 1) * (self.block_size as int) == boundary as int {
                                    assert(snap_blocks@[cc] == Some(b as usize));
                                    assert(self.blocks@[b].state == BlockState::Shared);
                                } else {
                                    assert(self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize));
                                    assert(self.blocks@[b].state == BlockState::Shared);
                                }
                            } else {
                                assert(self.commit_append_cell_post(r as int, cc, kk, m as int, reserved as int, r2@, new_tab@[cc]@[kk]));
                                assert(self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize));
                                assert(cc == c0 && kk == k0);
                                assert(new_tab@[c0]@[k0] != Some(b as usize));
                            }
                        }
                    };
                } else {
                    if self.spec_holds_tab(r as int, b) || self.spec_holds_live(r as int, b) {
                        assert(self.spec_holds(r as int, b));
                    } else {
                        assert(false);
                    }
                }
            };
            assert forall|i: int| 0 <= i < to_publish@.len() implies {
                let (b, key) = #[trigger] to_publish@[i];
                exists|cc: int, kk: int|
                    0 <= cc < self.decls@.len()
                    && self.decls@[cc].kind == Kind::Append
                    && 0 <= kk < self.num_indices as int
                    && self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                    && (kk + 1) * (self.block_size as int) <= m as int
            } by {
                let (bp, _kp) = to_publish@[i];
                let (cc, kk) = pc@[i];
                assert(0 <= cc < self.decls@.len()
                    && self.decls@[cc].kind == Kind::Append
                    && 0 <= kk < self.num_indices as int
                    && self.reqs@[r as int].tab@[cc]@[kk] == Some(bp)
                    && (kk + 1) * (self.block_size as int) <= m as int);
            };
        }
        (new_tab, to_free, to_publish)
    }

    proof fn lemma_commit_running_req_inv(
        pre: &Self,
        post: &Self,
        r: int,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
        snap_blocks: Seq<Option<usize>>,
    )
        requires
            pre.wf(),
            post.config_wf(),
            post.block_inv(),
            0 <= r < pre.reqs@.len(),
            pre.reqs@[r].state == RequestState::Running,
            pre.reqs@[r].steps@.len() >= 1,
            pre.reqs@[r].steps@[0].forwarded,
            m == pre.reqs@[r].steps@[0].committed_pos as int,
            r2 == pre.reqs@[r].steps@[0].out@,
            reserved == m + (spec_sum_bounds(
                pre.reqs@[r].steps@.subrange(1, pre.reqs@[r].steps@.len() as int),
            ) as int),
            m < r2.len() < pre.max_len as int,
            post.decls@ == pre.decls@,
            post.caps@ == pre.caps@,
            post.ver == pre.ver,
            post.ever == pre.ever,
            post.block_size == pre.block_size,
            post.max_len == pre.max_len,
            post.max_bound == pre.max_bound,
            post.max_in_flight == pre.max_in_flight,
            post.num_indices == pre.num_indices,
            post.blocks@ == pre.blocks@,
            post.reqs@.len() == pre.reqs@.len(),
            forall|r2_idx: int| 0 <= r2_idx < pre.reqs@.len() && r2_idx != r ==>
                post.reqs@[r2_idx] == pre.reqs@[r2_idx],
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].rec@ == r2,
            post.reqs@[r].n == m as usize,
            post.reqs@[r].group == pre.reqs@[r].group,
            post.reqs@[r].live@ == pre.reqs@[r].live@,
            post.reqs@[r].steps@ =~= pre.reqs@[r].steps@.subrange(1, pre.reqs@[r].steps@.len() as int),
            take_snaps.len() == pre.decls@.len(),
            snap_blocks.len() == pre.decls@.len(),
            forall|c: int| 0 <= c < pre.decls@.len() ==> match #[trigger] snap_blocks[c] {
                Some(b) => {
                    &&& take_snaps[c]
                    &&& pre.decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < pre.blocks@.len()
                    &&& pre.blocks@[b as int].state == BlockState::Shared
                    &&& pre.blocks@[b as int].group == Some(pre.reqs@[r].group)
                }
                None => !take_snaps[c],
            },
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Append
                && 0 <= k < pre.num_indices as int ==>
                pre.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] post.reqs@[r].tab@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Overwrite
                && 0 <= k < pre.num_indices as int ==>
                (#[trigger] post.reqs@[r].tab@[c]@[k]) == (
                    if take_snaps[c] && (k + 1) * (pre.block_size as int) == boundary {
                        snap_blocks[c]
                    } else {
                        pre.reqs@[r].tab@[c]@[k]
                    }
                ),
        ensures
            post.req_inv(),
    {
        let bs = pre.block_size as int;
        let g = pre.reqs@[r].group;
        let old_req = pre.reqs@[r];
        let old_steps = old_req.steps@;
        let rest = old_steps.subrange(1, old_steps.len() as int);
        reveal(Contexts::step_inv);
        lemma_sum_bounds_tail(old_steps);
        assert(old_steps[0].base == old_req.n);
        assert(old_steps[0].top as int == old_steps[0].base as int + old_steps[0].bound as int);
        assert((old_req.n as int) < m && m <= old_steps[0].top as int);
        assert(spec_upper(post.reqs@[r]) == reserved);
        assert(reserved <= spec_upper(old_req));
        assert(reserved <= pre.max_len as int);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
            let req = #[trigger] post.reqs@[rr];
            &&& req.rec@.len() >= 1
            &&& req.state != RequestState::Done ==> req.rec@.len() < post.max_len as int
            &&& req.state != RequestState::Running ==> {
                &&& req.n == 0
                &&& req.steps@.len() == 0
                &&& forall|c: int, k: int|
                    0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int ==>
                        req.tab@[c]@[k].is_none()
                &&& forall|c: int|
                    0 <= c < post.decls@.len() ==> req.live@[c].is_none()
            }
            &&& req.state == RequestState::Running ==> {
                &&& (req.n as int) < req.rec@.len()
                &&& (req.n as int) < post.max_len as int
                &&& req.steps@.len() <= post.max_in_flight as nat
                &&& spec_upper(req) <= post.max_len as int
                &&& forall|c: int| 0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Append ==> {
                    &&& req.live@[c].is_none()
                    &&& forall|k: int| 0 <= k < post.num_indices as int ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < post.blocks@.len()
                                &&& post.blocks@[b as int].state != BlockState::Free
                                &&& post.blocks@[b as int].group == Some(req.group)
                                &&& k * bs < spec_upper(req)
                                &&& ((k + 1) * bs > req.n as int ==>
                                    post.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                }
                &&& forall|c: int| 0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Overwrite ==> {
                    &&& match req.live@[c] {
                        Some(lb) => {
                            &&& (lb as int) < post.blocks@.len()
                            &&& post.blocks@[lb as int].state == BlockState::Private
                            &&& post.blocks@[lb as int].group == Some(req.group)
                        }
                        None => false,
                    }
                    &&& forall|k: int| 0 <= k < post.num_indices as int ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < post.blocks@.len()
                                &&& post.blocks@[b as int].state == BlockState::Shared
                                &&& post.blocks@[b as int].group == Some(req.group)
                            }
                            None => true,
                        }
                }
            }
        } by {
            if rr == r {
                assert forall|c: int| 0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Append implies {
                    &&& post.reqs@[r].live@[c].is_none()
                    &&& forall|k: int| 0 <= k < post.num_indices as int ==>
                        match #[trigger] post.reqs@[r].tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < post.blocks@.len()
                                &&& post.blocks@[b as int].state != BlockState::Free
                                &&& post.blocks@[b as int].group == Some(g)
                                &&& k * bs < reserved
                                &&& ((k + 1) * bs > m ==>
                                    post.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                } by {
                    assert forall|k: int| 0 <= k < post.num_indices as int implies
                        match #[trigger] post.reqs@[r].tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < post.blocks@.len()
                                &&& post.blocks@[b as int].state != BlockState::Free
                                &&& post.blocks@[b as int].group == Some(g)
                                &&& k * bs < reserved
                                &&& ((k + 1) * bs > m ==>
                                    post.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                    by {
                        assert(pre.commit_append_cell_post(r, c, k, m, reserved, r2, post.reqs@[r].tab@[c]@[k]));
                        if let Some(nb) = post.reqs@[r].tab@[c]@[k] {
                            let ob = pre.reqs@[r].tab@[c]@[k].unwrap();
                            assert((k + 1) * bs > k * bs) by (nonlinear_arith) requires bs >= 1;
                            if k * bs >= reserved {
                                assert((k + 1) * bs > pre.reqs@[r].n as int);
                                assert(pre.blocks@[ob as int].state == BlockState::Private);
                                assert(post.reqs@[r].tab@[c]@[k].is_none());
                            }
                            if (k + 1) * bs > m {
                                assert((k + 1) * bs > pre.reqs@[r].n as int);
                                assert(pre.blocks@[ob as int].state == BlockState::Private);
                                assert(nb == ob);
                            }
                        }
                    };
                };
                assert forall|c: int| 0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Overwrite implies {
                    &&& match post.reqs@[r].live@[c] {
                        Some(lb) => {
                            &&& (lb as int) < post.blocks@.len()
                            &&& post.blocks@[lb as int].state == BlockState::Private
                            &&& post.blocks@[lb as int].group == Some(g)
                        }
                        None => false,
                    }
                    &&& forall|k: int| 0 <= k < post.num_indices as int ==>
                        match #[trigger] post.reqs@[r].tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < post.blocks@.len()
                                &&& post.blocks@[b as int].state == BlockState::Shared
                                &&& post.blocks@[b as int].group == Some(g)
                            }
                            None => true,
                        }
                } by {
                    assert forall|k: int| 0 <= k < post.num_indices as int implies
                        match #[trigger] post.reqs@[r].tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < post.blocks@.len()
                                &&& post.blocks@[b as int].state == BlockState::Shared
                                &&& post.blocks@[b as int].group == Some(g)
                            }
                            None => true,
                        }
                    by {
                        if take_snaps[c] && (k + 1) * bs == boundary {
                            assert(post.reqs@[r].tab@[c]@[k] == snap_blocks[c]);
                        }
                    };
                };
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    proof fn lemma_commit_running_step_inv(
        pre: &Self,
        post: &Self,
        r: int,
        m: int,
        reserved: int,
        r2: Seq<Token>,
    )
        requires
            pre.wf(),
            post.config_wf(),
            0 <= r < pre.reqs@.len(),
            pre.reqs@[r].state == RequestState::Running,
            pre.reqs@[r].steps@.len() >= 1,
            pre.reqs@[r].steps@[0].forwarded,
            m == pre.reqs@[r].steps@[0].committed_pos as int,
            r2 == pre.reqs@[r].steps@[0].out@,
            reserved == m + (spec_sum_bounds(
                pre.reqs@[r].steps@.subrange(1, pre.reqs@[r].steps@.len() as int),
            ) as int),
            post.decls@ == pre.decls@,
            post.ver == pre.ver,
            post.block_size == pre.block_size,
            post.max_len == pre.max_len,
            post.max_bound == pre.max_bound,
            post.max_in_flight == pre.max_in_flight,
            post.num_indices == pre.num_indices,
            post.blocks@ == pre.blocks@,
            post.reqs@.len() == pre.reqs@.len(),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].rec@ == r2,
            post.reqs@[r].n == m as usize,
            post.reqs@[r].steps@ =~= pre.reqs@[r].steps@.subrange(1, pre.reqs@[r].steps@.len() as int),
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Append
                && 0 <= k < pre.num_indices as int ==>
                pre.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] post.reqs@[r].tab@[c]@[k]),
        ensures
            post.step_inv(),
    {
        reveal(Contexts::step_inv);
        let bs = pre.block_size as int;
        let old_req = pre.reqs@[r];
        let old_steps = old_req.steps@;
        let post_req = post.reqs@[r];
        let rest = post_req.steps@;
        lemma_sum_bounds_tail(old_steps);
        assert(old_steps[0].base == old_req.n);
        assert(old_steps[0].top as int == old_steps[0].base as int + old_steps[0].bound as int);
        assert((old_req.n as int) < m && m <= old_steps[0].top as int);
        assert(spec_upper(post_req) == reserved);
        assert(reserved <= spec_upper(old_req));

        assert forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int
            && step_index(k, m, reserved, bs)
        implies (
            post_req.tab@[c]@[k] == old_req.tab@[c]@[k]
            && match #[trigger] post_req.tab@[c]@[k] {
                Some(b) => (b as int) < post.blocks@.len()
                    && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            }
        ) by {
            assert(step_index(k, old_req.n as int, spec_upper(old_req), bs));
            let b = old_req.tab@[c]@[k].unwrap();
            assert(pre.blocks@[b as int].state == BlockState::Private);
            assert(!pre.commit_unheld(c, k, m));
            assert(pre.commit_append_cell_post(r, c, k, m, reserved, r2, post_req.tab@[c]@[k]));
            assert(post_req.tab@[c]@[k] == Some(b));
        };

        assert forall|i: int, j: int|
            0 <= j < i < rest.len() && rest[i].forwarded
        implies rest[j].forwarded by {
            assert(rest[i] == old_steps[i + 1]);
            assert(rest[j] == old_steps[j + 1]);
            assert(0 <= j + 1 < i + 1 < old_steps.len());
        };

        assert forall|j: int| 0 <= j < rest.len() implies {
            let s = #[trigger] rest[j];
            let step_top_bound = post_req.n as int + spec_sum_bounds(rest.subrange(0, j + 1)) as int;
            &&& 1 <= s.bound <= post.max_bound
            &&& s.blocks@.len() == post.decls@.len()
            &&& forall|c: int| 0 <= c < post.decls@.len() ==>
                (#[trigger] s.blocks@[c])@.len() == post.num_indices as int
            &&& forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int
                && step_index(k, post_req.n as int, step_top_bound, bs) ==>
                (#[trigger] s.blocks@[c]@[k]) == post_req.tab@[c]@[k]
            &&& s.forwarded ==> {
                let prev_n = if j == 0 { post_req.n as int } else { rest[j - 1].committed_pos as int };
                let prev_rec = if j == 0 { post_req.rec@ } else { rest[j - 1].out@ };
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
        } by {
            let s = rest[j];
            assert(s == old_steps[j + 1]);
            let step_top_post = m + spec_sum_bounds(rest.subrange(0, j + 1)) as int;
            let step_top_pre = old_req.n as int + spec_sum_bounds(old_steps.subrange(0, j + 2)) as int;
            lemma_sum_bounds_tail_subrange(old_steps, j + 2);
            assert(old_steps.subrange(1, old_steps.len() as int).subrange(0, j + 1) =~= rest.subrange(0, j + 1));
            assert(step_top_post <= step_top_pre);
            lemma_sum_bounds_subrange_mono(rest, j + 1, rest.len() as int);
            assert(rest.subrange(0, rest.len() as int) =~= rest);
            assert(step_top_post <= reserved);
            assert forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int
                && step_index(k, m, step_top_post, bs)
            implies (#[trigger] s.blocks@[c]@[k]) == post_req.tab@[c]@[k] by {
                assert(step_index(k, old_req.n as int, step_top_pre, bs));
                assert(step_index(k, m, reserved, bs));
                assert(s.blocks@[c]@[k] == old_req.tab@[c]@[k]);
                assert(post_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
            };
            if s.forwarded {
                if j == 0 {
                    assert(old_steps[0].committed_pos as int == m);
                    assert(old_steps[0].out@ == r2);
                } else {
                    assert(rest[j - 1] == old_steps[j]);
                }
            }
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    proof fn lemma_commit_running_content_inv(
        pre: &Self,
        post: &Self,
        r: int,
        m: int,
        reserved: int,
        r2: Seq<Token>,
    )
        requires
            pre.wf(),
            post.config_wf(),
            post.block_inv(),
            0 <= r < pre.reqs@.len(),
            pre.reqs@[r].state == RequestState::Running,
            pre.reqs@[r].steps@.len() >= 1,
            pre.reqs@[r].steps@[0].forwarded,
            m == pre.reqs@[r].steps@[0].committed_pos as int,
            r2 == pre.reqs@[r].steps@[0].out@,
            reserved == m + (spec_sum_bounds(
                pre.reqs@[r].steps@.subrange(1, pre.reqs@[r].steps@.len() as int),
            ) as int),
            m < r2.len() < pre.max_len as int,
            post.decls@ == pre.decls@,
            post.ver == pre.ver,
            post.block_size == pre.block_size,
            post.max_len == pre.max_len,
            post.max_bound == pre.max_bound,
            post.max_in_flight == pre.max_in_flight,
            post.num_indices == pre.num_indices,
            post.blocks@ == pre.blocks@,
            post.reqs@.len() == pre.reqs@.len(),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].rec@ == r2,
            post.reqs@[r].n == m as usize,
            post.reqs@[r].live@ == pre.reqs@[r].live@,
            post.reqs@[r].steps@ =~= pre.reqs@[r].steps@.subrange(1, pre.reqs@[r].steps@.len() as int),
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Append
                && 0 <= k < pre.num_indices as int ==>
                pre.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] post.reqs@[r].tab@[c]@[k]),
        ensures
            post.content_inv(),
            spec_dev_n(post.reqs@[r]) == spec_dev_n(pre.reqs@[r]),
            spec_dev_rec(post.reqs@[r]) == spec_dev_rec(pre.reqs@[r]),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        let bs = pre.block_size as int;
        let old_req = pre.reqs@[r];
        let post_req = post.reqs@[r];
        let old_steps = old_req.steps@;
        let rest = post_req.steps@;
        lemma_ran_count_tail_fwd(old_steps);
        lemma_ran_count_props(old_steps);
        lemma_step_chain_bounds(old_req, pre.max_len as int);
        let rc_old = spec_ran_count(old_steps) as int;
        assert(rest =~= old_steps.subrange(1, old_steps.len() as int));
        let rc_new = spec_ran_count(rest) as int;
        assert(rc_new == rc_old - 1);
        assert(rc_old <= old_steps.len());
        if rc_old == 1 {
            assert(rc_new == 0);
            assert(spec_dev_n(post_req) == m);
            assert(spec_dev_n(old_req) == old_steps[0].committed_pos as int);
            assert(spec_dev_rec(post_req) == r2);
            assert(spec_dev_rec(old_req) == old_steps[0].out@);
        } else {
            assert(2 <= rc_old <= old_steps.len());
            assert(1 <= rc_new <= rest.len());
            assert(rest[rc_new - 1] == old_steps[rc_old - 1]);
            assert(spec_dev_n(post_req) == spec_dev_n(old_req));
            assert(spec_dev_rec(post_req) == spec_dev_rec(old_req));
        }
        let dn = spec_dev_n(post_req);
        let drec = spec_dev_rec(post_req);
        assert(r2.len() <= drec.len());
        assert(drec.subrange(0, r2.len() as int) =~= r2);

        assert forall|c: int, i: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= i < dn
        implies match #[trigger] post_req.tab@[c]@[block_of(i, bs)] {
            Some(nb) => post.blocks@[nb as int].val@[slot_of(i, bs)]
                == Some(pos_content(
                    post.ver as nat,
                    c as nat,
                    post.decls@[c].by_content,
                    drec,
                    i,
                )),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, post.num_indices as int);
            let k = block_of(i, bs);
            let j = slot_of(i, bs);
            assert(pre.commit_append_cell_post(r, c, k, m, reserved, r2, post_req.tab@[c]@[k]));
            if let Some(nb) = post_req.tab@[c]@[k] {
                let ob = old_req.tab@[c]@[k].unwrap();
                let by_c = pre.decls@[c].by_content;
                if nb != ob {
                    assert((k + 1) * bs <= m);
                    assert(i < (k + 1) * bs);
                    assert(i < m);
                    let key = block_key_spec(pre.ver as nat, c as nat, by_c, r2, k, bs);
                    assert(pre.blocks@[nb as int].key.unwrap().spec_view() == key);
                    assert(pre.blocks@[nb as int].val@ =~= key_content(key, bs as nat));
                    lemma_block_key_content_match(pre.ver as nat, c as nat, by_c, r2, k, bs);
                    assert(k * bs + j == i);
                    if by_c {
                        assert(drec[i] == drec.subrange(0, r2.len() as int)[i]);
                        assert(drec[i] == r2[i]);
                    } else {
                        assert(drec.subrange(0, i + 1) =~= r2.subrange(0, i + 1));
                    }
                }
            }
        };
    }

    proof fn lemma_commit_running_retained_inv(
        pre: &Self,
        post: &Self,
        r: int,
        m: int,
        reserved: int,
        r2: Seq<Token>,
    )
        requires
            pre.wf(),
            post.config_wf(),
            0 <= r < pre.reqs@.len(),
            pre.reqs@[r].state == RequestState::Running,
            pre.reqs@[r].steps@.len() >= 1,
            pre.reqs@[r].steps@[0].forwarded,
            m == pre.reqs@[r].steps@[0].committed_pos as int,
            r2 == pre.reqs@[r].steps@[0].out@,
            m <= reserved <= spec_upper(pre.reqs@[r]),
            m < r2.len() < pre.max_len as int,
            post.decls@ == pre.decls@,
            post.block_size == pre.block_size,
            post.max_len == pre.max_len,
            post.num_indices == pre.num_indices,
            post.reqs@.len() == pre.reqs@.len(),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].n == m as usize,
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Append
                && 0 <= k < pre.num_indices as int ==>
                pre.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] post.reqs@[r].tab@[c]@[k]),
        ensures
            post.retained_inv(),
    {
        reveal(Contexts::retained_inv);
        reveal(Contexts::step_inv);
        let bs = pre.block_size as int;
        let old_req = pre.reqs@[r];
        assert(old_req.steps@[0].base == old_req.n);
        assert((old_req.n as int) < m);
        assert forall|rr: int|
            0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running
        implies {
            let req = post.reqs@[rr];
            forall|c: int, i: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(post.decls@[c].window as nat, req.n as nat, i as nat) ==>
                (#[trigger] req.tab@[c]@[block_of(i, bs)]).is_some()
        } by {
            if rr == r {
                assert forall|c: int, i: int|
                    0 <= c < post.decls@.len()
                    && post.decls@[c].kind == Kind::Append
                    && 0 <= i < m
                    && reads_pos(post.decls@[c].window as nat, m as nat, i as nat)
                implies (#[trigger] post.reqs@[r].tab@[c]@[block_of(i, bs)]).is_some() by {
                    lemma_div_mod_bounds(i, bs, post.max_len as int, post.num_indices as int);
                    let k = block_of(i, bs);
                    assert(k * bs <= i < (k + 1) * bs);
                    assert(k * bs < m);
                    assert(k * bs < reserved);
                    assert(!pre.commit_unheld(c, k, m));
                    if i >= old_req.n as int {
                        assert(step_index(k, old_req.n as int, spec_upper(old_req), bs));
                        assert(old_req.tab@[c]@[k].is_some());
                    } else {
                        assert(reads_pos(pre.decls@[c].window as nat, old_req.n as nat, i as nat));
                        assert(old_req.tab@[c]@[k].is_some());
                    }
                    assert(pre.commit_append_cell_post(r, c, k, m, reserved, r2, post.reqs@[r].tab@[c]@[k]));
                };
            }
        };
    }

    proof fn lemma_commit_running_priv_unique(
        pre: &Self,
        post: &Self,
        r: int,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
        snap_blocks: Seq<Option<usize>>,
    )
        requires
            pre.wf(),
            post.config_wf(),
            0 <= r < pre.reqs@.len(),
            pre.reqs@[r].state == RequestState::Running,
            post.decls@ == pre.decls@,
            post.block_size == pre.block_size,
            post.num_indices == pre.num_indices,
            post.blocks@ == pre.blocks@,
            post.reqs@.len() == pre.reqs@.len(),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r].live@ == pre.reqs@[r].live@,
            take_snaps.len() == pre.decls@.len(),
            snap_blocks.len() == pre.decls@.len(),
            forall|c: int| 0 <= c < pre.decls@.len() ==> match #[trigger] snap_blocks[c] {
                Some(b) => {
                    &&& take_snaps[c]
                    &&& pre.decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < pre.blocks@.len()
                    &&& pre.blocks@[b as int].state == BlockState::Shared
                }
                None => !take_snaps[c],
            },
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Append
                && 0 <= k < pre.num_indices as int ==>
                pre.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] post.reqs@[r].tab@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Overwrite
                && 0 <= k < pre.num_indices as int ==>
                (#[trigger] post.reqs@[r].tab@[c]@[k]) == (
                    if take_snaps[c] && (k + 1) * (pre.block_size as int) == boundary {
                        snap_blocks[c]
                    } else {
                        pre.reqs@[r].tab@[c]@[k]
                    }
                ),
        ensures
            post.priv_unique(),
    {
        reveal(Contexts::priv_unique);
        assert forall|c: int, k: int, b: usize|
            0 <= c < post.decls@.len()
            && 0 <= k < post.num_indices as int
            && post.reqs@[r].tab@[c]@[k] == Some(b)
            && (b as int) < post.blocks@.len()
            && post.blocks@[b as int].state == BlockState::Private
        implies pre.reqs@[r].tab@[c]@[k] == Some(b) by {
            if pre.decls@[c].kind == Kind::Append {
                assert(pre.commit_append_cell_post(r, c, k, m, reserved, r2, post.reqs@[r].tab@[c]@[k]));
            } else {
                if take_snaps[c] && (k + 1) * (pre.block_size as int) == boundary {
                    assert(snap_blocks[c] == Some(b));
                    assert(pre.blocks@[b as int].state == BlockState::Shared);
                }
            }
        };
        assert forall|r1: int, r2_idx: int, b: int|
            0 <= r1 < post.reqs@.len()
            && 0 <= r2_idx < post.reqs@.len()
            && 0 <= b < post.blocks@.len()
            && post.blocks@[b].state == BlockState::Private
            && #[trigger] post.spec_holds(r1, b)
            && #[trigger] post.spec_holds(r2_idx, b)
        implies r1 == r2_idx by {
            if r1 == r {
                if post.spec_holds_tab(r, b) {
                    let (c, k) = choose|c: int, k: int|
                        0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                        && post.reqs@[r].tab@[c]@[k] == Some(b as usize);
                    assert(pre.reqs@[r].tab@[c]@[k] == Some(b as usize));
                    assert(pre.spec_holds_tab(r, b));
                }
                assert(pre.spec_holds(r, b));
            } else {
                assert(pre.spec_holds(r1, b));
            }
            if r2_idx == r {
                if post.spec_holds_tab(r, b) {
                    let (c, k) = choose|c: int, k: int|
                        0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                        && post.reqs@[r].tab@[c]@[k] == Some(b as usize);
                    assert(pre.reqs@[r].tab@[c]@[k] == Some(b as usize));
                    assert(pre.spec_holds_tab(r, b));
                }
                assert(pre.spec_holds(r, b));
            } else {
                assert(pre.spec_holds(r2_idx, b));
            }
        };
        assert forall|rr: int, c1: int, c2: int, k: int|
            0 <= rr < post.reqs@.len()
            && 0 <= c1 < post.decls@.len()
            && 0 <= c2 < post.decls@.len()
            && 0 <= k < post.num_indices as int
        implies match #[trigger] post.reqs@[rr].live@[c1] {
            Some(b) => #[trigger] post.reqs@[rr].tab@[c2]@[k] != Some(b),
            None => true,
        } by {
            if rr == r {
                if let Some(b) = post.reqs@[r].live@[c1] {
                    assert(pre.reqs@[r].live@[c1] == Some(b));
                    assert(pre.decls@[c1].kind == Kind::Overwrite);
                    assert(pre.blocks@[b as int].state == BlockState::Private);
                    if post.reqs@[r].tab@[c2]@[k] == Some(b) {
                        assert(pre.reqs@[r].tab@[c2]@[k] == Some(b));
                    }
                }
            }
        };
    }

    fn publish_private_block(&mut self, b: usize, g: usize, key: BlockKey)
        requires
            old(self).wf(),
            (b as int) < old(self).blocks@.len(),
            (g as int) < old(self).caps@.len(),
            old(self).blocks@[b as int].state == BlockState::Private,
            old(self).blocks@[b as int].group == Some(g),
            old(self).valid_key(key.spec_view()),
            old(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), old(self).block_size as nat),
            forall|rr: int| 0 <= rr < old(self).reqs@.len() ==> !old(self).spec_holds_live(rr, b as int),
            forall|rr: int, c: int, k: int|
                0 <= rr < old(self).reqs@.len()
                && 0 <= c < old(self).decls@.len()
                && 0 <= k < old(self).num_indices as int
                && old(self).reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                    &&& old(self).decls@[c].kind == Kind::Append
                    &&& (k + 1) * (old(self).block_size as int) <= old(self).reqs@[rr].n as int
                },
        ensures
            final(self).wf(),
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).blocks@[b as int].state == BlockState::Shared,
            final(self).blocks@[b as int].group == Some(g),
            final(self).blocks@[b as int].key == Some(key),
            final(self).blocks@[b as int].val@ == old(self).blocks@[b as int].val@,
            forall|i: int| 0 <= i < old(self).blocks@.len() && i != b as int ==>
                final(self).blocks@[i] == old(self).blocks@[i],
    {
        let ghost val = self.blocks@[b as int].val@;
        self.blocks.set(b, Block {
            state: BlockState::Shared,
            group: Some(g),
            key: Some(key),
            val: Ghost(val),
        });
        proof {
            Self::lemma_same_group_nonfree_counts(old(self).blocks@, self.blocks@, b as int, self.caps@.len());
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv()) by {
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && self.reqs@[rr].state == RequestState::Running implies {
                    let req = #[trigger] self.reqs@[rr];
                    &&& forall|c: int| 0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Append ==>
                        forall|k: int| 0 <= k < self.num_indices as int ==>
                            match #[trigger] req.tab@[c]@[k] {
                                Some(bb) => (bb as int) < self.blocks@.len()
                                    && self.blocks@[bb as int].state != BlockState::Free
                                    && self.blocks@[bb as int].group == Some(req.group)
                                    && k * (self.block_size as int) < spec_upper(req)
                                    && ((k + 1) * (self.block_size as int) > req.n as int ==>
                                        self.blocks@[bb as int].state == BlockState::Private),
                                None => true,
                            }
                    &&& forall|c: int| 0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite ==>
                        match req.live@[c] {
                            Some(lb) => (lb as int) < self.blocks@.len()
                                && self.blocks@[lb as int].state == BlockState::Private
                                && self.blocks@[lb as int].group == Some(req.group),
                            None => false,
                        }
                } by {
                    assert(!old(self).spec_holds_live(rr, b as int));
                };
            };
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
                let bs = self.block_size as int;
                assert forall|rr: int, c: int, k: int|
                    0 <= rr < self.reqs@.len()
                    && self.reqs@[rr].state == RequestState::Running
                    && 0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Append
                    && 0 <= k < self.num_indices as int
                    && step_index(k, self.reqs@[rr].n as int, spec_upper(self.reqs@[rr]), bs)
                implies match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Some(bb) => (bb as int) < self.blocks@.len()
                        && self.blocks@[bb as int].state == BlockState::Private,
                    None => false,
                } by {
                    let bb = old(self).reqs@[rr].tab@[c]@[k].unwrap();
                    if bb == b {
                        assert((k + 1) * bs <= old(self).reqs@[rr].n as int);
                    }
                    assert(bb != b);
                    assert(self.blocks@[bb as int] == old(self).blocks@[bb as int]);
                };
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
            };
            assert forall|rr: int, bb: int| 0 <= rr < self.reqs@.len() && 0 <= bb < self.blocks@.len()
                implies self.spec_holds(rr, bb) == old(self).spec_holds(rr, bb)
            by {};
            assert(self.priv_unique()) by {
                reveal(Contexts::priv_unique);
            };
        }
    }

    fn commit_publish_list(&mut self, g: usize, to_publish: &Vec<(usize, BlockKey)>)
        requires
            old(self).wf(),
            (g as int) < old(self).caps@.len(),
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                &&& (b as int) < old(self).blocks@.len()
                &&& old(self).blocks@[b as int].state == BlockState::Private
                &&& old(self).blocks@[b as int].group == Some(g)
                &&& old(self).valid_key(key.spec_view())
                &&& old(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), old(self).block_size as nat)
                &&& forall|rr: int| 0 <= rr < old(self).reqs@.len() ==> !old(self).spec_holds_live(rr, b as int)
                &&& forall|rr: int, c: int, k: int|
                    0 <= rr < old(self).reqs@.len()
                    && 0 <= c < old(self).decls@.len()
                    && 0 <= k < old(self).num_indices as int
                    && old(self).reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                        &&& old(self).decls@[c].kind == Kind::Append
                        &&& (k + 1) * (old(self).block_size as int) <= old(self).reqs@[rr].n as int
                    }
            },
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                    to_publish@[i].0 != to_publish@[j].0,
        ensures
            final(self).wf(),
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() ==>
                (forall|i: int| 0 <= i < to_publish@.len() ==> to_publish@[i].0 as int != b) ==>
                    final(self).blocks@[b] == old(self).blocks@[b],
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                &&& final(self).blocks@[b as int].state == BlockState::Shared
                &&& final(self).blocks@[b as int].group == Some(g)
                &&& final(self).blocks@[b as int].key.is_some()
                &&& final(self).blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
                &&& final(self).blocks@[b as int].val@ == old(self).blocks@[b as int].val@
            },
    {
        let len = to_publish.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.wf(),
                0 <= i <= len,
                len == to_publish@.len(),
                (g as int) < self.caps@.len(),
                self.reqs@ == old(self).reqs@,
                self.decls@ == old(self).decls@,
                self.caps@ == old(self).caps@,
                self.used@ == old(self).used@,
                self.free_count == old(self).free_count,
                self.ver == old(self).ver,
                self.ever == old(self).ever,
                self.block_size == old(self).block_size,
                self.max_len == old(self).max_len,
                self.max_bound == old(self).max_bound,
                self.max_in_flight == old(self).max_in_flight,
                self.num_indices == old(self).num_indices,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < old(self).blocks@.len() ==>
                    (forall|j: int| 0 <= j < i as int ==> to_publish@[j].0 as int != b) ==>
                        self.blocks@[b] == old(self).blocks@[b],
                forall|j: int| 0 <= j < i as int ==> {
                    let (b, key) = #[trigger] to_publish@[j];
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Shared
                    &&& self.blocks@[b as int].group == Some(g)
                    &&& self.blocks@[b as int].key.is_some()
                    &&& self.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
                    &&& self.blocks@[b as int].val@ == old(self).blocks@[b as int].val@
                },
                forall|j: int| i as int <= j < len as int ==> {
                    let (b, key) = #[trigger] to_publish@[j];
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Private
                    &&& self.blocks@[b as int].group == Some(g)
                    &&& self.valid_key(key.spec_view())
                    &&& self.blocks@[b as int].val@ =~= key_content(key.spec_view(), self.block_size as nat)
                    &&& forall|rr: int| 0 <= rr < self.reqs@.len() ==> !self.spec_holds_live(rr, b as int)
                    &&& forall|rr: int, c: int, k: int|
                        0 <= rr < self.reqs@.len()
                        && 0 <= c < self.decls@.len()
                        && 0 <= k < self.num_indices as int
                        && self.reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                            &&& self.decls@[c].kind == Kind::Append
                            &&& (k + 1) * (self.block_size as int) <= self.reqs@[rr].n as int
                        }
                },
                forall|a: int, b_idx: int|
                    0 <= a < len as int && 0 <= b_idx < len as int && a != b_idx ==>
                        to_publish@[a].0 != to_publish@[b_idx].0,
            decreases len - i,
        {
            let b = to_publish[i].0;
            let key = to_publish[i].1.clone_key();
            let ghost pre = *self;
            self.publish_private_block(b, g, key);
            proof {
                assert(self.blocks@[b as int].val@ == old(self).blocks@[b as int].val@) by {
                    assert(pre.blocks@[b as int] == old(self).blocks@[b as int]);
                };
                assert forall|j: int| 0 <= j < i as int implies {
                    let (bb, k2) = #[trigger] to_publish@[j];
                    &&& self.blocks@[bb as int].state == BlockState::Shared
                    &&& self.blocks@[bb as int].group == Some(g)
                    &&& self.blocks@[bb as int].key.is_some()
                    &&& self.blocks@[bb as int].key.unwrap().spec_view() == k2.spec_view()
                    &&& self.blocks@[bb as int].val@ == old(self).blocks@[bb as int].val@
                } by {
                    let (bb, _k2) = to_publish@[j];
                    assert(bb != b);
                    assert(self.blocks@[bb as int] == pre.blocks@[bb as int]);
                };
                assert forall|j: int| (i as int) + 1 <= j < len as int implies {
                    let (bb, k2) = #[trigger] to_publish@[j];
                    &&& (bb as int) < self.blocks@.len()
                    &&& self.blocks@[bb as int].state == BlockState::Private
                    &&& self.blocks@[bb as int].group == Some(g)
                    &&& self.valid_key(k2.spec_view())
                    &&& self.blocks@[bb as int].val@ =~= key_content(k2.spec_view(), self.block_size as nat)
                    &&& forall|rr: int| 0 <= rr < self.reqs@.len() ==> !self.spec_holds_live(rr, bb as int)
                    &&& forall|rr: int, c: int, k: int|
                        0 <= rr < self.reqs@.len()
                        && 0 <= c < self.decls@.len()
                        && 0 <= k < self.num_indices as int
                        && self.reqs@[rr].tab@[c]@[k] == Some(bb) ==> {
                            &&& self.decls@[c].kind == Kind::Append
                            &&& (k + 1) * (self.block_size as int) <= self.reqs@[rr].n as int
                        }
                } by {
                    let (bb, _k2) = to_publish@[j];
                    assert(bb != b);
                    assert(self.blocks@[bb as int] == pre.blocks@[bb as int]);
                    assert forall|rr: int| 0 <= rr < self.reqs@.len() implies !self.spec_holds_live(rr, bb as int) by {
                        assert(!pre.spec_holds_live(rr, bb as int));
                        assert(self.spec_holds_live(rr, bb as int) == pre.spec_holds_live(rr, bb as int));
                    };
                };
            }
            i = i + 1;
        }
    }

    fn commit_clear_tails(&mut self, r: usize, lo: usize, hi: usize)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (lo as int) >= spec_dev_n(old(self).reqs@[r as int]),
        ensures
            final(self).wf(),
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@.len() == old(self).blocks@.len(),
            Self::spec_tail_clear_prefix(
                *old(self),
                *final(self),
                r as int,
                lo as int,
                hi as int,
                final(self).decls@.len() as int,
                0,
            ),
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let mut c: usize = 0;
        proof {
            Self::lemma_tail_clear_prefix_init(*old(self), r as int, lo as int, hi as int);
        }
        while c < nc
            invariant
                self.wf(),
                old(self).wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                (r as int) < self.reqs@.len(),
                self.reqs@ == old(self).reqs@,
                self.decls@ == old(self).decls@,
                self.caps@ == old(self).caps@,
                self.used@ == old(self).used@,
                self.free_count == old(self).free_count,
                self.ver == old(self).ver,
                self.ever == old(self).ever,
                self.block_size == old(self).block_size,
                self.max_len == old(self).max_len,
                self.max_bound == old(self).max_bound,
                self.max_in_flight == old(self).max_in_flight,
                self.num_indices == old(self).num_indices,
                self.blocks@.len() == old(self).blocks@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                (lo as int) >= spec_dev_n(self.reqs@[r as int]),
                Self::spec_tail_clear_prefix(*old(self), *self, r as int, lo as int, hi as int, c as int, 0),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.wf(),
                        old(self).wf(),
                        0 <= c < nc,
                        0 <= k <= ni,
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        (r as int) < self.reqs@.len(),
                        self.reqs@ == old(self).reqs@,
                        self.decls@ == old(self).decls@,
                        self.caps@ == old(self).caps@,
                        self.used@ == old(self).used@,
                        self.free_count == old(self).free_count,
                        self.ver == old(self).ver,
                        self.ever == old(self).ever,
                        self.block_size == old(self).block_size,
                        self.max_len == old(self).max_len,
                        self.max_bound == old(self).max_bound,
                        self.max_in_flight == old(self).max_in_flight,
                        self.num_indices == old(self).num_indices,
                        self.blocks@.len() == old(self).blocks@.len(),
                        self.reqs@[r as int].state == RequestState::Running,
                        (lo as int) >= spec_dev_n(self.reqs@[r as int]),
                        self.decls@[c as int].kind == Kind::Append,
                        Self::spec_tail_clear_prefix(*old(self), *self, r as int, lo as int, hi as int, c as int, k as int),
                    decreases ni - k,
                {
                    let ghost pre_k = *self;
                    if let Some(b) = self.reqs[r].tab[c][k] {
                        proof {
                            Self::lemma_tail_clear_prefix_same_state(*old(self), pre_k, r as int, lo as int, hi as int, c as int, k as int, b as int);
                        }
                        if matches!(self.blocks[b].state, BlockState::Private) {
                            self.clear_private_block_range(r, c, k, b, lo, hi);
                        }
                    }
                    proof {
                        Self::lemma_tail_clear_prefix_step(*old(self), pre_k, *self, r as int, lo as int, hi as int, c as int, k as int);
                    }
                    k = k + 1;
                }
            }
            proof {
                Self::lemma_tail_clear_prefix_next_row(*old(self), *self, r as int, lo as int, hi as int, c as int);
            }
            c = c + 1;
        }
    }

    proof fn lemma_commit_done_lists_unheld(
        pre: &Self,
        post: &Self,
        r: int,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= r < pre.reqs@.len(),
            post.reqs@.len() == pre.reqs@.len(),
            post.blocks@ == pre.blocks@,
            post.decls@ == pre.decls@,
            post.caps@ == pre.caps@,
            post.ver == pre.ver,
            post.ever == pre.ever,
            post.block_size == pre.block_size,
            post.num_indices == pre.num_indices,
            post.reqs@[r].state == RequestState::Done,
            post.reqs@[r].group == pre.reqs@[r].group,
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            forall|i: int| 0 <= i < to_free.len() ==> {
                let b = (#[trigger] to_free[i]) as int;
                &&& 0 <= b < pre.blocks@.len()
                &&& pre.blocks@[b].state == BlockState::Private
                &&& pre.spec_holds(r, b)
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let (b, key) = #[trigger] to_publish[i];
                &&& (b as int) < pre.blocks@.len()
                &&& pre.blocks@[b as int].state == BlockState::Private
                &&& pre.blocks@[b as int].group == Some(pre.reqs@[r].group)
                &&& pre.valid_key(key.spec_view())
                &&& pre.blocks@[b as int].val@ =~= key_content(key.spec_view(), pre.block_size as nat)
                &&& pre.spec_holds(r, b as int)
            },
        ensures
            forall|i: int| 0 <= i < to_free.len() ==> {
                let b = (#[trigger] to_free[i]) as int;
                &&& 0 <= b < post.blocks@.len()
                &&& post.blocks@[b].state == BlockState::Private
                &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds(rr, b)
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let (b, key) = #[trigger] to_publish[i];
                &&& (b as int) < post.blocks@.len()
                &&& post.blocks@[b as int].state == BlockState::Private
                &&& post.blocks@[b as int].group == Some(post.reqs@[r].group)
                &&& post.valid_key(key.spec_view())
                &&& post.blocks@[b as int].val@ =~= key_content(key.spec_view(), post.block_size as nat)
                &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds_live(rr, b as int)
                &&& forall|rr: int, c: int, k: int|
                    0 <= rr < post.reqs@.len()
                    && 0 <= c < post.decls@.len()
                    && 0 <= k < post.num_indices as int
                    && post.reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                        &&& post.decls@[c].kind == Kind::Append
                        &&& (k + 1) * (post.block_size as int) <= post.reqs@[rr].n as int
                    }
            },
    {
        reveal(Contexts::priv_unique);
        assert forall|i: int| 0 <= i < to_free.len() implies
            forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds(rr, (#[trigger] to_free[i]) as int)
        by {
            let b = to_free[i] as int;
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies !post.spec_holds(rr, b) by {
                if rr == r {
                    assert(!post.spec_holds(r, b));
                } else if post.spec_holds(rr, b) {
                    assert(pre.spec_holds(rr, b));
                    assert(rr == r);
                }
            };
        };
        assert forall|i: int| 0 <= i < to_publish.len() implies {
            let (b, _key) = #[trigger] to_publish[i];
            &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds_live(rr, b as int)
            &&& forall|rr: int, c: int, k: int|
                0 <= rr < post.reqs@.len()
                && 0 <= c < post.decls@.len()
                && 0 <= k < post.num_indices as int
                && post.reqs@[rr].tab@[c]@[k] == Some(b) ==> false
        } by {
            let (b, _key) = to_publish[i];
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies !post.spec_holds(rr, b as int) by {
                if rr == r {
                    assert(!post.spec_holds(r, b as int));
                } else if post.spec_holds(rr, b as int) {
                    assert(pre.spec_holds(rr, b as int));
                    assert(rr == r);
                }
            };
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies !post.spec_holds_live(rr, b as int) by {
                assert(!post.spec_holds(rr, b as int));
            };
            assert forall|rr: int, c: int, k: int|
                0 <= rr < post.reqs@.len()
                && 0 <= c < post.decls@.len()
                && 0 <= k < post.num_indices as int
                && post.reqs@[rr].tab@[c]@[k] == Some(b)
            implies false by {
                assert(post.spec_holds_tab(rr, b as int));
                assert(post.spec_holds(rr, b as int));
            };
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    fn commit_install_done(
        &mut self,
        r: usize,
        r2: Vec<Token>,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            r2@.len() >= old(self).max_len as int,
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state == BlockState::Private
                &&& old(self).spec_holds(r as int, b)
            },
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                &&& (b as int) < old(self).blocks@.len()
                &&& old(self).blocks@[b as int].state == BlockState::Private
                &&& old(self).blocks@[b as int].group == Some(old(self).reqs@[r as int].group)
                &&& old(self).valid_key(key.spec_view())
                &&& old(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), old(self).block_size as nat)
                &&& old(self).spec_holds(r as int, b as int)
            },
        ensures
            final(self).wf(),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Done,
            final(self).reqs@[r as int].n == 0,
            final(self).reqs@[r as int].rec@ == r2@,
            final(self).reqs@[r as int].group == old(self).reqs@[r as int].group,
            final(self).reqs@[r as int].steps@.len() == 0,
            spec_req_empty_cells(final(self).reqs@[r as int], final(self).decls@.len() as int, final(self).num_indices as int),
            forall|r2_idx: int| 0 <= r2_idx < old(self).reqs@.len() && r2_idx != r as int ==>
                final(self).reqs@[r2_idx] == old(self).reqs@[r2_idx],
            final(self).blocks@ == old(self).blocks@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < final(self).blocks@.len()
                &&& final(self).blocks@[b].state == BlockState::Private
                &&& forall|rr: int| 0 <= rr < final(self).reqs@.len() ==> !final(self).spec_holds(rr, b)
            },
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                &&& (b as int) < final(self).blocks@.len()
                &&& final(self).blocks@[b as int].state == BlockState::Private
                &&& final(self).blocks@[b as int].group == Some(final(self).reqs@[r as int].group)
                &&& final(self).valid_key(key.spec_view())
                &&& final(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), final(self).block_size as nat)
                &&& forall|rr: int| 0 <= rr < final(self).reqs@.len() ==> !final(self).spec_holds_live(rr, b as int)
                &&& forall|rr: int, c: int, k: int|
                    0 <= rr < final(self).reqs@.len()
                    && 0 <= c < final(self).decls@.len()
                    && 0 <= k < final(self).num_indices as int
                    && final(self).reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                        &&& final(self).decls@[c].kind == Kind::Append
                        &&& (k + 1) * (final(self).block_size as int) <= final(self).reqs@[rr].n as int
                    }
            },
    {
        let g = self.reqs[r].group;
        let new_req = Request {
            state: RequestState::Done,
            rec: r2,
            n: 0,
            group: g,
            tab: Self::empty_tab(self.decls.len(), self.num_indices),
            live: Self::empty_live(self.decls.len()),
            steps: Vec::new(),
        };
        let ghost pre = *self;
        self.reqs.set(r, new_req);
        proof {
            Self::lemma_release_set_wf(&pre, self, r as int);
            Self::lemma_commit_done_lists_unheld(&pre, self, r as int, to_free@, to_publish@);
        }
    }

    proof fn lemma_commit_running_free_unheld(
        pre: &Self,
        post: &Self,
        r: int,
        to_free: Seq<usize>,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= r < pre.reqs@.len(),
            post.decls@ == pre.decls@,
            post.num_indices == pre.num_indices,
            post.blocks@ == pre.blocks@,
            post.reqs@.len() == pre.reqs@.len(),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r].live@ == pre.reqs@[r].live@,
            forall|i: int| 0 <= i < to_free.len() ==> {
                let b = (#[trigger] to_free[i]) as int;
                &&& 0 <= b < pre.blocks@.len()
                &&& pre.blocks@[b].state == BlockState::Private
                &&& pre.spec_holds(r, b)
                &&& !pre.spec_holds_live(r, b)
                &&& forall|cc: int, kk: int|
                    0 <= cc < pre.decls@.len() && 0 <= kk < pre.num_indices as int ==>
                        post.reqs@[r].tab@[cc]@[kk] != Some(b as usize)
            },
        ensures
            forall|i: int| 0 <= i < to_free.len() ==> {
                let b = (#[trigger] to_free[i]) as int;
                &&& 0 <= b < post.blocks@.len()
                &&& post.blocks@[b].state == BlockState::Private
                &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds(rr, b)
            },
    {
        reveal(Contexts::priv_unique);
        assert forall|i: int| 0 <= i < to_free.len() implies {
            let b = (#[trigger] to_free[i]) as int;
            &&& 0 <= b < post.blocks@.len()
            &&& post.blocks@[b].state == BlockState::Private
            &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds(rr, b)
        } by {
            let b = to_free[i] as int;
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies !post.spec_holds(rr, b) by {
                if rr == r {
                    assert(!post.spec_holds_live(r, b));
                    assert(!post.spec_holds_tab(r, b));
                } else if post.spec_holds(rr, b) {
                    assert(pre.spec_holds(rr, b));
                    assert(rr == r);
                }
            };
        };
    }

    proof fn lemma_commit_running_publish_ready(
        pre: &Self,
        post: &Self,
        r: int,
        m: int,
        reserved: int,
        boundary: int,
        take_snaps: Seq<bool>,
        snap_blocks: Seq<Option<usize>>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= r < pre.reqs@.len(),
            pre.reqs@[r].state == RequestState::Running,
            post.decls@ == pre.decls@,
            post.caps@ == pre.caps@,
            post.ver == pre.ver,
            post.ever == pre.ever,
            post.block_size == pre.block_size,
            post.num_indices == pre.num_indices,
            post.blocks@ == pre.blocks@,
            post.reqs@.len() == pre.reqs@.len(),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==>
                post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].n as int == m,
            post.reqs@[r].group == pre.reqs@[r].group,
            post.reqs@[r].live@ == pre.reqs@[r].live@,
            take_snaps.len() == pre.decls@.len(),
            snap_blocks.len() == pre.decls@.len(),
            forall|c: int| 0 <= c < pre.decls@.len() ==> match #[trigger] snap_blocks[c] {
                Some(b) => {
                    &&& take_snaps[c]
                    &&& pre.decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < pre.blocks@.len()
                    &&& pre.blocks@[b as int].state == BlockState::Shared
                }
                None => !take_snaps[c],
            },
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Append
                && 0 <= k < pre.num_indices as int ==>
                pre.commit_append_cell_post(r, c, k, m, reserved, post.reqs@[r].rec@, #[trigger] post.reqs@[r].tab@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < pre.decls@.len()
                && pre.decls@[c].kind == Kind::Overwrite
                && 0 <= k < pre.num_indices as int ==>
                (#[trigger] post.reqs@[r].tab@[c]@[k]) == (
                    if take_snaps[c] && (k + 1) * (pre.block_size as int) == boundary {
                        snap_blocks[c]
                    } else {
                        pre.reqs@[r].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let (b, key) = #[trigger] to_publish[i];
                &&& (b as int) < pre.blocks@.len()
                &&& pre.blocks@[b as int].state == BlockState::Private
                &&& pre.blocks@[b as int].group == Some(pre.reqs@[r].group)
                &&& pre.valid_key(key.spec_view())
                &&& pre.blocks@[b as int].val@ =~= key_content(key.spec_view(), pre.block_size as nat)
                &&& exists|cc: int, kk: int|
                    0 <= cc < pre.decls@.len()
                    && pre.decls@[cc].kind == Kind::Append
                    && 0 <= kk < pre.num_indices as int
                    && pre.reqs@[r].tab@[cc]@[kk] == Some(b)
                    && (kk + 1) * (pre.block_size as int) <= m
            },
        ensures
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let (b, key) = #[trigger] to_publish[i];
                &&& (b as int) < post.blocks@.len()
                &&& post.blocks@[b as int].state == BlockState::Private
                &&& post.blocks@[b as int].group == Some(post.reqs@[r].group)
                &&& post.valid_key(key.spec_view())
                &&& post.blocks@[b as int].val@ =~= key_content(key.spec_view(), post.block_size as nat)
                &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds_live(rr, b as int)
                &&& forall|rr: int, c: int, k: int|
                    0 <= rr < post.reqs@.len()
                    && 0 <= c < post.decls@.len()
                    && 0 <= k < post.num_indices as int
                    && post.reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                        &&& post.decls@[c].kind == Kind::Append
                        &&& (k + 1) * (post.block_size as int) <= post.reqs@[rr].n as int
                    }
            },
    {
        reveal(Contexts::priv_unique);
        let g = post.reqs@[r].group;
        assert forall|i: int| 0 <= i < to_publish.len() implies {
            let (b, key) = #[trigger] to_publish[i];
            &&& (b as int) < post.blocks@.len()
            &&& post.blocks@[b as int].state == BlockState::Private
            &&& post.blocks@[b as int].group == Some(g)
            &&& post.valid_key(key.spec_view())
            &&& post.blocks@[b as int].val@ =~= key_content(key.spec_view(), post.block_size as nat)
            &&& forall|rr: int| 0 <= rr < post.reqs@.len() ==> !post.spec_holds_live(rr, b as int)
            &&& forall|rr: int, c: int, k: int|
                0 <= rr < post.reqs@.len()
                && 0 <= c < post.decls@.len()
                && 0 <= k < post.num_indices as int
                && post.reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                    &&& post.decls@[c].kind == Kind::Append
                    &&& (k + 1) * (post.block_size as int) <= post.reqs@[rr].n as int
                }
        } by {
            let (b, _key) = to_publish[i];
            let (c0, k0) = choose|cc: int, kk: int|
                0 <= cc < pre.decls@.len()
                && pre.decls@[cc].kind == Kind::Append
                && 0 <= kk < pre.num_indices as int
                && pre.reqs@[r].tab@[cc]@[kk] == Some(b)
                && (kk + 1) * (pre.block_size as int) <= m;
            assert(pre.spec_holds_tab(r, b as int));
            assert(pre.spec_holds(r, b as int));
            assert(!pre.spec_holds_live(r, b as int));
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies !post.spec_holds_live(rr, b as int) by {
                if post.spec_holds_live(rr, b as int) {
                    assert(pre.spec_holds_live(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                    assert(rr == r);
                }
            };
            assert forall|rr: int, c: int, k: int|
                0 <= rr < post.reqs@.len()
                && 0 <= c < post.decls@.len()
                && 0 <= k < post.num_indices as int
                && post.reqs@[rr].tab@[c]@[k] == Some(b)
            implies {
                &&& post.decls@[c].kind == Kind::Append
                &&& (k + 1) * (post.block_size as int) <= post.reqs@[rr].n as int
            } by {
                if rr != r {
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                    assert(rr == r);
                } else {
                    if pre.decls@[c].kind == Kind::Overwrite {
                        if take_snaps[c] && (k + 1) * (pre.block_size as int) == boundary {
                            assert(snap_blocks[c] == Some(b));
                            assert(pre.blocks@[b as int].state == BlockState::Shared);
                        } else {
                            assert(pre.reqs@[r].tab@[c]@[k] == Some(b));
                            assert(pre.blocks@[b as int].state == BlockState::Shared);
                        }
                    } else {
                        assert(pre.commit_append_cell_post(
                            r, c, k, m, reserved, post.reqs@[r].rec@, post.reqs@[r].tab@[c]@[k],
                        ));
                        assert(pre.reqs@[r].tab@[c]@[k] == Some(b));
                        assert(c == c0 && k == k0);
                    }
                }
            };
        };
    }

    #[verifier::opaque]
    spec fn spec_commit_tail_ready(
        s: Contexts,
        r: int,
        g: usize,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    ) -> bool {
        &&& forall|i: int| 0 <= i < to_free.len() ==> {
            let b = (#[trigger] to_free[i]) as int;
            &&& 0 <= b < s.blocks@.len()
            &&& s.blocks@[b].state == BlockState::Private
            &&& forall|rr: int| 0 <= rr < s.reqs@.len() ==> !s.spec_holds(rr, b)
        }
        &&& forall|i: int| 0 <= i < to_publish.len() ==> {
            let (b, key) = #[trigger] to_publish[i];
            &&& (b as int) < s.blocks@.len()
            &&& s.blocks@[b as int].state == BlockState::Private
            &&& s.blocks@[b as int].group == Some(g)
            &&& s.valid_key(key.spec_view())
            &&& s.blocks@[b as int].val@ =~= key_content(key.spec_view(), s.block_size as nat)
            &&& forall|rr: int| 0 <= rr < s.reqs@.len() ==> !s.spec_holds_live(rr, b as int)
            &&& forall|rr: int, c: int, k: int|
                0 <= rr < s.reqs@.len()
                && 0 <= c < s.decls@.len()
                && 0 <= k < s.num_indices as int
                && s.reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                    &&& s.decls@[c].kind == Kind::Append
                    &&& (k + 1) * (s.block_size as int) <= s.reqs@[rr].n as int
                }
        }
    }

    spec fn spec_commit_pub_item_pre(
        s: Contexts,
        r: int,
        g: usize,
        m: int,
        b: usize,
        key: BlockKey,
    ) -> bool {
        &&& (b as int) < s.blocks@.len()
        &&& s.blocks@[b as int].state == BlockState::Private
        &&& s.blocks@[b as int].group == Some(g)
        &&& s.valid_key(key.spec_view())
        &&& s.blocks@[b as int].val@ =~= key_content(key.spec_view(), s.block_size as nat)
        &&& exists|cc: int, kk: int|
            0 <= cc < s.decls@.len()
            && s.decls@[cc].kind == Kind::Append
            && 0 <= kk < s.num_indices as int
            && (#[trigger] s.reqs@[r].tab@[cc]@[kk]) == Some(b)
            && (kk + 1) * (s.block_size as int) <= m
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(40)]
    fn commit_install_running(
        &mut self,
        r: usize,
        m: usize,
        reserved: usize,
        r2: Vec<Token>,
        boundary: usize,
        take_snaps: &Vec<bool>,
        snap_blocks: &Vec<Option<usize>>,
        new_tab: Vec<Vec<Option<usize>>>,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() >= 1,
            old(self).reqs@[r as int].steps@[0].forwarded,
            m == old(self).reqs@[r as int].steps@[0].committed_pos,
            r2@ == old(self).reqs@[r as int].steps@[0].out@,
            (reserved as int) == (m as int) + (spec_sum_bounds(
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
            ) as int),
            (m as int) < r2@.len() < old(self).max_len as int,
            take_snaps@.len() == old(self).decls@.len(),
            snap_blocks@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==> match #[trigger] snap_blocks@[c] {
                Some(b) => {
                    &&& take_snaps@[c]
                    &&& old(self).decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[b as int].state == BlockState::Shared
                    &&& old(self).blocks@[b as int].group == Some(old(self).reqs@[r as int].group)
                }
                None => !take_snaps@[c],
            },
            new_tab@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==>
                (#[trigger] new_tab@[c])@.len() == old(self).num_indices as int,
            forall|c: int, k: int|
                0 <= c < old(self).decls@.len()
                && old(self).decls@[c].kind == Kind::Append
                && 0 <= k < old(self).num_indices as int ==>
                old(self).commit_append_cell_post(r as int, c, k, m as int, reserved as int, r2@, #[trigger] new_tab@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < old(self).decls@.len()
                && old(self).decls@[c].kind == Kind::Overwrite
                && 0 <= k < old(self).num_indices as int ==>
                (#[trigger] new_tab@[c]@[k]) == (
                    if take_snaps@[c] && (k + 1) * (old(self).block_size as int) == boundary as int {
                        snap_blocks@[c]
                    } else {
                        old(self).reqs@[r as int].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state == BlockState::Private
                &&& old(self).spec_holds(r as int, b)
                &&& !old(self).spec_holds_live(r as int, b)
                &&& forall|cc: int, kk: int|
                    0 <= cc < old(self).decls@.len() && 0 <= kk < old(self).num_indices as int ==>
                        new_tab@[cc]@[kk] != Some(b as usize)
            },
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                Self::spec_commit_pub_item_pre(*old(self), r as int, old(self).reqs@[r as int].group, m as int, b, key)
            },
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].n == m,
            final(self).reqs@[r as int].rec@ == r2@,
            final(self).reqs@[r as int].group == old(self).reqs@[r as int].group,
            final(self).reqs@[r as int].live@ == old(self).reqs@[r as int].live@,
            final(self).reqs@[r as int].tab@ == new_tab@,
            final(self).reqs@[r as int].steps@ =~= old(self).reqs@[r as int].steps@.subrange(
                1, old(self).reqs@[r as int].steps@.len() as int,
            ),
            spec_dev_n(final(self).reqs@[r as int]) == spec_dev_n(old(self).reqs@[r as int]),
            forall|r2_idx: int| 0 <= r2_idx < old(self).reqs@.len() && r2_idx != r as int ==>
                final(self).reqs@[r2_idx] == old(self).reqs@[r2_idx],
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).blocks@ == old(self).blocks@,
            Self::spec_commit_tail_ready(*final(self), r as int, old(self).reqs@[r as int].group, to_free@, to_publish@),
    {
        let g = self.reqs[r].group;
        let ghost pre = *self;
        let mut req_slot = Request {
            state: RequestState::Done,
            rec: Vec::new(),
            n: 0,
            group: g,
            tab: Vec::new(),
            live: Vec::new(),
            steps: Vec::new(),
        };
        self.reqs.set_and_swap(r, &mut req_slot);
        let _ = req_slot.steps.remove(0);
        req_slot.rec = r2;
        req_slot.n = m;
        req_slot.tab = new_tab;
        self.reqs.set_and_swap(r, &mut req_slot);
        proof {
            assert(self.reqs@[r as int].steps@ =~= pre.reqs@[r as int].steps@.subrange(
                1, pre.reqs@[r as int].steps@.len() as int,
            ));
            assert(self.reqs@[r as int].live@ == pre.reqs@[r as int].live@);
            assert(self.reqs@[r as int].group == g);
            assert(self.reqs@[r as int].state == RequestState::Running);
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            Self::lemma_commit_running_req_inv(
                &pre, self, r as int, m as int, reserved as int, self.reqs@[r as int].rec@,
                boundary as int, take_snaps@, snap_blocks@,
            );
            Self::lemma_commit_running_step_inv(
                &pre, self, r as int, m as int, reserved as int, self.reqs@[r as int].rec@,
            );
            Self::lemma_commit_running_content_inv(
                &pre, self, r as int, m as int, reserved as int, self.reqs@[r as int].rec@,
            );
            reveal(Contexts::step_inv);
            lemma_sum_bounds_tail(pre.reqs@[r as int].steps@);
            assert(pre.reqs@[r as int].steps@[0].base == pre.reqs@[r as int].n);
            assert(pre.reqs@[r as int].steps@[0].top as int
                == pre.reqs@[r as int].steps@[0].base as int + pre.reqs@[r as int].steps@[0].bound as int);
            assert((m as int) <= pre.reqs@[r as int].steps@[0].top as int);
            assert((reserved as int) <= spec_upper(pre.reqs@[r as int]));
            Self::lemma_commit_running_retained_inv(
                &pre, self, r as int, m as int, reserved as int, self.reqs@[r as int].rec@,
            );
            Self::lemma_commit_running_priv_unique(
                &pre, self, r as int, m as int, reserved as int, self.reqs@[r as int].rec@,
                boundary as int, take_snaps@, snap_blocks@,
            );
            Self::lemma_commit_running_free_unheld(&pre, self, r as int, to_free@);
            Self::lemma_commit_running_publish_ready(
                &pre, self, r as int, m as int, reserved as int, boundary as int,
                take_snaps@, snap_blocks@, to_publish@,
            );
            assert(Self::spec_commit_tail_ready(*self, r as int, g, to_free@, to_publish@)) by {
                reveal(Contexts::spec_commit_tail_ready);
            };
        }
    }

    fn commit_check_snaps(&self, boundary: usize, take_snaps: &Vec<bool>) -> (ok: bool)
        requires
            self.wf(),
            take_snaps@.len() == self.decls@.len(),
        ensures
            ok ==> forall|cc: int| 0 <= cc < self.decls@.len() && take_snaps@[cc] ==>
                self.decls@[cc].kind == Kind::Overwrite && boundary > 0,
    {
        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                0 <= c <= nc,
                nc == self.decls@.len(),
                take_snaps@.len() == nc as int,
                forall|cc: int| 0 <= cc < c as int && take_snaps@[cc] ==>
                    self.decls@[cc].kind == Kind::Overwrite && boundary > 0,
            decreases nc - c,
        {
            if take_snaps[c] {
                if !matches!(self.decls[c].kind, Kind::Overwrite) || boundary == 0 {
                    return false;
                }
            }
            c = c + 1;
        }
        true
    }

    fn commit_prepare_record(
        &self,
        r: usize,
    ) -> (res: Option<(usize, usize, usize, Vec<Token>, usize, usize)>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
        ensures
            match res {
                None => true,
                Some((m, s_top, boundary, r2, reserved, written)) => {
                    let req = self.reqs@[r as int];
                    let rest = req.steps@.subrange(1, req.steps@.len() as int);
                    &&& req.state == RequestState::Running
                    &&& req.steps@.len() >= 1
                    &&& req.steps@[0].forwarded
                    &&& m == req.steps@[0].committed_pos
                    &&& s_top == req.steps@[0].top
                    &&& r2@ == req.steps@[0].out@
                    &&& reserved as int == (m as int) + (spec_sum_bounds(rest) as int)
                    &&& written as int == spec_written_max(m as int, rest)
                    &&& (req.steps@[0].base as int) < (m as int) <= (s_top as int)
                    &&& (m as int) < r2@.len()
                    &&& m <= reserved <= self.max_len
                    &&& m <= written <= self.max_len
                    &&& written as int >= spec_dev_n(req)
                    &&& (boundary as int) <= m as int
                    &&& (boundary > 0 ==> (
                        boundary >= self.block_size
                        && (boundary as nat) % (self.block_size as nat) == 0
                    ))
                    &&& ({
                        let qb = ((m as int) / (self.block_size as int)) * (self.block_size as int);
                        boundary as int == (if qb > req.steps@[0].base as int { qb } else { 0 })
                    })
                }
            },
    {
        if !matches!(self.reqs[r].state, RequestState::Running) || self.reqs[r].steps.is_empty() {
            return None;
        }
        if !self.reqs[r].steps[0].forwarded {
            return None;
        }
        proof {
            reveal(Contexts::step_inv);
            lemma_step_chain_bounds(self.reqs@[r as int], self.max_len as int);
        }
        let base = self.reqs[r].steps[0].base;
        let s_top = self.reqs[r].steps[0].top;
        let m = self.reqs[r].steps[0].committed_pos;
        let r2 = clone_tokens(&self.reqs[r].steps[0].out);
        let rest_bounds = self.commit_rest_bounds(r);
        let reserved = m + rest_bounds;
        let written = self.commit_rest_written(r, m);

        let bs = self.block_size;
        let q = m / bs;
        proof {
            assert((q as int) * (bs as int) <= m as int) by (nonlinear_arith)
                requires bs >= 1, q == m / bs, m >= 0;
            lemma_block_slot_roundtrip(q as int, 0, bs as int);
            assert(((q as int) * (bs as int)) % (bs as int) == 0);
            if (q as int) * (bs as int) > base as int {
                assert((q as int) >= 1) by (nonlinear_arith)
                    requires (q as int) * (bs as int) > base as int, base >= 0, bs >= 1;
                assert((q as int) * (bs as int) >= bs as int) by (nonlinear_arith)
                    requires q >= 1, bs >= 1;
            }
        }
        let qb = q * bs;
        let boundary: usize = if qb > base { qb } else { 0 };
        Some((m, s_top, boundary, r2, reserved, written))
    }

    #[verifier::opaque]
    spec fn spec_commit_finish_done_frame(
        old_m: Contexts,
        new_m: Contexts,
        r: int,
        g: usize,
        r2: Seq<Token>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    ) -> bool {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as nat;
        let nb = old_m.blocks@.len() as int;
        &&& spec_same_config(old_m, new_m)
        &&& new_m.ver == old_m.ver
        &&& new_m.ever == old_m.ever
        &&& new_m.reqs@.len() == old_m.reqs@.len()
        &&& forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r ==> new_m.reqs@[rr] == old_m.reqs@[rr]
        &&& new_m.reqs@[r].state == RequestState::Done
        &&& new_m.reqs@[r].n == 0
        &&& new_m.reqs@[r].rec@ == r2
        &&& new_m.reqs@[r].group == g
        &&& new_m.reqs@[r].steps@.len() == 0
        &&& spec_req_empty_cells(new_m.reqs@[r], nc, ni)
        &&& forall|i: int| 0 <= i < to_free.len() ==>
            spec_block_free(new_m.blocks@[to_free[i] as int], bs)
        &&& forall|i: int| 0 <= i < to_publish.len() ==> {
            let (b, key) = #[trigger] to_publish[i];
            &&& new_m.blocks@[b as int].state == BlockState::Shared
            &&& new_m.blocks@[b as int].group == Some(g)
            &&& new_m.blocks@[b as int].key.is_some()
            &&& new_m.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& new_m.blocks@[b as int].val@ == old_m.blocks@[b as int].val@
        }
        &&& forall|b: int| 0 <= b < nb
            && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b)
            && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b) ==>
            new_m.blocks@[b] == old_m.blocks@[b]
    }

    proof fn lemma_commit_finish_done_pack(
        old_m: Contexts,
        pre_pub: Contexts,
        post_pub: Contexts,
        post_free: Contexts,
        r: int,
        g: usize,
        r2: Seq<Token>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            spec_same_config(old_m, pre_pub),
            spec_same_config(old_m, post_pub),
            spec_same_config(old_m, post_free),
            pre_pub.ver == old_m.ver && post_pub.ver == old_m.ver && post_free.ver == old_m.ver,
            pre_pub.ever == old_m.ever && post_pub.ever == old_m.ever && post_free.ever == old_m.ever,
            pre_pub.blocks@ == old_m.blocks@,
            post_pub.reqs@ == pre_pub.reqs@,
            post_free.reqs@ == post_pub.reqs@,
            pre_pub.reqs@.len() == old_m.reqs@.len(),
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r ==> pre_pub.reqs@[rr] == old_m.reqs@[rr],
            pre_pub.reqs@[r].state == RequestState::Done,
            pre_pub.reqs@[r].n == 0,
            pre_pub.reqs@[r].rec@ == r2,
            pre_pub.reqs@[r].group == g,
            pre_pub.reqs@[r].steps@.len() == 0,
            spec_req_empty_cells(pre_pub.reqs@[r], old_m.decls@.len() as int, old_m.num_indices as int),
            forall|i: int, j: int| 0 <= i < to_publish.len() && 0 <= j < to_free.len() ==>
                to_publish[i].0 != to_free[j],
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let (b, key) = #[trigger] to_publish[i];
                &&& (b as int) < old_m.blocks@.len()
                &&& post_pub.blocks@[b as int].state == BlockState::Shared
                &&& post_pub.blocks@[b as int].group == Some(g)
                &&& post_pub.blocks@[b as int].key.is_some()
                &&& post_pub.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
                &&& post_pub.blocks@[b as int].val@ == pre_pub.blocks@[b as int].val@
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b) ==>
                post_pub.blocks@[b] == pre_pub.blocks@[b],
            forall|i: int| 0 <= i < to_free.len() ==>
                spec_block_free(post_free.blocks@[to_free[i] as int], old_m.block_size as nat),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b) ==>
                post_free.blocks@[b] == post_pub.blocks@[b],
        ensures
            Self::spec_commit_finish_done_frame(old_m, post_free, r, g, r2, to_free, to_publish),
    {
        reveal(Contexts::spec_commit_finish_done_frame);
        assert forall|i: int| 0 <= i < to_publish.len() implies {
            let (b, key) = #[trigger] to_publish[i];
            &&& post_free.blocks@[b as int].state == BlockState::Shared
            &&& post_free.blocks@[b as int].group == Some(g)
            &&& post_free.blocks@[b as int].key.is_some()
            &&& post_free.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& post_free.blocks@[b as int].val@ == old_m.blocks@[b as int].val@
        } by {
            let b = to_publish[i].0 as int;
            assert(forall|j: int| 0 <= j < to_free.len() ==> to_free[j] as int != b);
            assert(post_free.blocks@[b] == post_pub.blocks@[b]);
        };
    }

    fn commit_finish_done(
        &mut self,
        r: usize,
        g: usize,
        r2: Vec<Token>,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            g == old(self).reqs@[r as int].group,
            r2@.len() >= old(self).max_len as int,
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state == BlockState::Private
                &&& old(self).spec_holds(r as int, b)
            },
            forall|i: int, j: int|
                0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                    to_free@[i] != to_free@[j],
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                &&& (b as int) < old(self).blocks@.len()
                &&& old(self).blocks@[b as int].state == BlockState::Private
                &&& old(self).blocks@[b as int].group == Some(g)
                &&& old(self).valid_key(key.spec_view())
                &&& old(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), old(self).block_size as nat)
                &&& old(self).spec_holds(r as int, b as int)
            },
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                    to_publish@[i].0 != to_publish@[j].0,
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                    to_publish@[i].0 != to_free@[j],
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            Self::spec_commit_finish_done_frame(*old(self), *final(self), r as int, g, r2@, to_free@, to_publish@),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Done,
            final(self).reqs@[r as int].n == 0,
            final(self).reqs@[r as int].rec@ == r2@,
            final(self).reqs@[r as int].steps@.len() == 0,
            forall|r2_idx: int| 0 <= r2_idx < old(self).reqs@.len() && r2_idx != r as int ==>
                final(self).reqs@[r2_idx] == old(self).reqs@[r2_idx],
    {
        let ghost r2_spec = r2@;
        self.commit_install_done(r, r2, to_free, to_publish);
        let ghost pre_pub = *self;
        self.commit_publish_list(g, to_publish);
        let ghost post_pub = *self;
        proof {
            assert forall|i: int| 0 <= i < to_free@.len() implies {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state != BlockState::Free
                &&& forall|rr: int| 0 <= rr < self.reqs@.len() ==> !self.spec_holds(rr, b)
            } by {
                let b = to_free@[i] as int;
                assert(forall|j: int| 0 <= j < to_publish@.len() ==> to_publish@[j].0 as int != b);
                assert(self.blocks@[b] == pre_pub.blocks@[b]);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() implies !self.spec_holds(rr, b) by {
                    assert(!pre_pub.spec_holds(rr, b));
                    assert(self.spec_holds(rr, b) == pre_pub.spec_holds(rr, b));
                };
            };
        }
        self.free_unheld_list(to_free);
        proof {
            Self::lemma_commit_finish_done_pack(
                *old(self), pre_pub, post_pub, *self, r as int, g, r2_spec, to_free@, to_publish@,
            );
        }
    }

    #[verifier::opaque]
    spec fn spec_commit_finish_running_frame(
        old_m: Contexts,
        new_m: Contexts,
        r: int,
        g: usize,
        m: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    ) -> bool {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as int;
        let nb = old_m.blocks@.len() as int;
        &&& spec_same_config(old_m, new_m)
        &&& new_m.ver == old_m.ver
        &&& new_m.ever == old_m.ever
        &&& new_m.reqs@.len() == old_m.reqs@.len()
        &&& forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r ==> new_m.reqs@[rr] == old_m.reqs@[rr]
        &&& new_m.reqs@[r].state == RequestState::Running
        &&& new_m.reqs@[r].n as int == m
        &&& new_m.reqs@[r].rec@ == r2
        &&& new_m.reqs@[r].group == g
        &&& new_m.reqs@[r].tab@ == new_tab
        &&& new_m.reqs@[r].live@ == old_m.reqs@[r].live@
        &&& new_m.reqs@[r].steps@ =~= rest
        &&& forall|i: int| 0 <= i < to_free.len() ==>
            spec_block_free(new_m.blocks@[to_free[i] as int], bs as nat)
        &&& forall|i: int| 0 <= i < to_publish.len() ==> {
            let (b, key) = #[trigger] to_publish[i];
            &&& new_m.blocks@[b as int].state == BlockState::Shared
            &&& new_m.blocks@[b as int].group == Some(g)
            &&& new_m.blocks@[b as int].key.is_some()
            &&& new_m.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& new_m.blocks@[b as int].val@ == old_m.blocks@[b as int].val@
        }
        &&& forall|b: int| 0 <= b < nb
            && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b)
            && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b) ==> {
                let ob = old_m.blocks@[b];
                let pb = #[trigger] new_m.blocks@[b];
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && new_tab[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && written <= k * bs + j
                        && k * bs + j < s_top
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
    }

    #[verifier::opaque]
    spec fn spec_commit_pub_free_frame(
        old_m: Contexts,
        new_m: Contexts,
        g: usize,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    ) -> bool {
        let bs = old_m.block_size as nat;
        let nb = old_m.blocks@.len() as int;
        &&& spec_same_config(old_m, new_m)
        &&& new_m.ver == old_m.ver
        &&& new_m.ever == old_m.ever
        &&& new_m.reqs@ == old_m.reqs@
        &&& forall|i: int| 0 <= i < to_free.len() ==>
            spec_block_free(new_m.blocks@[to_free[i] as int], bs)
        &&& forall|i: int| 0 <= i < to_publish.len() ==> {
            let (b, key) = #[trigger] to_publish[i];
            &&& (b as int) < nb
            &&& new_m.blocks@[b as int].state == BlockState::Shared
            &&& new_m.blocks@[b as int].group == Some(g)
            &&& new_m.blocks@[b as int].key.is_some()
            &&& new_m.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& new_m.blocks@[b as int].val@ == old_m.blocks@[b as int].val@
        }
        &&& forall|b: int| 0 <= b < nb
            && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b)
            && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b) ==>
            new_m.blocks@[b] == old_m.blocks@[b]
    }

    proof fn lemma_commit_pub_free_pack(
        old_m: Contexts,
        post_pub: Contexts,
        post_free: Contexts,
        g: usize,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            spec_same_config(old_m, post_pub),
            spec_same_config(old_m, post_free),
            post_pub.ver == old_m.ver && post_free.ver == old_m.ver,
            post_pub.ever == old_m.ever && post_free.ever == old_m.ever,
            post_pub.reqs@ == old_m.reqs@ && post_free.reqs@ == post_pub.reqs@,
            forall|i: int, j: int| 0 <= i < to_publish.len() && 0 <= j < to_free.len() ==>
                to_publish[i].0 != to_free[j],
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let (b, key) = #[trigger] to_publish[i];
                &&& (b as int) < old_m.blocks@.len()
                &&& post_pub.blocks@[b as int].state == BlockState::Shared
                &&& post_pub.blocks@[b as int].group == Some(g)
                &&& post_pub.blocks@[b as int].key.is_some()
                &&& post_pub.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
                &&& post_pub.blocks@[b as int].val@ == old_m.blocks@[b as int].val@
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b) ==>
                post_pub.blocks@[b] == old_m.blocks@[b],
            forall|i: int| 0 <= i < to_free.len() ==>
                spec_block_free(post_free.blocks@[to_free[i] as int], old_m.block_size as nat),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b) ==>
                post_free.blocks@[b] == post_pub.blocks@[b],
        ensures
            Self::spec_commit_pub_free_frame(old_m, post_free, g, to_free, to_publish),
    {
        reveal(Contexts::spec_commit_pub_free_frame);
        assert forall|i: int| 0 <= i < to_publish.len() implies {
            let (b, key) = #[trigger] to_publish[i];
            &&& (b as int) < old_m.blocks@.len()
            &&& post_free.blocks@[b as int].state == BlockState::Shared
            &&& post_free.blocks@[b as int].group == Some(g)
            &&& post_free.blocks@[b as int].key.is_some()
            &&& post_free.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& post_free.blocks@[b as int].val@ == old_m.blocks@[b as int].val@
        } by {
            let b = to_publish[i].0 as int;
            assert(forall|j: int| 0 <= j < to_free.len() ==> to_free[j] as int != b);
            assert(post_free.blocks@[b] == post_pub.blocks@[b]);
        };
    }

    fn commit_publish_and_free(
        &mut self,
        g: usize,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old(self).wf(),
            (g as int) < old(self).caps@.len(),
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state != BlockState::Free
                &&& forall|rr: int| 0 <= rr < old(self).reqs@.len() ==> !old(self).spec_holds(rr, b)
            },
            forall|i: int, j: int|
                0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                    to_free@[i] != to_free@[j],
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                &&& (b as int) < old(self).blocks@.len()
                &&& old(self).blocks@[b as int].state == BlockState::Private
                &&& old(self).blocks@[b as int].group == Some(g)
                &&& old(self).valid_key(key.spec_view())
                &&& old(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), old(self).block_size as nat)
                &&& forall|rr: int| 0 <= rr < old(self).reqs@.len() ==> !old(self).spec_holds_live(rr, b as int)
                &&& forall|rr: int, c: int, k: int|
                    0 <= rr < old(self).reqs@.len()
                    && 0 <= c < old(self).decls@.len()
                    && 0 <= k < old(self).num_indices as int
                    && old(self).reqs@[rr].tab@[c]@[k] == Some(b) ==> {
                        &&& old(self).decls@[c].kind == Kind::Append
                        &&& (k + 1) * (old(self).block_size as int) <= old(self).reqs@[rr].n as int
                    }
            },
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                    to_publish@[i].0 != to_publish@[j].0,
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                    to_publish@[i].0 != to_free@[j],
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).reqs@ == old(self).reqs@,
            Self::spec_commit_pub_free_frame(*old(self), *final(self), g, to_free@, to_publish@),
    {
        self.commit_publish_list(g, to_publish);
        let ghost post_pub = *self;
        proof {
            assert forall|i: int| 0 <= i < to_free@.len() implies {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state != BlockState::Free
                &&& forall|rr: int| 0 <= rr < self.reqs@.len() ==> !self.spec_holds(rr, b)
            } by {
                let b = to_free@[i] as int;
                assert(forall|j: int| 0 <= j < to_publish@.len() ==> to_publish@[j].0 as int != b);
                assert(self.blocks@[b] == old(self).blocks@[b]);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() implies !self.spec_holds(rr, b) by {
                    assert(!old(self).spec_holds(rr, b));
                    assert(self.spec_holds(rr, b) == old(self).spec_holds(rr, b));
                };
            };
        }
        self.free_unheld_list(to_free);
        proof {
            Self::lemma_commit_pub_free_pack(*old(self), post_pub, *self, g, to_free@, to_publish@);
        }
    }

    #[verifier::opaque]
    spec fn spec_commit_pub_free_clear_frame(
        pre_pub: Contexts,
        post_clear: Contexts,
        r: int,
        g: usize,
        lo: int,
        hi: int,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    ) -> bool {
        let nc = pre_pub.decls@.len() as int;
        let ni = pre_pub.num_indices as int;
        let bs = pre_pub.block_size as int;
        let nb = pre_pub.blocks@.len() as int;
        &&& spec_same_config(pre_pub, post_clear)
        &&& post_clear.ver == pre_pub.ver
        &&& post_clear.ever == pre_pub.ever
        &&& post_clear.reqs@ == pre_pub.reqs@
        &&& forall|i: int| 0 <= i < to_free.len() ==>
            spec_block_free(post_clear.blocks@[to_free[i] as int], bs as nat)
        &&& forall|i: int| 0 <= i < to_publish.len() ==> {
            let (b, key) = #[trigger] to_publish[i];
            &&& (b as int) < nb
            &&& post_clear.blocks@[b as int].state == BlockState::Shared
            &&& post_clear.blocks@[b as int].group == Some(g)
            &&& post_clear.blocks@[b as int].key.is_some()
            &&& post_clear.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& post_clear.blocks@[b as int].val@ == pre_pub.blocks@[b as int].val@
        }
        &&& forall|b: int| 0 <= b < nb
            && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b)
            && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b) ==> {
                let ob = pre_pub.blocks@[b];
                let pb = #[trigger] post_clear.blocks@[b];
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|c: int, k: int|
                        0 <= c < nc && pre_pub.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && pre_pub.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && lo <= k * bs + j
                        && k * bs + j < hi
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
    }

    proof fn lemma_commit_pub_free_clear_pack(
        pre_pub: Contexts,
        post_free: Contexts,
        post_clear: Contexts,
        r: int,
        g: usize,
        lo: int,
        hi: int,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            0 <= r < pre_pub.reqs@.len(),
            pre_pub.block_size >= 1,
            spec_same_config(pre_pub, post_free),
            spec_same_config(pre_pub, post_clear),
            post_free.ver == pre_pub.ver && post_clear.ver == pre_pub.ver,
            post_free.ever == pre_pub.ever && post_clear.ever == pre_pub.ever,
            post_free.reqs@ == pre_pub.reqs@ && post_clear.reqs@ == post_free.reqs@,
            forall|b: int| 0 <= b < pre_pub.blocks@.len() ==>
                pre_pub.blocks@[b].val@.len() == pre_pub.block_size as int,
            Self::spec_commit_pub_free_frame(pre_pub, post_free, g, to_free, to_publish),
            Self::spec_tail_clear_prefix(post_free, post_clear, r, lo, hi, pre_pub.decls@.len() as int, 0),
            forall|i: int| 0 <= i < to_free.len() ==> (to_free[i] as int) < pre_pub.blocks@.len(),
            forall|i: int| 0 <= i < to_publish.len() ==> (to_publish[i].0 as int) < pre_pub.blocks@.len(),
        ensures
            Self::spec_commit_pub_free_clear_frame(pre_pub, post_clear, r, g, lo, hi, to_free, to_publish),
    {
        reveal(Contexts::spec_commit_pub_free_frame);
        reveal(Contexts::spec_tail_clear_prefix);
        reveal(Contexts::spec_commit_pub_free_clear_frame);
        let nc = pre_pub.decls@.len() as int;
        let ni = pre_pub.num_indices as int;
        let bs = pre_pub.block_size as int;
        let nb = pre_pub.blocks@.len() as int;
        assert forall|i: int| 0 <= i < to_free.len() implies
            spec_block_free(post_clear.blocks@[to_free[i] as int], bs as nat)
        by {
            let b = to_free[i] as int;
            assert(spec_block_free(post_free.blocks@[b], bs as nat));
            assert(post_clear.blocks@[b].state == BlockState::Free);
            assert(post_clear.blocks@[b].group.is_none());
            assert(post_clear.blocks@[b].key.is_none());
            assert(post_clear.blocks@[b].val@ =~= blank_val(bs as nat));
        };
        assert forall|i: int| 0 <= i < to_publish.len() implies {
            let (b, key) = #[trigger] to_publish[i];
            &&& (b as int) < nb
            &&& post_clear.blocks@[b as int].state == BlockState::Shared
            &&& post_clear.blocks@[b as int].group == Some(g)
            &&& post_clear.blocks@[b as int].key.is_some()
            &&& post_clear.blocks@[b as int].key.unwrap().spec_view() == key.spec_view()
            &&& post_clear.blocks@[b as int].val@ == pre_pub.blocks@[b as int].val@
        } by {
            let b = to_publish[i].0 as int;
            assert(post_free.blocks@[b].val@.len() == bs);
            assert(post_clear.blocks@[b].val@ =~= post_free.blocks@[b].val@);
        };
        assert forall|b: int| 0 <= b < nb
            && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b)
            && (forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b)
        implies {
            let ob = pre_pub.blocks@[b];
            let pb = #[trigger] post_clear.blocks@[b];
            &&& pb.state == ob.state
            &&& pb.group == ob.group
            &&& pb.key == ob.key
            &&& pb.val@.len() == bs
            &&& forall|j: int| 0 <= j < bs ==> {
                if exists|c: int, k: int|
                    0 <= c < nc && pre_pub.decls@[c].kind == Kind::Append
                    && 0 <= k < ni
                    && pre_pub.reqs@[r].tab@[c]@[k] == Some(b as usize)
                    && ob.state == BlockState::Private
                    && lo <= k * bs + j
                    && k * bs + j < hi
                {
                    pb.val@[j].is_none()
                } else {
                    pb.val@[j] == ob.val@[j]
                }
            }
        } by {
            assert(post_free.blocks@[b] == pre_pub.blocks@[b]);
        };
    }

    fn commit_finish_running_tail(
        &mut self,
        r: usize,
        g: usize,
        written: usize,
        s_top: usize,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            (g as int) < old(self).caps@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (written as int) >= spec_dev_n(old(self).reqs@[r as int]),
            Self::spec_commit_tail_ready(*old(self), r as int, g, to_free@, to_publish@),
            forall|i: int, j: int|
                0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                    to_free@[i] != to_free@[j],
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                    to_publish@[i].0 != to_publish@[j].0,
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                    to_publish@[i].0 != to_free@[j],
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).reqs@ == old(self).reqs@,
            Self::spec_commit_pub_free_clear_frame(
                *old(self), *final(self), r as int, g, written as int, s_top as int, to_free@, to_publish@,
            ),
    {
        proof {
            reveal(Contexts::spec_commit_tail_ready);
        }
        self.commit_publish_and_free(g, to_free, to_publish);
        let ghost post_free = *self;
        self.commit_clear_tails(r, written, s_top);
        proof {
            Self::lemma_commit_pub_free_clear_pack(
                *old(self), post_free, *self, r as int, g, written as int, s_top as int, to_free@, to_publish@,
            );
        }
    }

    proof fn lemma_commit_finish_running_pack(
        old_m: Contexts,
        pre_pub: Contexts,
        post_clear: Contexts,
        r: int,
        g: usize,
        m: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            old_m.block_size >= 1,
            spec_same_config(old_m, pre_pub),
            spec_same_config(old_m, post_clear),
            pre_pub.ver == old_m.ver && post_clear.ver == old_m.ver,
            pre_pub.ever == old_m.ever && post_clear.ever == old_m.ever,
            pre_pub.blocks@ == old_m.blocks@,
            post_clear.reqs@ == pre_pub.reqs@,
            pre_pub.reqs@.len() == old_m.reqs@.len(),
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r ==> pre_pub.reqs@[rr] == old_m.reqs@[rr],
            pre_pub.reqs@[r].state == RequestState::Running,
            pre_pub.reqs@[r].n as int == m,
            pre_pub.reqs@[r].rec@ == r2,
            pre_pub.reqs@[r].group == g,
            pre_pub.reqs@[r].tab@ == new_tab,
            pre_pub.reqs@[r].live@ == old_m.reqs@[r].live@,
            pre_pub.reqs@[r].steps@ =~= rest,
            Self::spec_commit_pub_free_clear_frame(pre_pub, post_clear, r, g, written, s_top, to_free, to_publish),
        ensures
            Self::spec_commit_finish_running_frame(
                old_m, post_clear, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
    {
        reveal(Contexts::spec_commit_pub_free_clear_frame);
        reveal(Contexts::spec_commit_finish_running_frame);
    }

    fn commit_finish_running_step2(
        &mut self,
        old_m: Ghost<Contexts>,
        r: usize,
        g: usize,
        m: usize,
        written: usize,
        s_top: usize,
        r2_spec: Ghost<Seq<Token>>,
        rest_spec: Ghost<Seq<Step>>,
        new_tab_spec: Ghost<Seq<Vec<Option<usize>>>>,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old_m@.wf(),
            old(self).wf(),
            (r as int) < old_m@.reqs@.len(),
            old_m@.reqs@[r as int].state == RequestState::Running,
            g == old_m@.reqs@[r as int].group,
            spec_same_config(old_m@, *old(self)),
            old(self).ver == old_m@.ver,
            old(self).ever == old_m@.ever,
            old(self).blocks@ == old_m@.blocks@,
            old(self).reqs@.len() == old_m@.reqs@.len(),
            forall|rr: int| 0 <= rr < old_m@.reqs@.len() && rr != r as int ==>
                old(self).reqs@[rr] == old_m@.reqs@[rr],
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].n == m,
            old(self).reqs@[r as int].rec@ == r2_spec@,
            old(self).reqs@[r as int].group == g,
            old(self).reqs@[r as int].tab@ == new_tab_spec@,
            old(self).reqs@[r as int].live@ == old_m@.reqs@[r as int].live@,
            old(self).reqs@[r as int].steps@ =~= rest_spec@,
            (written as int) >= spec_dev_n(old(self).reqs@[r as int]),
            Self::spec_commit_tail_ready(*old(self), r as int, g, to_free@, to_publish@),
            forall|i: int, j: int|
                0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                    to_free@[i] != to_free@[j],
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                    to_publish@[i].0 != to_publish@[j].0,
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                    to_publish@[i].0 != to_free@[j],
        ensures
            final(self).wf(),
            spec_same_config(old_m@, *final(self)),
            Self::spec_commit_finish_running_frame(
                old_m@, *final(self), r as int, g, m as int, r2_spec@, rest_spec@,
                written as int, s_top as int, new_tab_spec@, to_free@, to_publish@,
            ),
            final(self).reqs@.len() == old_m@.reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].n == m,
            final(self).reqs@[r as int].rec@ == r2_spec@,
            final(self).reqs@[r as int].steps@ =~= rest_spec@,
            forall|r2_idx: int| 0 <= r2_idx < old_m@.reqs@.len() && r2_idx != r as int ==>
                final(self).reqs@[r2_idx] == old_m@.reqs@[r2_idx],
    {
        self.commit_finish_running_tail(r, g, written, s_top, to_free, to_publish);
        proof {
            Self::lemma_commit_finish_running_pack(
                old_m@, *old(self), *self,
                r as int, g, m as int, r2_spec@, rest_spec@,
                written as int, s_top as int, new_tab_spec@, to_free@, to_publish@,
            );
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(20)]
    fn commit_finish_running(
        &mut self,
        r: usize,
        g: usize,
        m: usize,
        reserved: usize,
        written: usize,
        s_top: usize,
        r2: Vec<Token>,
        boundary: usize,
        take_snaps: &Vec<bool>,
        snap_blocks: &Vec<Option<usize>>,
        new_tab: Vec<Vec<Option<usize>>>,
        to_free: &Vec<usize>,
        to_publish: &Vec<(usize, BlockKey)>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            g == old(self).reqs@[r as int].group,
            old(self).reqs@[r as int].steps@.len() >= 1,
            old(self).reqs@[r as int].steps@[0].forwarded,
            m == old(self).reqs@[r as int].steps@[0].committed_pos,
            s_top == old(self).reqs@[r as int].steps@[0].top,
            r2@ == old(self).reqs@[r as int].steps@[0].out@,
            (reserved as int) == (m as int) + (spec_sum_bounds(
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
            ) as int),
            (written as int) >= spec_dev_n(old(self).reqs@[r as int]),
            (m as int) < r2@.len() < old(self).max_len as int,
            take_snaps@.len() == old(self).decls@.len(),
            snap_blocks@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==> match #[trigger] snap_blocks@[c] {
                Some(b) => {
                    &&& take_snaps@[c]
                    &&& old(self).decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[b as int].state == BlockState::Shared
                    &&& old(self).blocks@[b as int].group == Some(g)
                }
                None => !take_snaps@[c],
            },
            new_tab@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==>
                (#[trigger] new_tab@[c])@.len() == old(self).num_indices as int,
            forall|c: int, k: int|
                0 <= c < old(self).decls@.len()
                && old(self).decls@[c].kind == Kind::Append
                && 0 <= k < old(self).num_indices as int ==>
                old(self).commit_append_cell_post(r as int, c, k, m as int, reserved as int, r2@, #[trigger] new_tab@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < old(self).decls@.len()
                && old(self).decls@[c].kind == Kind::Overwrite
                && 0 <= k < old(self).num_indices as int ==>
                (#[trigger] new_tab@[c]@[k]) == (
                    if take_snaps@[c] && (k + 1) * (old(self).block_size as int) == boundary as int {
                        snap_blocks@[c]
                    } else {
                        old(self).reqs@[r as int].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state == BlockState::Private
                &&& old(self).spec_holds(r as int, b)
                &&& !old(self).spec_holds_live(r as int, b)
                &&& forall|cc: int, kk: int|
                    0 <= cc < old(self).decls@.len() && 0 <= kk < old(self).num_indices as int ==>
                        new_tab@[cc]@[kk] != Some(b as usize)
            },
            forall|i: int, j: int|
                0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                    to_free@[i] != to_free@[j],
            forall|i: int| 0 <= i < to_publish@.len() ==> {
                let (b, key) = #[trigger] to_publish@[i];
                Self::spec_commit_pub_item_pre(*old(self), r as int, g, m as int, b, key)
            },
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_publish@.len() && i != j ==>
                    to_publish@[i].0 != to_publish@[j].0,
            forall|i: int, j: int|
                0 <= i < to_publish@.len() && 0 <= j < to_free@.len() ==>
                    to_publish@[i].0 != to_free@[j],
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            Self::spec_commit_finish_running_frame(
                *old(self), *final(self), r as int, g, m as int, r2@,
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
                written as int, s_top as int, new_tab@, to_free@, to_publish@,
            ),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].n == m,
            final(self).reqs@[r as int].rec@ == r2@,
            final(self).reqs@[r as int].steps@ =~= old(self).reqs@[r as int].steps@.subrange(
                1, old(self).reqs@[r as int].steps@.len() as int,
            ),
            forall|r2_idx: int| 0 <= r2_idx < old(self).reqs@.len() && r2_idx != r as int ==>
                final(self).reqs@[r2_idx] == old(self).reqs@[r2_idx],
    {
        let ghost old_m = *self;
        let ghost r2_spec = r2@;
        let ghost rest_spec = old_m.reqs@[r as int].steps@.subrange(
            1, old_m.reqs@[r as int].steps@.len() as int,
        );
        let ghost new_tab_spec = new_tab@;
        self.commit_install_running(
            r, m, reserved, r2, boundary, take_snaps, snap_blocks, new_tab, to_free, to_publish,
        );
        self.commit_finish_running_step2(
            Ghost(old_m), r, g, m, written, s_top, Ghost(r2_spec), Ghost(rest_spec),
            Ghost(new_tab_spec), to_free, to_publish,
        );
    }

    fn build_snap_mask(&self, boundary: usize, snapshots: &Vec<usize>) -> (res: Option<Vec<bool>>)
        requires
            self.wf(),
        ensures
            match res {
                None => true,
                Some(mask) => {
                    &&& mask@.len() == self.decls@.len()
                    &&& forall|cc: int| 0 <= cc < self.decls@.len() && mask@[cc] ==>
                        self.decls@[cc].kind == Kind::Overwrite && boundary > 0
                }
            },
    {
        if !snapshots.is_empty() && boundary == 0 {
            return None;
        }
        let nc = self.decls.len();
        let mut mask: Vec<bool> = Vec::new();
        let mut c: usize = 0;
        while c < nc
            invariant
                0 <= c <= nc,
                nc == self.decls@.len(),
                mask@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> !mask@[cc],
            decreases nc - c,
        {
            mask.push(false);
            c = c + 1;
        }
        let sn = snapshots.len();
        let mut i: usize = 0;
        while i < sn
            invariant
                0 <= i <= sn,
                sn == snapshots@.len(),
                nc == self.decls@.len(),
                mask@.len() == nc as int,
                sn > 0 ==> boundary > 0,
                forall|cc: int| 0 <= cc < nc as int && mask@[cc] ==>
                    self.decls@[cc].kind == Kind::Overwrite && boundary > 0,
            decreases sn - i,
        {
            let ctx = snapshots[i];
            if ctx >= nc || !matches!(self.decls[ctx].kind, Kind::Overwrite) {
                return None;
            }
            mask.set(ctx, true);
            i = i + 1;
        }
        Some(mask)
    }

    proof fn lemma_commit_snaps_frame_ever_eq(
        old_m: Contexts,
        post_ever: Contexts,
        mid_snaps: Contexts,
        g: usize,
        inp: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
    )
        requires
            post_ever.blocks@ == old_m.blocks@,
            post_ever.decls@ == old_m.decls@,
            post_ever.ver == old_m.ver,
            post_ever.block_size == old_m.block_size,
            Self::spec_commit_snaps_frame(post_ever, mid_snaps, g, inp, boundary, take_snaps),
        ensures
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, inp, boundary, take_snaps),
    {
        reveal(Contexts::spec_commit_snaps_frame);
        assert forall|k: SpecKey| old_m.has_shared_key(g, k) == post_ever.has_shared_key(g, k) by {
            if old_m.has_shared_key(g, k) {
                let sb = choose|sb: int| 0 <= sb < old_m.blocks@.len()
                    && old_m.blocks@[sb].state == BlockState::Shared
                    && old_m.blocks@[sb].group == Some(g)
                    && old_m.blocks@[sb].key.is_some()
                    && old_m.blocks@[sb].key.unwrap().spec_view() == k;
                assert(post_ever.blocks@[sb] == old_m.blocks@[sb]);
            }
            if post_ever.has_shared_key(g, k) {
                let sb = choose|sb: int| 0 <= sb < post_ever.blocks@.len()
                    && post_ever.blocks@[sb].state == BlockState::Shared
                    && post_ever.blocks@[sb].group == Some(g)
                    && post_ever.blocks@[sb].key.is_some()
                    && post_ever.blocks@[sb].key.unwrap().spec_view() == k;
                assert(old_m.blocks@[sb] == post_ever.blocks@[sb]);
            }
        };
    }

    proof fn lemma_commit_snaps_preserves_append_keys(
        old_m: Contexts,
        mid_snaps: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            spec_same_config(old_m, mid_snaps),
            mid_snaps.ver == old_m.ver,
            mid_snaps.reqs@ == old_m.reqs@,
            g == old_m.reqs@[r].group,
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, r2, boundary, take_snaps),
        ensures
            forall|b: int| 0 <= b < old_m.blocks@.len() ==> (
                (mid_snaps.blocks@[b].state == BlockState::Private
                    <==> old_m.blocks@[b].state == BlockState::Private)
                && (old_m.blocks@[b].state == BlockState::Private ==>
                    mid_snaps.blocks@[b] == old_m.blocks@[b])
            ),
            forall|kv: SpecKey| kv.form != KeyForm::Snapshot ==> (
                mid_snaps.has_shared_key(g, kv) == old_m.has_shared_key(g, kv)
            ),
            forall|sb: usize, kv: SpecKey| kv.form != KeyForm::Snapshot ==> (
                spec_shared_matches(mid_snaps, g, sb, kv) == spec_shared_matches(old_m, g, sb, kv)
            ),
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                        == spec_commit_dropped(old_m, r, c, k, m, reserved)
                    && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
    {
        reveal(Contexts::spec_commit_snaps_frame);
        let nb = old_m.blocks@.len() as int;
        assert(old_m.spec_blocks() == old_m.blocks@);
        assert(mid_snaps.spec_blocks() == mid_snaps.blocks@);
        assert(old_m.spec_reqs() == old_m.reqs@);
        assert(mid_snaps.spec_reqs() == mid_snaps.reqs@);
        assert(old_m.spec_decls() == old_m.decls@);
        assert(mid_snaps.spec_decls() == mid_snaps.decls@);

        assert forall|b: int| 0 <= b < nb implies (
            (mid_snaps.blocks@[b].state == BlockState::Private
                <==> old_m.blocks@[b].state == BlockState::Private)
            && (old_m.blocks@[b].state == BlockState::Private ==>
                mid_snaps.blocks@[b] == old_m.blocks@[b])
        ) by {
            if old_m.blocks@[b].state != BlockState::Free {
                assert(mid_snaps.blocks@[b] == old_m.blocks@[b]);
            } else if mid_snaps.blocks@[b] != old_m.blocks@[b] {
                assert(mid_snaps.blocks@[b].state == BlockState::Shared);
            }
        };

        assert forall|sb: usize, kv: SpecKey| kv.form != KeyForm::Snapshot implies (
            spec_shared_matches(mid_snaps, g, sb, kv) == spec_shared_matches(old_m, g, sb, kv)
        ) by {
            if (sb as int) < nb {
                if old_m.blocks@[sb as int].state != BlockState::Free {
                    assert(mid_snaps.blocks@[sb as int] == old_m.blocks@[sb as int]);
                } else if mid_snaps.blocks@[sb as int] != old_m.blocks@[sb as int] {
                    let c = choose|c: int|
                        0 <= c < old_m.decls@.len()
                        && take_snaps[c]
                        && !old_m.has_shared_key(g, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary))
                        && mid_snaps.blocks@[sb as int].state == BlockState::Shared
                        && mid_snaps.blocks@[sb as int].group == Some(g)
                        && mid_snaps.blocks@[sb as int].key.is_some()
                        && mid_snaps.blocks@[sb as int].key.unwrap().spec_view()
                            == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                        && mid_snaps.blocks@[sb as int].val@
                            =~= key_content(snap_key_spec(old_m.ver as nat, c as nat, r2, boundary), old_m.block_size as nat);
                    assert(mid_snaps.blocks@[sb as int].key.unwrap().spec_view().form == KeyForm::Snapshot);
                    assert(mid_snaps.blocks@[sb as int].key.unwrap().spec_view() != kv);
                }
            }
        };

        assert forall|kv: SpecKey| kv.form != KeyForm::Snapshot implies (
            mid_snaps.has_shared_key(g, kv) == old_m.has_shared_key(g, kv)
        ) by {
            if old_m.has_shared_key(g, kv) {
                let sb = choose|sb: int| 0 <= sb < nb
                    && old_m.blocks@[sb].state == BlockState::Shared
                    && old_m.blocks@[sb].group == Some(g)
                    && old_m.blocks@[sb].key.is_some()
                    && old_m.blocks@[sb].key.unwrap().spec_view() == kv;
                assert(mid_snaps.blocks@[sb] == old_m.blocks@[sb]);
                assert(mid_snaps.has_shared_key(g, kv));
            }
            if mid_snaps.has_shared_key(g, kv) {
                let sb = choose|sb: int| 0 <= sb < nb
                    && mid_snaps.blocks@[sb].state == BlockState::Shared
                    && mid_snaps.blocks@[sb].group == Some(g)
                    && mid_snaps.blocks@[sb].key.is_some()
                    && mid_snaps.blocks@[sb].key.unwrap().spec_view() == kv;
                if old_m.blocks@[sb].state != BlockState::Free {
                    assert(mid_snaps.blocks@[sb] == old_m.blocks@[sb]);
                    assert(old_m.has_shared_key(g, kv));
                } else {
                    assert(mid_snaps.blocks@[sb] != old_m.blocks@[sb]);
                    let c = choose|c: int|
                        0 <= c < old_m.decls@.len()
                        && take_snaps[c]
                        && !old_m.has_shared_key(g, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary))
                        && mid_snaps.blocks@[sb].state == BlockState::Shared
                        && mid_snaps.blocks@[sb].group == Some(g)
                        && mid_snaps.blocks@[sb].key.is_some()
                        && mid_snaps.blocks@[sb].key.unwrap().spec_view()
                            == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                        && mid_snaps.blocks@[sb].val@
                            =~= key_content(snap_key_spec(old_m.ver as nat, c as nat, r2, boundary), old_m.block_size as nat);
                    assert(mid_snaps.blocks@[sb].key.unwrap().spec_view().form == KeyForm::Snapshot);
                    assert(false);
                }
            }
        };

        assert forall|c: int, k: int|
            0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
        implies (
            spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                == spec_commit_dropped(old_m, r, c, k, m, reserved)
            && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
            && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
        ) by {
            let kv = block_key_spec(
                old_m.ver as nat,
                c as nat,
                old_m.decls@[c].by_content,
                r2,
                k,
                old_m.block_size as int,
            );
            assert(kv.form != KeyForm::Snapshot);
            assert(mid_snaps.has_shared_key(g, kv) == old_m.has_shared_key(g, kv));
        };
    }

    proof fn lemma_commit_priv_facts(old_m: Contexts, mid_snaps: Contexts, r: int)
        requires
            old_m.wf(),
            mid_snaps.wf(),
            0 <= r < old_m.reqs@.len(),
            mid_snaps.reqs@ == old_m.reqs@,
            mid_snaps.decls@ == old_m.decls@,
            mid_snaps.num_indices == old_m.num_indices,
        ensures
            old_m.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] old_m.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some() ==>
                (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() ==>
                old_m.blocks@[b].val@.len() == old_m.block_size as int,
            forall|b: int| 0 <= b < mid_snaps.blocks@.len() && mid_snaps.spec_holds_live(r, b) ==>
                mid_snaps.blocks@[b].state == BlockState::Private,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some()
                && (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c]@[k].unwrap() as int].state == BlockState::Private ==>
                old_m.decls@[c].kind == Kind::Append,
            forall|c: int|
                0 <= c < old_m.decls@.len() && (#[trigger] old_m.reqs@[r].live@[c]).is_some() ==>
                old_m.decls@[c].kind == Kind::Overwrite,
            forall|c1: int, k1: int, c2: int, k2: int|
                0 <= c1 < old_m.decls@.len() && 0 <= k1 < old_m.num_indices as int
                && 0 <= c2 < old_m.decls@.len() && 0 <= k2 < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c1]@[k1]).is_some()
                && (#[trigger] old_m.reqs@[r].tab@[c2]@[k2]) == old_m.reqs@[r].tab@[c1]@[k1]
                && (old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int].state == BlockState::Private ==>
                c1 == c2 && k1 == k2,
    {
        reveal(Contexts::priv_unique);
        assert forall|c: int, k: int|
            0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
            && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some()
        implies (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len() by {
            old_m.lemma_tab_entry_valid(r, c, k);
        };
        assert forall|b: int| 0 <= b < mid_snaps.blocks@.len() && mid_snaps.spec_holds_live(r, b) implies
            mid_snaps.blocks@[b].state == BlockState::Private
        by {
            let c = choose|c: int| 0 <= c < mid_snaps.decls@.len()
                && mid_snaps.reqs@[r].live@[c] == Some(b as usize);
            assert(mid_snaps.reqs@[r].live@[c] == Some(b as usize));
        };
        assert forall|c1: int, k1: int, c2: int, k2: int|
            0 <= c1 < old_m.decls@.len() && 0 <= k1 < old_m.num_indices as int
            && 0 <= c2 < old_m.decls@.len() && 0 <= k2 < old_m.num_indices as int
            && (#[trigger] old_m.reqs@[r].tab@[c1]@[k1]).is_some()
            && (#[trigger] old_m.reqs@[r].tab@[c2]@[k2]) == old_m.reqs@[r].tab@[c1]@[k1]
            && (old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int) < old_m.blocks@.len()
            && old_m.blocks@[old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int].state == BlockState::Private
        implies c1 == c2 && k1 == k2 by {
            let b = old_m.reqs@[r].tab@[c1]@[k1].unwrap();
            assert(old_m.reqs@[r].tab@[c1]@[k1] == Some(b));
            assert(old_m.reqs@[r].tab@[c2]@[k2] == Some(b));
        };
    }

    proof fn lemma_commit_alloc_subset(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        boundary: int,
        take_snaps: Seq<bool>,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, r2, boundary, take_snaps),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            forall|i: int| 0 <= i < to_free.len() ==> {
                let b = (#[trigger] to_free[i]) as int;
                0 <= b < mid_snaps.blocks@.len() && mid_snaps.blocks@[b].state == BlockState::Private
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let b = (#[trigger] to_publish[i]).0 as int;
                0 <= b < mid_snaps.blocks@.len() && mid_snaps.blocks@[b].state == BlockState::Private
            },
        ensures
            forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.blocks@[b].state != BlockState::Free ==> (
                mid_snaps.blocks@[b].state != BlockState::Free
                && mid_snaps.blocks@[b].group == old_m.blocks@[b].group
            ),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && old_m.blocks@[b].state == BlockState::Free
                && post.blocks@[b].state != BlockState::Free ==> (
                mid_snaps.blocks@[b].state != BlockState::Free
                && mid_snaps.blocks@[b].group == Some(g)
            ),
    {
        reveal(Contexts::spec_commit_snaps_frame);
        reveal(Contexts::spec_commit_finish_done_frame);
        reveal(Contexts::spec_commit_finish_running_frame);
        let nb = old_m.blocks@.len() as int;
        assert forall|b: int| 0 <= b < nb
            && old_m.blocks@[b].state == BlockState::Free
            && post.blocks@[b].state != BlockState::Free
        implies (
            mid_snaps.blocks@[b].state != BlockState::Free
            && mid_snaps.blocks@[b].group == Some(g)
        ) by {
            if mid_snaps.blocks@[b].state == BlockState::Free {
                assert(forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b);
                assert(forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b);
                assert(post.blocks@[b].state == BlockState::Free);
            } else {
                assert(mid_snaps.blocks@[b] != old_m.blocks@[b]);
            }
        };
    }

    proof fn lemma_commit_block_free(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        boundary: int,
        take_snaps: Seq<bool>,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        b: int,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            old_m.block_size >= 1,
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            old_m.blocks@[b].state == BlockState::Free,
            old_m.blocks@[b].val@.len() == old_m.block_size as int,
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, r2, boundary, take_snaps),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            forall|i: int| 0 <= i < to_free.len() ==> {
                let bb = (#[trigger] to_free[i]) as int;
                0 <= bb < mid_snaps.blocks@.len() && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let bb = (#[trigger] to_publish[i]).0 as int;
                0 <= bb < mid_snaps.blocks@.len() && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            mid_snaps.blocks@[b].state != BlockState::Private,
        ensures
            ({
                let nc = old_m.decls@.len() as int;
                let bs = old_m.block_size as int;
                let ob = old_m.spec_blocks()[b];
                let pb = post.spec_blocks()[b];
                if pb.spec_state() == BlockState::Free {
                    pb == ob
                } else {
                    exists|c: int|
                        0 <= c < nc
                        && take_snaps[c]
                        && !old_m.has_shared_key(
                            g,
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                        )
                        && spec_shared_matches(
                            post,
                            g,
                            b as usize,
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                        )
                        && pb.spec_val() =~= key_content(
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                            bs as nat,
                        )
                }
            }),
    {
        reveal(Contexts::spec_commit_snaps_frame);
        reveal(Contexts::spec_commit_finish_done_frame);
        reveal(Contexts::spec_commit_finish_running_frame);
        let nc = old_m.decls@.len() as int;
        let bs = old_m.block_size as int;
        let ob = old_m.blocks@[b];
        let mb = mid_snaps.blocks@[b];
        let pb = post.blocks@[b];
        assert(old_m.spec_blocks()[b] == ob && post.spec_blocks()[b] == pb);
        assert((b as usize) as int == b);
        assert(forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b);
        assert(forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 as int != b);
        if mb == ob {
            assert(mb.val@.len() == bs);
        } else {
            let c0 = choose|c: int|
                0 <= c < nc
                && take_snaps[c]
                && !old_m.has_shared_key(g, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary))
                && mb.state == BlockState::Shared
                && mb.group == Some(g)
                && mb.key.is_some()
                && mb.key.unwrap().spec_view() == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                && mb.val@ =~= key_content(snap_key_spec(old_m.ver as nat, c as nat, r2, boundary), bs as nat);
            assert(mb.val@.len() == bs);
        }
        if done {
            assert(pb == mb);
        } else {
            assert(pb.state == mb.state && pb.group == mb.group && pb.key == mb.key);
            assert(pb.val@ =~= mb.val@);
            assert(pb.val =~= mb.val);
            assert(pb == mb);
        }
        if pb.state == BlockState::Free {
            if mb != ob {
                assert(mb.state == BlockState::Shared);
                assert(false);
            }
            assert(pb == ob);
        } else {
            assert(mb != ob);
            let c = choose|c: int|
                0 <= c < nc
                && take_snaps[c]
                && !old_m.has_shared_key(g, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary))
                && mb.state == BlockState::Shared
                && mb.group == Some(g)
                && mb.key.is_some()
                && mb.key.unwrap().spec_view() == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                && mb.val@ =~= key_content(snap_key_spec(old_m.ver as nat, c as nat, r2, boundary), bs as nat);
            assert(spec_shared_matches(post, g, b as usize, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)));
            assert(pb.val@ =~= key_content(snap_key_spec(old_m.ver as nat, c as nat, r2, boundary), bs as nat));
        }
    }

    proof fn lemma_commit_block_freed(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        b: int,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.reqs@ == old_m.reqs@,
            Self::spec_commit_plan_lists(
                mid_snaps, r, m, reserved, r2, done, to_free, to_publish,
                mid_snaps.decls@.len() as int, 0,
                if done { mid_snaps.decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            mid_snaps.blocks@[b].state == BlockState::Private <==> old_m.blocks@[b].state == BlockState::Private,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some()
                && (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c]@[k].unwrap() as int].state == BlockState::Private ==>
                old_m.decls@[c].kind == Kind::Append,
            forall|c: int|
                0 <= c < old_m.decls@.len() && (#[trigger] old_m.reqs@[r].live@[c]).is_some() ==>
                old_m.decls@[c].kind == Kind::Overwrite,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                        == spec_commit_dropped(old_m, r, c, k, m, reserved)
                    && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let is_pub = exists|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni
                    && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
                    && spec_commit_full(old_m, r, c, k, m)
                    && !spec_commit_dup(old_m, r, c, k, m, r2);
                let is_freed_append = exists|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni
                    && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
                    && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                        || spec_commit_dup(old_m, r, c, k, m, r2));
                if done {
                    old_m.blocks@[b].state == BlockState::Private && old_m.spec_holds(r, b) && !is_pub
                } else {
                    is_freed_append
                }
            }),
        ensures
            spec_block_free(post.spec_blocks()[b], old_m.block_size as nat),
    {
        reveal(Contexts::spec_commit_plan_complete);
        reveal(Contexts::spec_commit_finish_done_frame);
        reveal(Contexts::spec_commit_finish_running_frame);
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        assert((b as usize) as int == b);
        assert(post.spec_blocks()[b] == post.blocks@[b]);
        if !done {
            let (c, k) = choose|c: int, k: int|
                0 <= c < nc && 0 <= k < ni
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
                && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                    || spec_commit_dup(old_m, r, c, k, m, r2));
            assert(mid_snaps.reqs@[r].tab@[c]@[k] == Some(b as usize));
            let i = choose|i: int| 0 <= i < to_free.len() && to_free[i] == b as usize;
            assert(to_free[i] as int == b);
        } else if old_m.spec_holds_tab(r, b) {
            let (cc, kk) = choose|cc: int, kk: int|
                0 <= cc < nc && 0 <= kk < ni && old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize);
            assert(old_m.reqs@[r].tab@[cc]@[kk].is_some());
            assert(old_m.decls@[cc].kind == Kind::Append);
            assert(!(spec_commit_full(old_m, r, cc, kk, m) && !spec_commit_dup(old_m, r, cc, kk, m, r2)));
            assert(mid_snaps.reqs@[r].tab@[cc]@[kk] == Some(b as usize));
            let i = choose|i: int| 0 <= i < to_free.len() && to_free[i] == b as usize;
            assert(to_free[i] as int == b);
        } else {
            let cc = choose|cc: int| 0 <= cc < nc && old_m.reqs@[r].live@[cc] == Some(b as usize);
            assert(old_m.reqs@[r].live@[cc].is_some());
            assert(old_m.decls@[cc].kind == Kind::Overwrite);
            assert(mid_snaps.reqs@[r].live@[cc] == Some(b as usize));
            let i = choose|i: int| 0 <= i < to_free.len() && to_free[i] == b as usize;
            assert(to_free[i] as int == b);
        }
    }

    proof fn lemma_commit_block_pub(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        b: int,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.reqs@ == old_m.reqs@,
            mid_snaps.blocks@[b] == old_m.blocks@[b],
            Self::spec_commit_plan_lists(
                mid_snaps, r, m, reserved, r2, done, to_free, to_publish,
                mid_snaps.decls@.len() as int, 0,
                if done { mid_snaps.decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            forall|c1: int, k1: int, c2: int, k2: int|
                0 <= c1 < old_m.decls@.len() && 0 <= k1 < old_m.num_indices as int
                && 0 <= c2 < old_m.decls@.len() && 0 <= k2 < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c1]@[k1]).is_some()
                && (#[trigger] old_m.reqs@[r].tab@[c2]@[k2]) == old_m.reqs@[r].tab@[c1]@[k1]
                && (old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int].state == BlockState::Private ==>
                c1 == c2 && k1 == k2,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
            exists|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
                && spec_commit_full(old_m, r, c, k, m)
                && !spec_commit_dup(old_m, r, c, k, m, r2),
        ensures
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let bs = old_m.block_size as int;
                let ob = old_m.spec_blocks()[b];
                let pb = post.spec_blocks()[b];
                &&& pb.spec_state() == BlockState::Shared
                &&& pb.spec_group() == Some(g)
                &&& pb.spec_val() == ob.spec_val()
                &&& forall|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni
                    && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                    && spec_commit_full(old_m, r, c, k, m)
                    && !spec_commit_dup(old_m, r, c, k, m, r2) ==>
                    spec_shared_matches(
                        post,
                        g,
                        b as usize,
                        block_key_spec(
                            old_m.spec_ver() as nat,
                            c as nat,
                            old_m.spec_decls()[c].by_content,
                            r2,
                            k,
                            bs,
                        ),
                    )
            }),
    {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as int;
        assert((b as usize) as int == b);
        assert(old_m.spec_blocks()[b] == old_m.blocks@[b]);
        assert(post.spec_blocks()[b] == post.blocks@[b]);
        assert(old_m.spec_reqs()[r] == old_m.reqs@[r]);
        assert(old_m.spec_decls() == old_m.decls@);
        let (c0, k0) = choose|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
            && spec_commit_full(old_m, r, c, k, m)
            && !spec_commit_dup(old_m, r, c, k, m, r2);
        assert(exists|i: int| 0 <= i < to_publish.len() && to_publish[i].0 == b as usize) by {
            reveal(Contexts::spec_commit_plan_complete);
            assert(mid_snaps.reqs@[r].tab@[c0]@[k0] == Some(b as usize));
        };
        let i = choose|i: int| 0 <= i < to_publish.len() && to_publish[i].0 == b as usize;
        let (b_p, key_p) = to_publish[i];
        assert(b_p == b as usize);
        assert(exists|cc: int, kk: int|
            ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
            && mid_snaps.decls@[cc].kind == Kind::Append
            && mid_snaps.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
            && spec_commit_full(mid_snaps, r, cc, kk, m)
            && !spec_commit_dup(mid_snaps, r, cc, kk, m, r2)
            && key_p.spec_view() == block_key_spec(
                mid_snaps.ver as nat,
                cc as nat,
                mid_snaps.decls@[cc].by_content,
                r2,
                kk,
                bs,
            )) by {
            reveal(Contexts::spec_commit_plan_sound);
            assert(to_publish[i] == (b_p, key_p));
        };
        let (cc, kk) = choose|cc: int, kk: int|
            ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
            && mid_snaps.decls@[cc].kind == Kind::Append
            && mid_snaps.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
            && spec_commit_full(mid_snaps, r, cc, kk, m)
            && !spec_commit_dup(mid_snaps, r, cc, kk, m, r2)
            && key_p.spec_view() == block_key_spec(
                mid_snaps.ver as nat,
                cc as nat,
                mid_snaps.decls@[cc].by_content,
                r2,
                kk,
                bs,
            );
        assert(
            post.blocks@[b].state == BlockState::Shared
            && post.blocks@[b].group == Some(g)
            && post.blocks@[b].val@ == old_m.blocks@[b].val@
            && post.blocks@[b].key.is_some()
            && post.blocks@[b].key.unwrap().spec_view() == key_p.spec_view()
        ) by {
            reveal(Contexts::spec_commit_finish_done_frame);
            reveal(Contexts::spec_commit_finish_running_frame);
            assert(to_publish[i] == (b_p, key_p));
        };
        assert forall|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
            && spec_commit_full(old_m, r, c, k, m)
            && !spec_commit_dup(old_m, r, c, k, m, r2)
        implies spec_shared_matches(
            post,
            g,
            b as usize,
            block_key_spec(old_m.spec_ver() as nat, c as nat, old_m.spec_decls()[c].by_content, r2, k, bs),
        ) by {
            assert(old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize));
            assert(old_m.reqs@[r].tab@[c]@[k] == Some(b as usize));
            assert(c == cc && k == kk);
        };
    }

    proof fn lemma_commit_block_other(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        b: int,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.reqs@ == old_m.reqs@,
            mid_snaps.blocks@[b] == old_m.blocks@[b],
            old_m.blocks@[b].val@.len() == old_m.block_size as int,
            old_m.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] old_m.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some() ==>
                (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len(),
            Self::spec_commit_plan_lists(
                mid_snaps, r, m, reserved, r2, done, to_free, to_publish,
                mid_snaps.decls@.len() as int, 0,
                if done { mid_snaps.decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            !done ==> {
                &&& new_tab.len() == old_m.decls@.len()
                &&& forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == old_m.num_indices as int
                &&& forall|c: int, k: int|
                    0 <= c < old_m.decls@.len()
                    && old_m.decls@[c].kind == Kind::Append
                    && 0 <= k < old_m.num_indices as int ==>
                    mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] new_tab[c]@[k])
            },
            forall|i: int| 0 <= i < to_free.len() ==> {
                let bb = (#[trigger] to_free[i]) as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
                && mid_snaps.spec_holds(r, bb)
            },
            forall|c: int|
                0 <= c < old_m.decls@.len() && (#[trigger] old_m.reqs@[r].live@[c]).is_some() ==>
                old_m.decls@[c].kind == Kind::Overwrite,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                        == spec_commit_dropped(old_m, r, c, k, m, reserved)
                    && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
            !(exists|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
                && spec_commit_full(old_m, r, c, k, m)
                && !spec_commit_dup(old_m, r, c, k, m, r2)),
            !(if done {
                old_m.blocks@[b].state == BlockState::Private && old_m.spec_holds(r, b)
            } else {
                exists|c: int, k: int|
                    0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                    && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
                    && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                        || spec_commit_dup(old_m, r, c, k, m, r2))
            }),
        ensures
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let bs = old_m.block_size as int;
                let ob = old_m.spec_blocks()[b];
                let pb = post.spec_blocks()[b];
                &&& pb.spec_state() == ob.spec_state()
                &&& pb.spec_group() == ob.spec_group()
                &&& pb.spec_key() == ob.spec_key()
                &&& pb.spec_val().len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if !done && exists|c: int, k: int|
                        0 <= c < nc && old_m.spec_decls()[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                        && ob.spec_state() == BlockState::Private
                        && written <= k * bs + j
                        && k * bs + j < s_top
                    {
                        pb.spec_val()[j].is_none()
                    } else {
                        pb.spec_val()[j] == ob.spec_val()[j]
                    }
                }
            }),
    {
        reveal(Contexts::spec_commit_plan_sound);
        reveal(Contexts::spec_commit_finish_done_frame);
        reveal(Contexts::spec_commit_finish_running_frame);
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as int;
        let ob = old_m.blocks@[b];
        let pb = post.blocks@[b];
        assert((b as usize) as int == b);
        assert(old_m.spec_blocks()[b] == ob && post.spec_blocks()[b] == pb);
        assert(old_m.spec_reqs()[r] == old_m.reqs@[r]);
        assert(old_m.spec_decls() == old_m.decls@);

        assert forall|i: int| 0 <= i < to_publish.len() implies to_publish[i].0 as int != b by {
            if to_publish[i].0 as int == b {
                let (b_p, kp) = to_publish[i];
                assert(b_p == b as usize);
                let (cc, kk) = choose|cc: int, kk: int|
                    ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
                    && mid_snaps.decls@[cc].kind == Kind::Append
                    && mid_snaps.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                    && spec_commit_full(mid_snaps, r, cc, kk, m)
                    && !spec_commit_dup(mid_snaps, r, cc, kk, m, r2)
                    && kp.spec_view() == block_key_spec(
                        mid_snaps.ver as nat,
                        cc as nat,
                        mid_snaps.decls@[cc].by_content,
                        r2,
                        kk,
                        bs,
                    );
                assert(old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize));
                assert(false);
            }
        };
        assert forall|i: int| 0 <= i < to_free.len() implies to_free[i] as int != b by {
            if to_free[i] as int == b {
                if done {
                    assert(old_m.spec_holds(r, b) == mid_snaps.spec_holds(r, b));
                    assert(false);
                } else {
                    let (cc, kk) = choose|cc: int, kk: int|
                        ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
                        && mid_snaps.decls@[cc].kind == Kind::Append
                        && mid_snaps.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                        && (spec_commit_dropped(mid_snaps, r, cc, kk, m, reserved)
                            || spec_commit_dup(mid_snaps, r, cc, kk, m, r2));
                    assert(old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize));
                    assert(false);
                }
            }
        };
        if done {
            assert(pb == ob);
        } else {
            assert forall|j: int| 0 <= j < bs implies {
                if exists|c: int, k: int|
                    0 <= c < nc && old_m.spec_decls()[c].kind == Kind::Append
                    && 0 <= k < ni
                    && old_m.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                    && ob.spec_state() == BlockState::Private
                    && written <= k * bs + j
                    && k * bs + j < s_top
                {
                    pb.spec_val()[j].is_none()
                } else {
                    pb.spec_val()[j] == ob.spec_val()[j]
                }
            } by {
                if exists|c: int, k: int|
                    0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                    && 0 <= k < ni
                    && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                    && ob.state == BlockState::Private
                    && written <= k * bs + j
                    && k * bs + j < s_top
                {
                    let (c, k) = choose|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && written <= k * bs + j
                        && k * bs + j < s_top;
                    assert(mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, new_tab[c]@[k]));
                    assert(!spec_commit_dropped(old_m, r, c, k, m, reserved));
                    assert(!spec_commit_dup(old_m, r, c, k, m, r2));
                    assert(!mid_snaps.commit_unheld(c, k, m));
                    assert(new_tab[c]@[k] == Some(b as usize));
                    assert(pb.val@[j].is_none());
                } else {
                    if exists|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && new_tab[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && written <= k * bs + j
                        && k * bs + j < s_top
                    {
                        let (c, k) = choose|c: int, k: int|
                            0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                            && 0 <= k < ni
                            && new_tab[c]@[k] == Some(b as usize)
                            && ob.state == BlockState::Private
                            && written <= k * bs + j
                            && k * bs + j < s_top;
                        assert(mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, new_tab[c]@[k]));
                        assert(old_m.reqs@[r].tab@[c]@[k] == Some(b as usize));
                        assert(false);
                    }
                    assert(pb.val@[j] == ob.val@[j]);
                }
            };
        }
    }

    proof fn lemma_commit_block_at(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        boundary: int,
        take_snaps: Seq<bool>,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
        b: int,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            old_m.block_size >= 1,
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.reqs@ == old_m.reqs@,
            g == old_m.reqs@[r].group,
            take_snaps.len() == old_m.decls@.len(),
            r2.len() >= m,
            m >= 0,
            old_m.blocks@[b].val@.len() == old_m.block_size as int,
            old_m.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] old_m.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some() ==>
                (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len(),
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, r2, boundary, take_snaps),
            Self::spec_commit_plan_lists(
                mid_snaps, r, m, reserved, r2, done, to_free, to_publish,
                mid_snaps.decls@.len() as int, 0,
                if done { mid_snaps.decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            !done ==> {
                &&& new_tab.len() == old_m.decls@.len()
                &&& forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == old_m.num_indices as int
                &&& forall|c: int, k: int|
                    0 <= c < old_m.decls@.len()
                    && old_m.decls@[c].kind == Kind::Append
                    && 0 <= k < old_m.num_indices as int ==>
                    mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] new_tab[c]@[k])
            },
            forall|i: int| 0 <= i < to_free.len() ==> {
                let bb = (#[trigger] to_free[i]) as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
                && mid_snaps.spec_holds(r, bb)
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let bb = (#[trigger] to_publish[i]).0 as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some()
                && (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c]@[k].unwrap() as int].state == BlockState::Private ==>
                old_m.decls@[c].kind == Kind::Append,
            forall|c: int|
                0 <= c < old_m.decls@.len() && (#[trigger] old_m.reqs@[r].live@[c]).is_some() ==>
                old_m.decls@[c].kind == Kind::Overwrite,
            forall|c1: int, k1: int, c2: int, k2: int|
                0 <= c1 < old_m.decls@.len() && 0 <= k1 < old_m.num_indices as int
                && 0 <= c2 < old_m.decls@.len() && 0 <= k2 < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c1]@[k1]).is_some()
                && (#[trigger] old_m.reqs@[r].tab@[c2]@[k2]) == old_m.reqs@[r].tab@[c1]@[k1]
                && (old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int].state == BlockState::Private ==>
                c1 == c2 && k1 == k2,
            forall|bb: int| 0 <= bb < old_m.blocks@.len() ==> (
                (mid_snaps.blocks@[bb].state == BlockState::Private
                    <==> old_m.blocks@[bb].state == BlockState::Private)
                && (old_m.blocks@[bb].state == BlockState::Private ==>
                    mid_snaps.blocks@[bb] == old_m.blocks@[bb])
            ),
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                        == spec_commit_dropped(old_m, r, c, k, m, reserved)
                    && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
        ensures
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let bs = old_m.block_size as int;
                let ob = old_m.spec_blocks()[b];
                let pb = post.spec_blocks()[b];
                let is_pub = exists|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni
                    && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                    && spec_commit_full(old_m, r, c, k, m)
                    && !spec_commit_dup(old_m, r, c, k, m, r2);
                let is_freed_append = exists|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni
                    && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                    && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                        || spec_commit_dup(old_m, r, c, k, m, r2));
                let is_own_freed = if done {
                    ob.spec_state() == BlockState::Private && old_m.spec_holds(r, b) && !is_pub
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
                            && !old_m.has_shared_key(
                                g,
                                snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                            )
                            && spec_shared_matches(
                                post,
                                g,
                                b as usize,
                                snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                            )
                            && pb.spec_val() =~= key_content(
                                snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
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
                        && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                        && spec_commit_full(old_m, r, c, k, m)
                        && !spec_commit_dup(old_m, r, c, k, m, r2) ==>
                        spec_shared_matches(
                            post,
                            g,
                            b as usize,
                            block_key_spec(
                                old_m.spec_ver() as nat,
                                c as nat,
                                old_m.spec_decls()[c].by_content,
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
                            0 <= c < nc && old_m.spec_decls()[c].kind == Kind::Append
                            && 0 <= k < ni
                            && old_m.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                            && ob.spec_state() == BlockState::Private
                            && written <= k * bs + j
                            && k * bs + j < s_top
                        {
                            pb.spec_val()[j].is_none()
                        } else {
                            pb.spec_val()[j] == ob.spec_val()[j]
                        }
                    }
                }
            }),
    {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let ob = old_m.blocks@[b];
        assert(old_m.spec_blocks()[b] == ob);
        assert(old_m.spec_reqs()[r] == old_m.reqs@[r]);
        assert(old_m.spec_decls() == old_m.decls@);
        let is_pub = exists|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
            && spec_commit_full(old_m, r, c, k, m)
            && !spec_commit_dup(old_m, r, c, k, m, r2);
        let is_freed_append = exists|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && (#[trigger] old_m.reqs@[r].tab@[c]@[k]) == Some(b as usize)
            && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                || spec_commit_dup(old_m, r, c, k, m, r2));
        let is_own_freed = if done {
            ob.state == BlockState::Private && old_m.spec_holds(r, b) && !is_pub
        } else {
            is_freed_append
        };
        if ob.state == BlockState::Free {
            Self::lemma_commit_block_free(
                old_m, mid_snaps, post, r, g, m, r2, rest, written, s_top, boundary, take_snaps,
                done, new_tab, to_free, to_publish, b,
            );
        } else {
            assert(mid_snaps.blocks@[b] == ob) by {
                reveal(Contexts::spec_commit_snaps_frame);
            };
            if is_own_freed {
                Self::lemma_commit_block_freed(
                    old_m, mid_snaps, post, r, g, m, reserved, r2, rest, written, s_top,
                    done, new_tab, to_free, to_publish, b,
                );
            } else if is_pub {
                Self::lemma_commit_block_pub(
                    old_m, mid_snaps, post, r, g, m, reserved, r2, rest, written, s_top,
                    done, new_tab, to_free, to_publish, b,
                );
            } else {
                Self::lemma_commit_block_other(
                    old_m, mid_snaps, post, r, g, m, reserved, r2, rest, written, s_top,
                    done, new_tab, to_free, to_publish, b,
                );
            }
        }
    }

    proof fn lemma_commit_blocks(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        boundary: int,
        take_snaps: Seq<bool>,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            old_m.block_size >= 1,
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.reqs@ == old_m.reqs@,
            g == old_m.reqs@[r].group,
            take_snaps.len() == old_m.decls@.len(),
            r2.len() >= m,
            m >= 0,
            forall|b: int| 0 <= b < old_m.blocks@.len() ==>
                old_m.blocks@[b].val@.len() == old_m.block_size as int,
            old_m.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] old_m.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some() ==>
                (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len(),
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, r2, boundary, take_snaps),
            Self::spec_commit_plan_lists(
                mid_snaps, r, m, reserved, r2, done, to_free, to_publish,
                mid_snaps.decls@.len() as int, 0,
                if done { mid_snaps.decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            !done ==> {
                &&& new_tab.len() == old_m.decls@.len()
                &&& forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == old_m.num_indices as int
                &&& forall|c: int, k: int|
                    0 <= c < old_m.decls@.len()
                    && old_m.decls@[c].kind == Kind::Append
                    && 0 <= k < old_m.num_indices as int ==>
                    mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] new_tab[c]@[k])
            },
            forall|i: int| 0 <= i < to_free.len() ==> {
                let bb = (#[trigger] to_free[i]) as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
                && mid_snaps.spec_holds(r, bb)
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let bb = (#[trigger] to_publish[i]).0 as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some()
                && (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c]@[k].unwrap() as int].state == BlockState::Private ==>
                old_m.decls@[c].kind == Kind::Append,
            forall|c: int|
                0 <= c < old_m.decls@.len() && (#[trigger] old_m.reqs@[r].live@[c]).is_some() ==>
                old_m.decls@[c].kind == Kind::Overwrite,
            forall|c1: int, k1: int, c2: int, k2: int|
                0 <= c1 < old_m.decls@.len() && 0 <= k1 < old_m.num_indices as int
                && 0 <= c2 < old_m.decls@.len() && 0 <= k2 < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c1]@[k1]).is_some()
                && (#[trigger] old_m.reqs@[r].tab@[c2]@[k2]) == old_m.reqs@[r].tab@[c1]@[k1]
                && (old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r].tab@[c1]@[k1].unwrap() as int].state == BlockState::Private ==>
                c1 == c2 && k1 == k2,
            forall|bb: int| 0 <= bb < old_m.blocks@.len() ==> (
                (mid_snaps.blocks@[bb].state == BlockState::Private
                    <==> old_m.blocks@[bb].state == BlockState::Private)
                && (old_m.blocks@[bb].state == BlockState::Private ==>
                    mid_snaps.blocks@[bb] == old_m.blocks@[bb])
            ),
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                        == spec_commit_dropped(old_m, r, c, k, m, reserved)
                    && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
        ensures
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let bs = old_m.block_size as int;
                let nb = old_m.blocks@.len() as int;
                forall|b: int| 0 <= b < nb ==> {
                    let ob = old_m.spec_blocks()[b];
                    let pb = #[trigger] post.spec_blocks()[b];
                    let is_pub = exists|c: int, k: int|
                        0 <= c < nc && 0 <= k < ni
                        && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                        && spec_commit_full(old_m, r, c, k, m)
                        && !spec_commit_dup(old_m, r, c, k, m, r2);
                    let is_freed_append = exists|c: int, k: int|
                        0 <= c < nc && 0 <= k < ni
                        && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                        && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                            || spec_commit_dup(old_m, r, c, k, m, r2));
                    let is_own_freed = if done {
                        ob.spec_state() == BlockState::Private && old_m.spec_holds(r, b) && !is_pub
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
                                && !old_m.has_shared_key(
                                    g,
                                    snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                                )
                                && spec_shared_matches(
                                    post,
                                    g,
                                    b as usize,
                                    snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                                )
                                && pb.spec_val() =~= key_content(
                                    snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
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
                            && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                            && spec_commit_full(old_m, r, c, k, m)
                            && !spec_commit_dup(old_m, r, c, k, m, r2) ==>
                            spec_shared_matches(
                                post,
                                g,
                                b as usize,
                                block_key_spec(
                                    old_m.spec_ver() as nat,
                                    c as nat,
                                    old_m.spec_decls()[c].by_content,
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
                                0 <= c < nc && old_m.spec_decls()[c].kind == Kind::Append
                                && 0 <= k < ni
                                && old_m.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                                && ob.spec_state() == BlockState::Private
                                && written <= k * bs + j
                                && k * bs + j < s_top
                            {
                                pb.spec_val()[j].is_none()
                            } else {
                                pb.spec_val()[j] == ob.spec_val()[j]
                            }
                        }
                    }
                }
            }),
    {
        assert forall|b: int| 0 <= b < old_m.blocks@.len() implies ({
            let nc = old_m.decls@.len() as int;
            let ni = old_m.num_indices as int;
            let bs = old_m.block_size as int;
            let ob = old_m.spec_blocks()[b];
            let pb = #[trigger] post.spec_blocks()[b];
            let is_pub = exists|c: int, k: int|
                0 <= c < nc && 0 <= k < ni
                && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                && spec_commit_full(old_m, r, c, k, m)
                && !spec_commit_dup(old_m, r, c, k, m, r2);
            let is_freed_append = exists|c: int, k: int|
                0 <= c < nc && 0 <= k < ni
                && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                && (spec_commit_dropped(old_m, r, c, k, m, reserved)
                    || spec_commit_dup(old_m, r, c, k, m, r2));
            let is_own_freed = if done {
                ob.spec_state() == BlockState::Private && old_m.spec_holds(r, b) && !is_pub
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
                        && !old_m.has_shared_key(
                            g,
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                        )
                        && spec_shared_matches(
                            post,
                            g,
                            b as usize,
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                        )
                        && pb.spec_val() =~= key_content(
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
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
                    && (#[trigger] old_m.spec_reqs()[r].tab@[c]@[k]) == Some(b as usize)
                    && spec_commit_full(old_m, r, c, k, m)
                    && !spec_commit_dup(old_m, r, c, k, m, r2) ==>
                    spec_shared_matches(
                        post,
                        g,
                        b as usize,
                        block_key_spec(
                            old_m.spec_ver() as nat,
                            c as nat,
                            old_m.spec_decls()[c].by_content,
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
                        0 <= c < nc && old_m.spec_decls()[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                        && ob.spec_state() == BlockState::Private
                        && written <= k * bs + j
                        && k * bs + j < s_top
                    {
                        pb.spec_val()[j].is_none()
                    } else {
                        pb.spec_val()[j] == ob.spec_val()[j]
                    }
                }
            }
        }) by {
            Self::lemma_commit_block_at(
                old_m, mid_snaps, post, r, g, m, reserved, r2, rest, written, s_top,
                boundary, take_snaps, done, new_tab, to_free, to_publish, b,
            );
        };
    }

    proof fn lemma_commit_cells(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        reserved: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        boundary: int,
        take_snaps: Seq<bool>,
        snap_blocks: Seq<Option<usize>>,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.reqs@ == old_m.reqs@,
            g == old_m.reqs@[r].group,
            take_snaps.len() == old_m.decls@.len(),
            snap_blocks.len() == old_m.decls@.len(),
            new_tab.len() == old_m.decls@.len(),
            old_m.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] old_m.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r].tab@[c]@[k]).is_some() ==>
                (old_m.reqs@[r].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == old_m.num_indices as int,
            Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> match #[trigger] snap_blocks[c] {
                Some(b) => {
                    &&& take_snaps[c]
                    &&& old_m.decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < mid_snaps.blocks@.len()
                    &&& mid_snaps.blocks@[b as int].state == BlockState::Shared
                    &&& mid_snaps.blocks@[b as int].group == Some(g)
                    &&& mid_snaps.blocks@[b as int].key.is_some()
                    &&& mid_snaps.blocks@[b as int].key.unwrap().spec_view()
                        == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                }
                None => !take_snaps[c],
            },
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len()
                && old_m.decls@[c].kind == Kind::Append
                && 0 <= k < old_m.num_indices as int ==>
                mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, #[trigger] new_tab[c]@[k]),
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len()
                && old_m.decls@[c].kind == Kind::Overwrite
                && 0 <= k < old_m.num_indices as int ==>
                (#[trigger] new_tab[c]@[k]) == (
                    if take_snaps[c] && (k + 1) * (old_m.block_size as int) == boundary {
                        snap_blocks[c]
                    } else {
                        mid_snaps.reqs@[r].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < to_free.len() ==> {
                let bb = (#[trigger] to_free[i]) as int;
                0 <= bb < mid_snaps.blocks@.len() && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let bb = (#[trigger] to_publish[i]).0 as int;
                0 <= bb < mid_snaps.blocks@.len() && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            forall|bb: int| 0 <= bb < old_m.blocks@.len() ==> (
                (mid_snaps.blocks@[bb].state == BlockState::Private
                    <==> old_m.blocks@[bb].state == BlockState::Private)
                && (old_m.blocks@[bb].state == BlockState::Private ==>
                    mid_snaps.blocks@[bb] == old_m.blocks@[bb])
            ),
            forall|kv: SpecKey| kv.form != KeyForm::Snapshot ==> (
                mid_snaps.has_shared_key(g, kv) == old_m.has_shared_key(g, kv)
            ),
            forall|sb: usize, kv: SpecKey| kv.form != KeyForm::Snapshot ==> (
                spec_shared_matches(mid_snaps, g, sb, kv) == spec_shared_matches(old_m, g, sb, kv)
            ),
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> (
                    spec_commit_dropped(mid_snaps, r, c, k, m, reserved)
                        == spec_commit_dropped(old_m, r, c, k, m, reserved)
                    && spec_commit_full(mid_snaps, r, c, k, m) == spec_commit_full(old_m, r, c, k, m)
                    && spec_commit_dup(mid_snaps, r, c, k, m, r2) == spec_commit_dup(old_m, r, c, k, m, r2)
                ),
        ensures
            post.spec_reqs()[r].tab@.len() == old_m.spec_decls().len(),
            forall|c: int| 0 <= c < old_m.spec_decls().len() ==>
                (#[trigger] post.spec_reqs()[r].tab@[c])@.len() == old_m.spec_num_indices() as int,
            forall|c: int, k: int|
                0 <= c < old_m.spec_decls().len()
                && old_m.spec_decls()[c].kind == Kind::Append
                && 0 <= k < old_m.spec_num_indices() as int ==> {
                let cell = #[trigger] post.spec_reqs()[r].tab@[c]@[k];
                if spec_commit_dropped(old_m, r, c, k, m, reserved) || old_m.commit_unheld(c, k, m) {
                    cell.is_none()
                } else if spec_commit_dup(old_m, r, c, k, m, r2) {
                    match cell {
                        Some(sb) => spec_shared_matches(
                            old_m,
                            g,
                            sb,
                            block_key_spec(
                                old_m.spec_ver() as nat,
                                c as nat,
                                old_m.spec_decls()[c].by_content,
                                r2,
                                k,
                                old_m.spec_block_size() as int,
                            ),
                        ),
                        None => false,
                    }
                } else {
                    cell == old_m.spec_reqs()[r].tab@[c]@[k]
                }
            },
            forall|c: int, k: int|
                0 <= c < old_m.spec_decls().len()
                && old_m.spec_decls()[c].kind == Kind::Overwrite
                && 0 <= k < old_m.spec_num_indices() as int ==> {
                let cell = #[trigger] post.spec_reqs()[r].tab@[c]@[k];
                if take_snaps[c] && (k + 1) * (old_m.spec_block_size() as int) == boundary {
                    match cell {
                        Some(sb) => spec_shared_matches(
                            post,
                            g,
                            sb,
                            snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                        ),
                        None => false,
                    }
                } else {
                    cell == old_m.spec_reqs()[r].tab@[c]@[k]
                }
            },
    {
        reveal(Contexts::spec_commit_finish_running_frame);
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as int;
        assert(old_m.spec_reqs()[r] == old_m.reqs@[r]);
        assert(post.spec_reqs()[r] == post.reqs@[r]);
        assert(old_m.spec_decls() == old_m.decls@);
        assert(post.spec_blocks() == post.blocks@);
        assert(old_m.spec_blocks() == old_m.blocks@);

        assert forall|c: int, k: int|
            0 <= c < nc && old_m.decls@[c].kind == Kind::Append && 0 <= k < ni
        implies {
            let cell = #[trigger] post.reqs@[r].tab@[c]@[k];
            if spec_commit_dropped(old_m, r, c, k, m, reserved) || old_m.commit_unheld(c, k, m) {
                cell.is_none()
            } else if spec_commit_dup(old_m, r, c, k, m, r2) {
                match cell {
                    Some(sb) => spec_shared_matches(
                        old_m,
                        g,
                        sb,
                        block_key_spec(old_m.ver as nat, c as nat, old_m.decls@[c].by_content, r2, k, bs),
                    ),
                    None => false,
                }
            } else {
                cell == old_m.reqs@[r].tab@[c]@[k]
            }
        } by {
            assert(post.reqs@[r].tab@[c]@[k] == new_tab[c]@[k]);
            assert(mid_snaps.commit_append_cell_post(r, c, k, m, reserved, r2, new_tab[c]@[k]));
            let kv = block_key_spec(old_m.ver as nat, c as nat, old_m.decls@[c].by_content, r2, k, bs);
            assert(kv.form != KeyForm::Snapshot);
            assert(mid_snaps.has_shared_key(g, kv) == old_m.has_shared_key(g, kv));
            if let Some(sb) = new_tab[c]@[k] {
                assert(spec_shared_matches(mid_snaps, g, sb, kv) == spec_shared_matches(old_m, g, sb, kv));
            }
        };

        assert forall|c: int, k: int|
            0 <= c < nc && old_m.decls@[c].kind == Kind::Overwrite && 0 <= k < ni
        implies {
            let cell = #[trigger] post.reqs@[r].tab@[c]@[k];
            if take_snaps[c] && (k + 1) * bs == boundary {
                match cell {
                    Some(sb) => spec_shared_matches(
                        post,
                        g,
                        sb,
                        snap_key_spec(old_m.ver as nat, c as nat, r2, boundary),
                    ),
                    None => false,
                }
            } else {
                cell == old_m.reqs@[r].tab@[c]@[k]
            }
        } by {
            assert(post.reqs@[r].tab@[c]@[k] == new_tab[c]@[k]);
            if take_snaps[c] && (k + 1) * bs == boundary {
                assert(snap_blocks[c].is_some());
                let sb = snap_blocks[c].unwrap();
                assert(mid_snaps.blocks@[sb as int].state == BlockState::Shared);
                assert(forall|i: int| 0 <= i < to_free.len() ==> to_free[i] != sb);
                assert(forall|i: int| 0 <= i < to_publish.len() ==> to_publish[i].0 != sb);
                assert(post.blocks@[sb as int].state == BlockState::Shared);
                assert(post.blocks@[sb as int].group == Some(g));
                assert(post.blocks@[sb as int].key == mid_snaps.blocks@[sb as int].key);
                assert(spec_shared_matches(post, g, sb, snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)));
            }
        };
    }

    proof fn lemma_commit_assemble_spec(
        old_m: Contexts,
        post: Contexts,
        r: usize,
        take_snaps: Seq<bool>,
        g: usize,
        m: int,
        reserved: int,
        written: int,
        s_top: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        boundary: int,
        done: bool,
    )
        requires
            spec_same_config(old_m, post),
            post.ver == old_m.ver,
            spec_counters_match(post),
            (r as int) < old_m.reqs@.len(),
            post.reqs@.len() == old_m.reqs@.len(),
            old_m.reqs@[r as int].state == RequestState::Running,
            old_m.reqs@[r as int].steps@.len() >= 1,
            old_m.reqs@[r as int].steps@[0].forwarded,
            g == old_m.reqs@[r as int].group,
            m == old_m.reqs@[r as int].steps@[0].committed_pos as int,
            s_top == old_m.reqs@[r as int].steps@[0].top as int,
            r2 == old_m.reqs@[r as int].steps@[0].out@,
            rest == old_m.reqs@[r as int].steps@.subrange(1, old_m.reqs@[r as int].steps@.len() as int),
            reserved == m + (spec_sum_bounds(rest) as int),
            written == spec_written_max(m, rest),
            ({
                let bs = old_m.block_size as int;
                let qb = (m / bs) * bs;
                boundary == (if qb > old_m.reqs@[r as int].steps@[0].base as int { qb } else { 0 })
            }),
            done == (r2.len() >= old_m.max_len as int),
            take_snaps.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() && take_snaps[c] ==>
                old_m.decls@[c].kind == Kind::Overwrite && boundary > 0,
            spec_room(old_m, g as int, old_m.count_new_snaps_from(g, r2, boundary, take_snaps, 0)),
            spec_room(old_m, g as int, spec_alloc_set(old_m, post).len()),
            post.ever@ =~= add_prefixes(old_m.ever@, r2, m as nat),
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r as int ==>
                (#[trigger] post.reqs@[rr]) == old_m.reqs@[rr],
            post.reqs@[r as int].rec@ == r2,
            post.reqs@[r as int].group == g,
            done ==> {
                &&& post.reqs@[r as int].state == RequestState::Done
                &&& post.reqs@[r as int].n == 0
                &&& post.reqs@[r as int].steps@.len() == 0
                &&& spec_req_empty_cells(post.reqs@[r as int], old_m.decls@.len() as int, old_m.num_indices as int)
            },
            !done ==> {
                &&& post.reqs@[r as int].state == RequestState::Running
                &&& post.reqs@[r as int].n as int == m
                &&& post.reqs@[r as int].steps@ =~= rest
                &&& post.reqs@[r as int].live@ == old_m.reqs@[r as int].live@
                &&& post.reqs@[r as int].tab@.len() == old_m.decls@.len()
                &&& forall|c: int| 0 <= c < old_m.decls@.len() ==>
                    (#[trigger] post.reqs@[r as int].tab@[c])@.len() == old_m.num_indices as int
                &&& forall|c: int, k: int|
                    0 <= c < old_m.decls@.len()
                    && old_m.decls@[c].kind == Kind::Append
                    && 0 <= k < old_m.num_indices as int ==> {
                    let cell = #[trigger] post.reqs@[r as int].tab@[c]@[k];
                    if spec_commit_dropped(old_m, r as int, c, k, m, reserved) || old_m.commit_unheld(c, k, m) {
                        cell.is_none()
                    } else if spec_commit_dup(old_m, r as int, c, k, m, r2) {
                        match cell {
                            Some(sb) => spec_shared_matches(
                                old_m,
                                g,
                                sb,
                                block_key_spec(
                                    old_m.ver as nat,
                                    c as nat,
                                    old_m.decls@[c].by_content,
                                    r2,
                                    k,
                                    old_m.block_size as int,
                                ),
                            ),
                            None => false,
                        }
                    } else {
                        cell == old_m.reqs@[r as int].tab@[c]@[k]
                    }
                }
                &&& forall|c: int, k: int|
                    0 <= c < old_m.decls@.len()
                    && old_m.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < old_m.num_indices as int ==> {
                    let cell = #[trigger] post.reqs@[r as int].tab@[c]@[k];
                    if take_snaps[c] && (k + 1) * (old_m.block_size as int) == boundary {
                        match cell {
                            Some(sb) => spec_shared_matches(
                                post,
                                g,
                                sb,
                                snap_key_spec(old_m.ver as nat, c as nat, r2, boundary),
                            ),
                            None => false,
                        }
                    } else {
                        cell == old_m.reqs@[r as int].tab@[c]@[k]
                    }
                }
            },
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let bs = old_m.block_size as int;
                let nb = old_m.blocks@.len() as int;
                forall|b: int| 0 <= b < nb ==> {
                    let ob = old_m.spec_blocks()[b];
                    let pb = #[trigger] post.spec_blocks()[b];
                    let is_pub = exists|c: int, k: int|
                        0 <= c < nc && 0 <= k < ni
                        && (#[trigger] old_m.spec_reqs()[r as int].tab@[c]@[k]) == Some(b as usize)
                        && spec_commit_full(old_m, r as int, c, k, m)
                        && !spec_commit_dup(old_m, r as int, c, k, m, r2);
                    let is_freed_append = exists|c: int, k: int|
                        0 <= c < nc && 0 <= k < ni
                        && (#[trigger] old_m.spec_reqs()[r as int].tab@[c]@[k]) == Some(b as usize)
                        && (spec_commit_dropped(old_m, r as int, c, k, m, reserved)
                            || spec_commit_dup(old_m, r as int, c, k, m, r2));
                    let is_own_freed = if done {
                        ob.spec_state() == BlockState::Private && old_m.spec_holds(r as int, b) && !is_pub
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
                                && !old_m.has_shared_key(
                                    g,
                                    snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                                )
                                && spec_shared_matches(
                                    post,
                                    g,
                                    b as usize,
                                    snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
                                )
                                && pb.spec_val() =~= key_content(
                                    snap_key_spec(old_m.spec_ver() as nat, c as nat, r2, boundary),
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
                            && (#[trigger] old_m.spec_reqs()[r as int].tab@[c]@[k]) == Some(b as usize)
                            && spec_commit_full(old_m, r as int, c, k, m)
                            && !spec_commit_dup(old_m, r as int, c, k, m, r2) ==>
                            spec_shared_matches(
                                post,
                                g,
                                b as usize,
                                block_key_spec(
                                    old_m.spec_ver() as nat,
                                    c as nat,
                                    old_m.spec_decls()[c].by_content,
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
                                0 <= c < nc && old_m.spec_decls()[c].kind == Kind::Append
                                && 0 <= k < ni
                                && old_m.spec_reqs()[r as int].tab@[c]@[k] == Some(b as usize)
                                && ob.spec_state() == BlockState::Private
                                && written <= k * bs + j
                                && k * bs + j < s_top
                            {
                                pb.spec_val()[j].is_none()
                            } else {
                                pb.spec_val()[j] == ob.spec_val()[j]
                            }
                        }
                    }
                }
            }),
        ensures
            spec_commit(old_m, post, r, take_snaps),
    {
        reveal(spec_commit);
    }

    proof fn lemma_commit_finish_req_fields(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: int,
        g: usize,
        m: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        written: int,
        s_top: int,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.ever@ =~= add_prefixes(old_m.ever@, r2, m as nat),
            mid_snaps.reqs@ == old_m.reqs@,
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
        ensures
            post.ver == old_m.ver,
            post.ever@ =~= add_prefixes(old_m.ever@, r2, m as nat),
            post.reqs@.len() == old_m.reqs@.len(),
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r ==>
                (#[trigger] post.reqs@[rr]) == old_m.reqs@[rr],
            post.reqs@[r].rec@ == r2,
            post.reqs@[r].group == g,
            done ==> {
                &&& post.reqs@[r].state == RequestState::Done
                &&& post.reqs@[r].n == 0
                &&& post.reqs@[r].steps@.len() == 0
                &&& spec_req_empty_cells(post.reqs@[r], old_m.decls@.len() as int, old_m.num_indices as int)
            },
            !done ==> {
                &&& post.reqs@[r].state == RequestState::Running
                &&& post.reqs@[r].n as int == m
                &&& post.reqs@[r].steps@ =~= rest
                &&& post.reqs@[r].live@ == old_m.reqs@[r].live@
            },
    {
        if done {
            reveal(Contexts::spec_commit_finish_done_frame);
        } else {
            reveal(Contexts::spec_commit_finish_running_frame);
        }
    }

    proof fn lemma_commit_room_and_counters(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        g: usize,
        r2: Seq<Token>,
        boundary: int,
        take_snaps: Seq<bool>,
    )
        requires
            old_m.wf(),
            mid_snaps.wf(),
            post.wf(),
            (g as int) < old_m.caps@.len(),
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            old_m.count_new_snaps_from(g, r2, boundary, take_snaps, 0)
                <= (old_m.caps@[g as int] - old_m.used@[g as int]) as nat,
            old_m.count_new_snaps_from(g, r2, boundary, take_snaps, 0)
                <= old_m.free_count as nat,
            forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.blocks@[b].state != BlockState::Free ==> (
                mid_snaps.blocks@[b].state != BlockState::Free
                && mid_snaps.blocks@[b].group == old_m.blocks@[b].group
            ),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && old_m.blocks@[b].state == BlockState::Free
                && post.blocks@[b].state != BlockState::Free ==> (
                mid_snaps.blocks@[b].state != BlockState::Free
                && mid_snaps.blocks@[b].group == Some(g)
            ),
        ensures
            spec_counters_match(post),
            spec_room(old_m, g as int, old_m.count_new_snaps_from(g, r2, boundary, take_snaps, 0)),
            spec_room(old_m, g as int, spec_alloc_set(old_m, post).len()),
    {
        lemma_alloc_phase_implies_room(old_m, mid_snaps, post, g as int);
    }

    proof fn lemma_commit_proves_spec_core(
        old_m: Contexts,
        mid_snaps: Contexts,
        post: Contexts,
        r: usize,
        take_snaps: Seq<bool>,
        snap_blocks: Seq<Option<usize>>,
        g: usize,
        m: int,
        reserved: int,
        written: int,
        s_top: int,
        r2: Seq<Token>,
        rest: Seq<Step>,
        boundary: int,
        done: bool,
        new_tab: Seq<Vec<Option<usize>>>,
        to_free: Seq<usize>,
        to_publish: Seq<(usize, BlockKey)>,
    )
        requires
            old_m.blocks@.len() <= usize::MAX as int,
            old_m.block_size >= 1,
            (r as int) < old_m.reqs@.len(),
            old_m.reqs@[r as int].state == RequestState::Running,
            old_m.reqs@[r as int].steps@.len() >= 1,
            old_m.reqs@[r as int].steps@[0].forwarded,
            g == old_m.reqs@[r as int].group,
            m == old_m.reqs@[r as int].steps@[0].committed_pos as int,
            s_top == old_m.reqs@[r as int].steps@[0].top as int,
            r2 == old_m.reqs@[r as int].steps@[0].out@,
            rest == old_m.reqs@[r as int].steps@.subrange(1, old_m.reqs@[r as int].steps@.len() as int),
            reserved == m + (spec_sum_bounds(rest) as int),
            written == spec_written_max(m, rest),
            0 <= m <= r2.len(),
            ({
                let bs = old_m.block_size as int;
                let qb = (m / bs) * bs;
                boundary == (if qb > old_m.reqs@[r as int].steps@[0].base as int { qb } else { 0 })
            }),
            done == (r2.len() >= old_m.max_len as int),
            take_snaps.len() == old_m.decls@.len(),
            snap_blocks.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() && take_snaps[c] ==>
                old_m.decls@[c].kind == Kind::Overwrite && boundary > 0,
            spec_counters_match(post),
            spec_room(old_m, g as int, old_m.count_new_snaps_from(g, r2, boundary, take_snaps, 0)),
            spec_room(old_m, g as int, spec_alloc_set(old_m, post).len()),
            spec_same_config(old_m, mid_snaps),
            spec_same_config(mid_snaps, post),
            mid_snaps.ver == old_m.ver,
            mid_snaps.ever@ =~= add_prefixes(old_m.ever@, r2, m as nat),
            mid_snaps.reqs@ == old_m.reqs@,
            Self::spec_commit_snaps_frame(old_m, mid_snaps, g, r2, boundary, take_snaps),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> match #[trigger] snap_blocks[c] {
                Some(b) => {
                    &&& take_snaps[c]
                    &&& old_m.decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < mid_snaps.blocks@.len()
                    &&& mid_snaps.blocks@[b as int].state == BlockState::Shared
                    &&& mid_snaps.blocks@[b as int].group == Some(g)
                    &&& mid_snaps.blocks@[b as int].key.is_some()
                    &&& mid_snaps.blocks@[b as int].key.unwrap().spec_view()
                        == snap_key_spec(old_m.ver as nat, c as nat, r2, boundary)
                }
                None => !take_snaps[c],
            },
            Self::spec_commit_plan_lists(
                mid_snaps, r as int, m, reserved, r2, done, to_free, to_publish,
                mid_snaps.decls@.len() as int, 0,
                if done { mid_snaps.decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(mid_snaps, post, r as int, g, r2, to_free, to_publish),
            !done ==> Self::spec_commit_finish_running_frame(
                mid_snaps, post, r as int, g, m, r2, rest, written, s_top, new_tab, to_free, to_publish,
            ),
            new_tab.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len()
                && old_m.decls@[c].kind == Kind::Append
                && 0 <= k < old_m.num_indices as int ==>
                mid_snaps.commit_append_cell_post(r as int, c, k, m, reserved, r2, #[trigger] new_tab[c]@[k]),
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len()
                && old_m.decls@[c].kind == Kind::Overwrite
                && 0 <= k < old_m.num_indices as int ==>
                (#[trigger] new_tab[c]@[k]) == (
                    if take_snaps[c] && (k + 1) * (old_m.block_size as int) == boundary {
                        snap_blocks[c]
                    } else {
                        mid_snaps.reqs@[r as int].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < to_free.len() ==> {
                let bb = (#[trigger] to_free[i]) as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
                && mid_snaps.spec_holds(r as int, bb)
            },
            forall|i: int| 0 <= i < to_publish.len() ==> {
                let bb = (#[trigger] to_publish[i]).0 as int;
                0 <= bb < mid_snaps.blocks@.len()
                && mid_snaps.blocks@[bb].state == BlockState::Private
            },
            old_m.reqs@[r as int].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] old_m.reqs@[r as int].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r as int].tab@[c]@[k]).is_some() ==>
                (old_m.reqs@[r as int].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() ==>
                old_m.blocks@[b].val@.len() == old_m.block_size as int,
            forall|c: int, k: int|
                0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r as int].tab@[c]@[k]).is_some()
                && (old_m.reqs@[r as int].tab@[c]@[k].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r as int].tab@[c]@[k].unwrap() as int].state == BlockState::Private ==>
                old_m.decls@[c].kind == Kind::Append,
            forall|c: int|
                0 <= c < old_m.decls@.len() && (#[trigger] old_m.reqs@[r as int].live@[c]).is_some() ==>
                old_m.decls@[c].kind == Kind::Overwrite,
            forall|c1: int, k1: int, c2: int, k2: int|
                0 <= c1 < old_m.decls@.len() && 0 <= k1 < old_m.num_indices as int
                && 0 <= c2 < old_m.decls@.len() && 0 <= k2 < old_m.num_indices as int
                && (#[trigger] old_m.reqs@[r as int].tab@[c1]@[k1]).is_some()
                && (#[trigger] old_m.reqs@[r as int].tab@[c2]@[k2]) == old_m.reqs@[r as int].tab@[c1]@[k1]
                && (old_m.reqs@[r as int].tab@[c1]@[k1].unwrap() as int) < old_m.blocks@.len()
                && old_m.blocks@[old_m.reqs@[r as int].tab@[c1]@[k1].unwrap() as int].state == BlockState::Private ==>
                c1 == c2 && k1 == k2,
        ensures
            spec_commit(old_m, post, r, take_snaps),
    {
        Self::lemma_commit_snaps_preserves_append_keys(
            old_m, mid_snaps, r as int, g, m, reserved, r2, boundary, take_snaps,
        );
        Self::lemma_commit_blocks(
            old_m, mid_snaps, post, r as int, g, m, reserved, r2, rest, written, s_top,
            boundary, take_snaps, done, new_tab, to_free, to_publish,
        );
        if !done {
            Self::lemma_commit_cells(
                old_m, mid_snaps, post, r as int, g, m, reserved, r2, rest, written, s_top,
                boundary, take_snaps, snap_blocks, new_tab, to_free, to_publish,
            );
        }
        Self::lemma_commit_finish_req_fields(
            old_m, mid_snaps, post, r as int, g, m, r2, rest, written, s_top,
            done, new_tab, to_free, to_publish,
        );
        Self::lemma_commit_assemble_spec(
            old_m, post, r, take_snaps,
            g, m, reserved, written, s_top, r2, rest, boundary, done,
        );
    }

    fn commit_ever_and_snaps(
        &mut self,
        g: usize,
        m: usize,
        r2: &Vec<Token>,
        boundary: usize,
        take_snaps: &Vec<bool>,
    ) -> (res: (Vec<Option<usize>>, Vec<(usize, BlockKey)>, Vec<usize>))
        requires
            old(self).wf(),
            (g as int) < old(self).caps@.len(),
            (m as int) <= r2@.len(),
            (boundary as int) <= m as int,
            take_snaps@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() && take_snaps@[c] ==>
                old(self).decls@[c].kind == Kind::Overwrite && boundary > 0,
            boundary > 0 ==> (
                boundary >= old(self).block_size
                && (boundary as nat) % (old(self).block_size as nat) == 0
            ),
            old(self).count_new_snaps_from(g, r2@, boundary as int, take_snaps@, 0)
                <= (old(self).caps@[g as int] - old(self).used@[g as int]) as nat,
            old(self).count_new_snaps_from(g, r2@, boundary as int, take_snaps@, 0)
                <= old(self).free_count as nat,
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).ver == old(self).ver,
            final(self).reqs@ == old(self).reqs@,
            final(self).ever@ =~= add_prefixes(old(self).ever@, r2@, m as nat),
            forall|d: int| 1 <= d <= m as int ==> final(self).ever@.contains(r2@.subrange(0, d)),
            Self::spec_commit_snaps_frame(*old(self), *final(self), g, r2@, boundary as int, take_snaps@),
            res.0@.len() == final(self).decls@.len(),
            forall|c: int| 0 <= c < final(self).decls@.len() ==> match #[trigger] res.0@[c] {
                Some(b) => {
                    &&& take_snaps@[c]
                    &&& final(self).decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[b as int].state == BlockState::Shared
                    &&& final(self).blocks@[b as int].group == Some(g)
                    &&& final(self).blocks@[b as int].key.is_some()
                    &&& final(self).blocks@[b as int].key.unwrap().spec_view()
                        == snap_key_spec(final(self).ver as nat, c as nat, r2@, boundary as int)
                }
                None => !take_snaps@[c],
            },
    {
        let was_free = snapshot_free_flags(&self.blocks);
        let ghost pre_ever = *self;
        self.commit_extend_ever(r2, m);
        let ghost post_ever = *self;
        proof {
            pre_ever.lemma_count_new_snaps_same_state(
                self, g, r2@, boundary as int, take_snaps@, 0,
            );
            if boundary > 0 {
                assert(self.ever@.contains(r2@.subrange(0, boundary as int)));
            }
        }
        let snap_blocks = self.commit_alloc_snaps(g, r2, boundary, take_snaps);
        let mut published: Vec<(usize, BlockKey)> = Vec::new();
        let mut protect_read_only: Vec<usize> = Vec::new();
        collect_new_snap_publications(&snap_blocks, &self.blocks, &was_free, &mut published, &mut protect_read_only);
        proof {
            Self::lemma_commit_snaps_frame_ever_eq(
                *old(self), post_ever, *self, g, r2@, boundary as int, take_snaps@,
            );
        }
        (snap_blocks, published, protect_read_only)
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(50)]
    fn commit_finish_branch(
        &mut self,
        r: usize,
        g: usize,
        m: usize,
        reserved: usize,
        written: usize,
        s_top: usize,
        r2: Vec<Token>,
        boundary: usize,
        take_snaps: &Vec<bool>,
        snap_blocks: &Vec<Option<usize>>,
        done: bool,
        published: &mut Vec<(usize, BlockKey)>,
        protect_read_only: &mut Vec<usize>,
    ) -> (res: (Vec<usize>, Ghost<Seq<Vec<Option<usize>>>>, Ghost<Seq<(usize, BlockKey)>>))
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            g == old(self).reqs@[r as int].group,
            old(self).reqs@[r as int].steps@.len() >= 1,
            old(self).reqs@[r as int].steps@[0].forwarded,
            m == old(self).reqs@[r as int].steps@[0].committed_pos,
            s_top == old(self).reqs@[r as int].steps@[0].top,
            r2@ == old(self).reqs@[r as int].steps@[0].out@,
            (reserved as int) == (m as int) + (spec_sum_bounds(
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
            ) as int),
            (written as int) == spec_written_max(
                m as int,
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
            ),
            (written as int) >= spec_dev_n(old(self).reqs@[r as int]),
            m <= reserved,
            (m as int) < r2@.len(),
            done == (r2@.len() >= old(self).max_len as int),
            forall|d: int| 1 <= d <= m as int ==> old(self).ever@.contains(r2@.subrange(0, d)),
            take_snaps@.len() == old(self).decls@.len(),
            snap_blocks@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==> match #[trigger] snap_blocks@[c] {
                Some(b) => {
                    &&& take_snaps@[c]
                    &&& old(self).decls@[c].kind == Kind::Overwrite
                    &&& (b as int) < old(self).blocks@.len()
                    &&& old(self).blocks@[b as int].state == BlockState::Shared
                    &&& old(self).blocks@[b as int].group == Some(g)
                }
                None => !take_snaps@[c],
            },
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Done
                || final(self).reqs@[r as int].state == RequestState::Running,
            forall|rr: int| 0 <= rr < old(self).reqs@.len() && rr != r as int ==>
                final(self).reqs@[rr] == old(self).reqs@[rr],
            Self::spec_commit_plan_lists(
                *old(self), r as int, m as int, reserved as int, r2@, done, res.0@, res.2@,
                old(self).decls@.len() as int, 0,
                if done { old(self).decls@.len() as int } else { 0 },
            ),
            done ==> Self::spec_commit_finish_done_frame(*old(self), *final(self), r as int, g, r2@, res.0@, res.2@),
            !done ==> Self::spec_commit_finish_running_frame(
                *old(self), *final(self), r as int, g, m as int, r2@,
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
                written as int, s_top as int, res.1@, res.0@, res.2@,
            ),
            res.1@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==>
                (#[trigger] res.1@[c])@.len() == old(self).num_indices as int,
            forall|c: int, k: int|
                0 <= c < old(self).decls@.len()
                && old(self).decls@[c].kind == Kind::Append
                && 0 <= k < old(self).num_indices as int ==>
                old(self).commit_append_cell_post(r as int, c, k, m as int, reserved as int, r2@, #[trigger] res.1@[c]@[k]),
            forall|c: int, k: int|
                0 <= c < old(self).decls@.len()
                && old(self).decls@[c].kind == Kind::Overwrite
                && 0 <= k < old(self).num_indices as int ==>
                (#[trigger] res.1@[c]@[k]) == (
                    if take_snaps@[c] && (k + 1) * (old(self).block_size as int) == boundary as int {
                        snap_blocks@[c]
                    } else {
                        old(self).reqs@[r as int].tab@[c]@[k]
                    }
                ),
            forall|i: int| 0 <= i < res.0@.len() ==> {
                let bb = (#[trigger] res.0@[i]) as int;
                0 <= bb < old(self).blocks@.len()
                && old(self).blocks@[bb].state == BlockState::Private
                && old(self).spec_holds(r as int, bb)
            },
            forall|i: int| 0 <= i < res.2@.len() ==> {
                let bb = (#[trigger] res.2@[i]).0 as int;
                0 <= bb < old(self).blocks@.len()
                && old(self).blocks@[bb].state == BlockState::Private
            },
    {
        let (new_tab, to_free, to_publish) = self.commit_plan(
            r, m, reserved, &r2, done, boundary, take_snaps, snap_blocks,
        );
        let ghost new_tab_spec = new_tab@;
        let ghost to_publish_spec = to_publish@;

        append_publish_pairs(&to_publish, published, protect_read_only);

        if done {
            proof {
                assert forall|i: int| 0 <= i < to_publish@.len() implies
                    self.spec_holds(r as int, (#[trigger] to_publish@[i]).0 as int)
                by {
                    let (b, _key) = to_publish@[i];
                    let (cc, kk) = choose|cc: int, kk: int|
                        0 <= cc < self.decls@.len()
                        && self.decls@[cc].kind == Kind::Append
                        && 0 <= kk < self.num_indices as int
                        && self.reqs@[r as int].tab@[cc]@[kk] == Some(b)
                        && (kk + 1) * (self.block_size as int) <= m as int;
                    assert(self.spec_holds_tab(r as int, b as int));
                };
            }
            self.commit_finish_done(r, g, r2, &to_free, &to_publish);
        } else {
            self.commit_finish_running(
                r, g, m, reserved, written, s_top, r2, boundary, take_snaps, snap_blocks,
                new_tab, &to_free, &to_publish,
            );
        }
        (to_free, Ghost(new_tab_spec), Ghost(to_publish_spec))
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(50)]
    fn commit_execute(
        &mut self,
        r: usize,
        g: usize,
        m: usize,
        reserved: usize,
        written: usize,
        s_top: usize,
        r2: Vec<Token>,
        boundary: usize,
        take_snaps: Vec<bool>,
    ) -> (res: (usize, bool, Vec<(usize, BlockKey)>, Vec<usize>, Vec<usize>))
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            g == old(self).reqs@[r as int].group,
            old(self).reqs@[r as int].steps@.len() >= 1,
            old(self).reqs@[r as int].steps@[0].forwarded,
            m == old(self).reqs@[r as int].steps@[0].committed_pos,
            s_top == old(self).reqs@[r as int].steps@[0].top,
            r2@ == old(self).reqs@[r as int].steps@[0].out@,
            (reserved as int) == (m as int) + (spec_sum_bounds(
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
            ) as int),
            (written as int) == spec_written_max(
                m as int,
                old(self).reqs@[r as int].steps@.subrange(1, old(self).reqs@[r as int].steps@.len() as int),
            ),
            (written as int) >= spec_dev_n(old(self).reqs@[r as int]),
            m <= reserved,
            (m as int) < r2@.len(),
            (boundary as int) <= m as int,
            boundary > 0 ==> (
                boundary >= old(self).block_size
                && (boundary as nat) % (old(self).block_size as nat) == 0
            ),
            ({
                let bs = old(self).block_size as int;
                let qb = ((m as int) / bs) * bs;
                boundary as int == (if qb > old(self).reqs@[r as int].steps@[0].base as int { qb } else { 0 })
            }),
            take_snaps@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() && take_snaps@[c] ==>
                old(self).decls@[c].kind == Kind::Overwrite && boundary > 0,
            old(self).count_new_snaps_from(g, r2@, boundary as int, take_snaps@, 0)
                <= (old(self).caps@[g as int] - old(self).used@[g as int]) as nat,
            old(self).count_new_snaps_from(g, r2@, boundary as int, take_snaps@, 0)
                <= old(self).free_count as nat,
        ensures
            final(self).wf(),
            spec_commit(*old(self), *final(self), r, take_snaps@),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Done
                || final(self).reqs@[r as int].state == RequestState::Running,
            forall|rr: int| 0 <= rr < old(self).reqs@.len() && rr != r as int ==>
                final(self).reqs@[rr] == old(self).reqs@[rr],
    {
        let ghost rest = old(self).reqs@[r as int].steps@.subrange(
            1, old(self).reqs@[r as int].steps@.len() as int,
        );
        let (snap_blocks, mut published, mut protect_read_only) =
            self.commit_ever_and_snaps(g, m, &r2, boundary, &take_snaps);
        let ghost mid_snaps = *self;
        let done = r2.len() >= self.max_len;
        let ghost r2_spec = r2@;
        let (to_free, new_tab_spec, to_publish_spec) = self.commit_finish_branch(
            r, g, m, reserved, written, s_top, r2, boundary, &take_snaps, &snap_blocks, done,
            &mut published, &mut protect_read_only,
        );
        proof {
            Self::lemma_commit_priv_facts(*old(self), mid_snaps, r as int);
            Self::lemma_commit_alloc_subset(
                *old(self), mid_snaps, *self, r as int, g, m as int, r2_spec, rest,
                written as int, s_top as int, boundary as int,
                take_snaps@, done, new_tab_spec@, to_free@, to_publish_spec@,
            );
            Self::lemma_commit_room_and_counters(
                *old(self), mid_snaps, *self, g, r2_spec, boundary as int, take_snaps@,
            );
            Self::lemma_commit_proves_spec_core(
                *old(self), mid_snaps, *self,
                r, take_snaps@, snap_blocks@,
                g, m as int, reserved as int, written as int, s_top as int, r2_spec, rest,
                boundary as int, done,
                new_tab_spec@, to_free@, to_publish_spec@,
            );
        }
        let committed_pos = if done { 0 } else { m };
        (committed_pos, done, published, to_free, protect_read_only)
    }

    pub(super) fn commit_inner(
        &mut self,
        r: usize,
        snapshots: &Vec<usize>,
    ) -> (res: Option<(usize, bool, Vec<(usize, BlockKey)>, Vec<usize>, Vec<usize>)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
        ensures
            final(self).wf(),
            res.is_some() ==> exists|take_snaps: Seq<bool>|
                spec_commit(*old(self), *final(self), r, take_snaps),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            final(self).reqs@.len() == old(self).reqs@.len(),
            res.is_some() ==> {
                &&& old(self).reqs@[r as int].state == RequestState::Running
                &&& old(self).reqs@[r as int].steps@.len() >= 1
                &&& old(self).reqs@[r as int].steps@[0].forwarded
                &&& (final(self).reqs@[r as int].state == RequestState::Done
                    || final(self).reqs@[r as int].state == RequestState::Running)
                &&& forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                    final(self).reqs@[r2] == old(self).reqs@[r2]
            },
    {
        let (m, s_top, boundary, r2, reserved, written) = match self.commit_prepare_record(r) {
            Some(v) => v,
            None => return None,
        };
        let take_snaps = match self.build_snap_mask(boundary, snapshots) {
            Some(mask) => mask,
            None => return None,
        };
        if !self.commit_check_snaps(boundary, &take_snaps) {
            return None;
        }
        let g = self.reqs[r].group;
        let new_snaps_cnt = self.commit_count_new_snaps(g, &r2, boundary, &take_snaps);
        if new_snaps_cnt > self.caps[g] - self.used[g] || new_snaps_cnt > self.free_count {
            return None;
        }
        let ghost take_snaps_spec = take_snaps@;
        let out = self.commit_execute(
            r, g, m, reserved, written, s_top, r2, boundary, take_snaps,
        );
        proof {
            assert(spec_commit(*old(self), *self, r, take_snaps_spec));
        }
        Some(out)
    }

}

} // verus!
