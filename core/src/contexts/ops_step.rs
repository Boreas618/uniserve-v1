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
    pub open(super) spec fn reaches_spec(&self, r: int, g: usize, c: int, d: int) -> bool {
        if self.decls@[c].kind == Kind::Append {
            forall|k: int| 0 <= k < d / (self.block_size as int) ==>
                (self.decls@[c].window == 0 || (k + 1) * (self.block_size as int) + (self.decls@[c].window as int) > d) ==>
                self.has_shared_key(
                    g,
                    #[trigger] block_key_spec(
                        self.ver as nat,
                        c as nat,
                        self.decls@[c].by_content,
                        self.reqs@[r].rec@,
                        k,
                        self.block_size as int,
                    ),
                )
        } else {
            d == 0 || self.has_shared_key(
                g,
                snap_key_spec(self.ver as nat, c as nat, self.reqs@[r].rec@, d),
            )
        }
    }

    fn context_reaches(&self, r: usize, g: usize, c: usize, d: usize) -> (res: bool)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            (g as int) < self.caps@.len(),
            (c as int) < self.decls@.len(),
            (d as int) < self.reqs@[r as int].rec@.len(),
            (d as int) < self.max_len as int,
            (d as int) % (self.block_size as int) == 0,
        ensures
            res <==> self.reaches_spec(r as int, g, c as int, d as int),
    {
        let bs = self.block_size;
        if matches!(self.decls[c].kind, Kind::Append) {
            let num_k = d / bs;
            let w = self.decls[c].window;
            let mut k: usize = 0;
            proof {
                assert((num_k as int) * (bs as int) == d as int) by (nonlinear_arith)
                    requires bs >= 1, d >= 0, (d as int) % (bs as int) == 0, num_k as int == (d as int) / (bs as int);
                assert((num_k as int) <= self.num_indices as int) by (nonlinear_arith)
                    requires bs >= 1, (num_k as int) * (bs as int) == d as int,
                        (d as int) < self.max_len as int,
                        (self.num_indices as int) * (bs as int) >= self.max_len as int;
            }
            while k < num_k
                invariant
                    self.wf(),
                    0 <= k <= num_k,
                    (r as int) < self.reqs@.len(),
                    (g as int) < self.caps@.len(),
                    (c as int) < self.decls@.len(),
                    self.decls@[c as int].kind == Kind::Append,
                    w == self.decls@[c as int].window,
                    bs == self.block_size,
                    num_k as int == (d as int) / (bs as int),
                    (num_k as int) * (bs as int) == d as int,
                    (num_k as int) <= self.num_indices as int,
                    (d as int) < self.reqs@[r as int].rec@.len(),
                    forall|kk: int| 0 <= kk < k as int ==>
                        (w == 0 || (kk + 1) * (bs as int) + (w as int) > d as int) ==>
                        self.has_shared_key(
                            g,
                            #[trigger] block_key_spec(
                                self.ver as nat,
                                c as nat,
                                self.decls@[c as int].by_content,
                                self.reqs@[r as int].rec@,
                                kk,
                                bs as int,
                            ),
                        ),
                decreases num_k - k,
            {
                proof {
                    assert(((k as int) + 1) * (bs as int) <= (num_k as int) * (bs as int)) by (nonlinear_arith)
                        requires k < num_k, bs >= 1;
                }
                let end_pos = (k + 1) * bs;
                let in_win = w == 0 || w > d || end_pos > d - w;
                proof {
                    assert(in_win <==> (w == 0 || (end_pos as int) + (w as int) > d as int));
                }
                if in_win {
                    let key = self.make_block_key(c, &self.reqs[r].rec, k);
                    if self.lookup_shared(g, &key).is_none() {
                        proof {
                            assert(!self.reaches_spec(r as int, g, c as int, d as int));
                        }
                        return false;
                    }
                }
                k = k + 1;
            }
            true
        } else {
            if d == 0 {
                return true;
            }
            let key = self.make_snap_key(c, &self.reqs[r].rec, d);
            self.lookup_shared(g, &key).is_some()
        }
    }

    fn all_contexts_reach(&self, r: usize, g: usize, d: usize) -> (res: bool)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            (g as int) < self.caps@.len(),
            (d as int) < self.reqs@[r as int].rec@.len(),
            (d as int) < self.max_len as int,
            (d as int) % (self.block_size as int) == 0,
        ensures
            res <==> forall|c: int| 0 <= c < self.decls@.len() ==> self.reaches_spec(r as int, g, c, d as int),
    {
        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                (r as int) < self.reqs@.len(),
                (g as int) < self.caps@.len(),
                (d as int) < self.reqs@[r as int].rec@.len(),
                (d as int) < self.max_len as int,
                (d as int) % (self.block_size as int) == 0,
                forall|cc: int| 0 <= cc < c as int ==> self.reaches_spec(r as int, g, cc, d as int),
            decreases nc - c,
        {
            if !self.context_reaches(r, g, c, d) {
                return false;
            }
            c = c + 1;
        }
        true
    }

    pub(super) fn count_overwritten(&self) -> (cnt: usize)
        requires
            self.config_wf(),
        ensures
            cnt as nat == count_ow_from(self.decls@, 0),
            cnt <= self.decls@.len(),
    {
        let nc = self.decls.len();
        let mut c: usize = nc;
        let mut cnt: usize = 0;
        while c > 0
            invariant
                0 <= c <= nc,
                nc == self.decls@.len(),
                cnt as nat == count_ow_from(self.decls@, c as int),
                cnt <= nc - c,
            decreases c,
        {
            c = c - 1;
            if matches!(self.decls[c].kind, Kind::Overwrite) {
                cnt = cnt + 1;
            }
        }
        cnt
    }

    fn find_admit_depth(&self, r: usize, g: usize) -> (res: (usize, usize))
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Waiting,
            g == self.reqs@[r as int].group,
        ensures
            res.0 <= self.num_indices,
            (res.1 as int) == (res.0 as int) * (self.block_size as int),
            (res.0 as int) == (res.1 as int) / (self.block_size as int),
            res.1 < self.reqs@[r as int].rec@.len(),
            res.1 < self.max_len,
            forall|c: int| 0 <= c < self.decls@.len() ==>
                #[trigger] self.reaches_spec(r as int, g, c, res.1 as int),
            forall|ck: int|
                0 <= ck < self.num_indices as int
                && ck * (self.block_size as int) < self.reqs@[r as int].rec@.len()
                && #[trigger] spec_all_reach_k(*self, r as int, g, ck)
                ==> ck * (self.block_size as int) <= res.1 as int,
    {
        let rec_len = self.reqs[r].rec.len();
        let bs = self.block_size;
        let ni = self.num_indices;
        let mut best_k: usize = 0;
        let mut cand_k: usize = 0;
        proof {
            lemma_mod_multiples_basic(0int, bs as int);
            assert forall|c: int| 0 <= c < self.decls@.len() implies self.reaches_spec(r as int, g, c, 0) by {};
        }
        while cand_k < ni
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Waiting,
                g == self.reqs@[r as int].group,
                rec_len == self.reqs@[r as int].rec@.len(),
                rec_len < self.max_len,
                bs == self.block_size,
                ni == self.num_indices,
                0 <= best_k <= cand_k,
                0 <= cand_k <= ni,
                (best_k as int) * (bs as int) < rec_len as int,
                forall|c: int| 0 <= c < self.decls@.len() ==>
                    #[trigger] self.reaches_spec(r as int, g, c, (best_k as int) * (bs as int)),
                forall|ck: int|
                    0 <= ck < cand_k as int
                    && ck * (bs as int) < rec_len as int
                    && #[trigger] spec_all_reach_k(*self, r as int, g, ck)
                    ==> ck <= best_k as int,
            decreases ni - cand_k,
        {
            proof {
                assert((cand_k as int) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                    requires cand_k < ni, bs >= 1;
                lemma_mod_multiples_basic(cand_k as int, bs as int);
            }
            let cand = cand_k * bs;
            if cand < rec_len {
                if self.all_contexts_reach(r, g, cand) {
                    best_k = cand_k;
                } else {
                    proof {
                        assert(!spec_all_reach_k(*self, r as int, g, cand_k as int)) by {
                            if spec_all_reach_k(*self, r as int, g, cand_k as int) {
                                assert(self.spec_decls() == self.decls@);
                                assert(cand as int == (cand_k as int) * (self.spec_block_size() as int));
                                assert forall|c: int| 0 <= c < self.decls@.len() implies
                                    self.reaches_spec(r as int, g, c, cand as int)
                                by {};
                            }
                        };
                    }
                }
            }
            cand_k = cand_k + 1;
        }
        let num_k = best_k;
        proof {
            assert((num_k as int) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                requires num_k <= ni, bs >= 1;
        }
        let d = num_k * bs;
        proof {
            lemma_div_multiples_vanish(num_k as int, bs as int);
            assert forall|ck: int|
                0 <= ck < self.num_indices as int
                && ck * (bs as int) < rec_len as int
                && #[trigger] spec_all_reach_k(*self, r as int, g, ck)
            implies ck * (bs as int) <= d as int by {
                assert(ck <= num_k as int);
                assert(ck * (bs as int) <= (num_k as int) * (bs as int)) by (nonlinear_arith)
                    requires ck <= num_k as int, bs >= 1;
            };
        }
        (num_k, d)
    }

    fn build_admit_tab(&self, r: usize, g: usize, num_k: usize, d: usize) -> (new_tab: Vec<Vec<Option<usize>>>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Waiting,
            g == self.reqs@[r as int].group,
            num_k <= self.num_indices,
            d as int == (num_k as int) * (self.block_size as int),
            num_k as int == (d as int) / (self.block_size as int),
            d < self.reqs@[r as int].rec@.len(),
            d < self.max_len,
            forall|cc: int| 0 <= cc < self.decls@.len() ==> self.reaches_spec(r as int, g, cc, d as int),
        ensures
            new_tab@.len() == self.decls@.len(),
            forall|cc: int| 0 <= cc < self.decls@.len() ==> (#[trigger] new_tab@[cc])@.len() == self.num_indices as int,
            forall|cc: int| 0 <= cc < self.decls@.len() && self.decls@[cc].kind == Kind::Append ==> {
                &&& forall|k: int| 0 <= k < self.num_indices as int ==>
                    match #[trigger] new_tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < self.blocks@.len()
                            &&& self.blocks@[b as int].state == BlockState::Shared
                            &&& self.blocks@[b as int].group == Some(g)
                            &&& (k + 1) * (self.block_size as int) <= d as int
                            &&& forall|j: int| 0 <= j < self.block_size as int ==>
                                (#[trigger] self.blocks@[b as int].val@[j]) == Some(pos_content(
                                    self.ver as nat,
                                    cc as nat,
                                    self.decls@[cc].by_content,
                                    self.reqs@[r as int].rec@,
                                    k * (self.block_size as int) + j,
                                ))
                        }
                        None => true,
                    }
                &&& forall|k: int| 0 <= k < num_k as int &&
                    (self.decls@[cc].window == 0 || (k + 1) * (self.block_size as int) + (self.decls@[cc].window as int) > d as int) ==>
                    (#[trigger] new_tab@[cc]@[k]).is_some()
                &&& forall|k: int| 0 <= k < self.num_indices as int ==> {
                    let cell = #[trigger] new_tab@[cc]@[k];
                    if (k + 1) * (self.block_size as int) <= d as int
                        && (self.decls@[cc].window == 0
                            || (k + 1) * (self.block_size as int) + (self.decls@[cc].window as int) > d as int)
                    {
                        match cell {
                            Some(b) => spec_shared_matches(
                                *self,
                                g,
                                b,
                                block_key_spec(
                                    self.ver as nat,
                                    cc as nat,
                                    self.decls@[cc].by_content,
                                    self.reqs@[r as int].rec@,
                                    k,
                                    self.block_size as int,
                                ),
                            ),
                            None => false,
                        }
                    } else {
                        cell.is_none()
                    }
                }
            },
            forall|cc: int| 0 <= cc < self.decls@.len() && self.decls@[cc].kind == Kind::Overwrite ==>
                forall|k: int| 0 <= k < self.num_indices as int ==> {
                    let cell = #[trigger] new_tab@[cc]@[k];
                    &&& match cell {
                        Some(b) => {
                            &&& (b as int) < self.blocks@.len()
                            &&& self.blocks@[b as int].state == BlockState::Shared
                            &&& self.blocks@[b as int].group == Some(g)
                        }
                        None => true,
                    }
                    &&& if d > 0 && (k + 1) * (self.block_size as int) == d as int {
                        match cell {
                            Some(b) => spec_shared_matches(
                                *self,
                                g,
                                b,
                                snap_key_spec(self.ver as nat, cc as nat, self.reqs@[r as int].rec@, d as int),
                            ),
                            None => false,
                        }
                    } else {
                        cell.is_none()
                    }
                },
    {
        let bs = self.block_size;
        let ni = self.num_indices;
        let nc = self.decls.len();
        let mut new_tab = Self::empty_tab(nc, ni);

        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Waiting,
                g == self.reqs@[r as int].group,
                d < self.reqs@[r as int].rec@.len(),
                d < self.max_len,
                num_k <= ni,
                d as int == (num_k as int) * (bs as int),
                num_k as int == (d as int) / (bs as int),
                forall|cc: int| 0 <= cc < nc as int ==> self.reaches_spec(r as int, g, cc, d as int),
                new_tab@.len() == nc as int,
                forall|cc: int| 0 <= cc < nc as int ==> (#[trigger] new_tab@[cc])@.len() == ni as int,
                forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Append ==> {
                    &&& forall|k: int| 0 <= k < ni as int ==>
                        match #[trigger] new_tab@[cc]@[k] {
                            Some(b) => {
                                &&& (b as int) < self.blocks@.len()
                                &&& self.blocks@[b as int].state == BlockState::Shared
                                &&& self.blocks@[b as int].group == Some(g)
                                &&& (k + 1) * (bs as int) <= d as int
                                &&& forall|j: int| 0 <= j < bs as int ==>
                                    (#[trigger] self.blocks@[b as int].val@[j]) == Some(pos_content(
                                        self.ver as nat,
                                        cc as nat,
                                        self.decls@[cc].by_content,
                                        self.reqs@[r as int].rec@,
                                        k * (bs as int) + j,
                                    ))
                            }
                            None => true,
                        }
                    &&& forall|k: int| 0 <= k < num_k as int &&
                        (self.decls@[cc].window == 0 || (k + 1) * (bs as int) + (self.decls@[cc].window as int) > d as int) ==>
                        (#[trigger] new_tab@[cc]@[k]).is_some()
                    &&& forall|k: int| 0 <= k < ni as int ==> {
                        let cell = #[trigger] new_tab@[cc]@[k];
                        if (k + 1) * (bs as int) <= d as int
                            && (self.decls@[cc].window == 0
                                || (k + 1) * (bs as int) + (self.decls@[cc].window as int) > d as int)
                        {
                            match cell {
                                Some(b) => spec_shared_matches(
                                    *self,
                                    g,
                                    b,
                                    block_key_spec(
                                        self.ver as nat,
                                        cc as nat,
                                        self.decls@[cc].by_content,
                                        self.reqs@[r as int].rec@,
                                        k,
                                        bs as int,
                                    ),
                                ),
                                None => false,
                            }
                        } else {
                            cell.is_none()
                        }
                    }
                },
                forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Overwrite ==>
                    forall|k: int| 0 <= k < ni as int ==> {
                        let cell = #[trigger] new_tab@[cc]@[k];
                        &&& match cell {
                            Some(b) => {
                                &&& (b as int) < self.blocks@.len()
                                &&& self.blocks@[b as int].state == BlockState::Shared
                                &&& self.blocks@[b as int].group == Some(g)
                            }
                            None => true,
                        }
                        &&& if d > 0 && (k + 1) * (bs as int) == d as int {
                            match cell {
                                Some(b) => spec_shared_matches(
                                    *self,
                                    g,
                                    b,
                                    snap_key_spec(self.ver as nat, cc as nat, self.reqs@[r as int].rec@, d as int),
                                ),
                                None => false,
                            }
                        } else {
                            cell.is_none()
                        }
                    },
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let w = self.decls[c].window;
                let mut row: Vec<Option<usize>> = Vec::new();
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.wf(),
                        0 <= k <= ni,
                        0 <= c < nc,
                        (r as int) < self.reqs@.len(),
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        bs == self.block_size,
                        self.decls@[c as int].kind == Kind::Append,
                        w == self.decls@[c as int].window,
                        self.reaches_spec(r as int, g, c as int, d as int),
                        d < self.reqs@[r as int].rec@.len(),
                        num_k <= ni,
                        d as int == (num_k as int) * (bs as int),
                        num_k as int == (d as int) / (bs as int),
                        row@.len() == k as int,
                        forall|kk: int| 0 <= kk < k as int ==>
                            match #[trigger] row@[kk] {
                                Some(b) => {
                                    &&& (b as int) < self.blocks@.len()
                                    &&& self.blocks@[b as int].state == BlockState::Shared
                                    &&& self.blocks@[b as int].group == Some(g)
                                    &&& (kk + 1) * (bs as int) <= d as int
                                    &&& forall|j: int| 0 <= j < bs as int ==>
                                        (#[trigger] self.blocks@[b as int].val@[j]) == Some(pos_content(
                                            self.ver as nat,
                                            c as nat,
                                            self.decls@[c as int].by_content,
                                            self.reqs@[r as int].rec@,
                                            kk * (bs as int) + j,
                                        ))
                                }
                                None => true,
                            },
                        forall|kk: int| 0 <= kk < k as int && kk < num_k as int &&
                            (w == 0 || (kk + 1) * (bs as int) + (w as int) > d as int) ==>
                            (#[trigger] row@[kk]).is_some(),
                        forall|kk: int| 0 <= kk < k as int ==> {
                            let cell = #[trigger] row@[kk];
                            if (kk + 1) * (bs as int) <= d as int
                                && (w == 0 || (kk + 1) * (bs as int) + (w as int) > d as int)
                            {
                                match cell {
                                    Some(b) => spec_shared_matches(
                                        *self,
                                        g,
                                        b,
                                        block_key_spec(
                                            self.ver as nat,
                                            c as nat,
                                            self.decls@[c as int].by_content,
                                            self.reqs@[r as int].rec@,
                                            kk,
                                            bs as int,
                                        ),
                                    ),
                                    None => false,
                                }
                            } else {
                                cell.is_none()
                            }
                        },
                    decreases ni - k,
                {
                    if k < num_k {
                        proof {
                            assert(((k as int) + 1) * (bs as int) <= d as int) by (nonlinear_arith)
                                requires k < num_k, bs >= 1, d as int == (num_k as int) * (bs as int);
                        }
                        let end_pos = (k + 1) * bs;
                        let in_win = w == 0 || w > d || end_pos > d - w;
                        if in_win {
                            let key = self.make_block_key(c, &self.reqs[r].rec, k);
                            let found = self.lookup_shared(g, &key);
                            proof {
                                assert(found.is_some());
                                let b = found.unwrap();
                                assert(spec_shared_matches(
                                    *self,
                                    g,
                                    b,
                                    block_key_spec(
                                        self.ver as nat,
                                        c as nat,
                                        self.decls@[c as int].by_content,
                                        self.reqs@[r as int].rec@,
                                        k as int,
                                        bs as int,
                                    ),
                                ));
                                lemma_block_key_content_match(
                                    self.ver as nat,
                                    c as nat,
                                    self.decls@[c as int].by_content,
                                    self.reqs@[r as int].rec@,
                                    k as int,
                                    bs as int,
                                );
                                assert(self.blocks@[b as int].val@ =~= key_content(key.spec_view(), bs as nat));
                            }
                            row.push(found);
                        } else {
                            row.push(None);
                        }
                    } else {
                        proof {
                            assert(((k as int) + 1) * (bs as int) > d as int) by (nonlinear_arith)
                                requires k >= num_k, bs >= 1, d as int == (num_k as int) * (bs as int);
                        }
                        row.push(None);
                    }
                    k = k + 1;
                }
                new_tab.set(c, row);
            } else {
                let mut row: Vec<Option<usize>> = Vec::new();
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.wf(),
                        0 <= k <= ni,
                        0 <= c < nc,
                        (r as int) < self.reqs@.len(),
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        bs == self.block_size,
                        self.decls@[c as int].kind == Kind::Overwrite,
                        self.reaches_spec(r as int, g, c as int, d as int),
                        d < self.reqs@[r as int].rec@.len(),
                        num_k <= ni,
                        d as int == (num_k as int) * (bs as int),
                        num_k as int == (d as int) / (bs as int),
                        row@.len() == k as int,
                        forall|kk: int| 0 <= kk < k as int ==> {
                            let cell = #[trigger] row@[kk];
                            &&& match cell {
                                Some(b) => {
                                    &&& (b as int) < self.blocks@.len()
                                    &&& self.blocks@[b as int].state == BlockState::Shared
                                    &&& self.blocks@[b as int].group == Some(g)
                                }
                                None => true,
                            }
                            &&& if d > 0 && (kk + 1) * (bs as int) == d as int {
                                match cell {
                                    Some(b) => spec_shared_matches(
                                        *self,
                                        g,
                                        b,
                                        snap_key_spec(self.ver as nat, c as nat, self.reqs@[r as int].rec@, d as int),
                                    ),
                                    None => false,
                                }
                            } else {
                                cell.is_none()
                            }
                        },
                    decreases ni - k,
                {
                    if d > 0 && k + 1 == num_k {
                        let key = self.make_snap_key(c, &self.reqs[r].rec, d);
                        let found = self.lookup_shared(g, &key);
                        proof {
                            assert(found.is_some());
                            let b = found.unwrap();
                            assert(spec_shared_matches(
                                *self,
                                g,
                                b,
                                snap_key_spec(self.ver as nat, c as nat, self.reqs@[r as int].rec@, d as int),
                            ));
                        }
                        row.push(found);
                    } else {
                        proof {
                            if d > 0 && ((k as int) + 1) * (bs as int) == d as int {
                                assert((k as int) + 1 == num_k as int) by (nonlinear_arith)
                                    requires bs >= 1, d as int == (num_k as int) * (bs as int),
                                        ((k as int) + 1) * (bs as int) == d as int;
                            }
                        }
                        row.push(None);
                    }
                    k = k + 1;
                }
                new_tab.set(c, row);
            }
            c = c + 1;
        }
        new_tab
    }

    fn alloc_admit_live(&mut self, r: usize, g: usize, d: usize) -> (new_live: Vec<Option<usize>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            g == old(self).reqs@[r as int].group,
            d < old(self).reqs@[r as int].rec@.len(),
            d < old(self).max_len,
            old(self).used@[g as int] as nat + count_ow_from(old(self).decls@, 0) <= old(self).caps@[g as int] as nat,
            old(self).free_count as nat >= count_ow_from(old(self).decls@, 0),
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
            forall|b: int| 0 <= b < old(self).blocks@.len() && (#[trigger] final(self).blocks@[b]) != old(self).blocks@[b] ==>
                exists|cc: int| 0 <= cc < final(self).decls@.len() && new_live@[cc] == Some(b as usize),
            new_live@.len() == final(self).decls@.len(),
            forall|cc: int| 0 <= cc < final(self).decls@.len() && final(self).decls@[cc].kind == Kind::Append ==>
                new_live@[cc].is_none(),
            forall|cc: int| 0 <= cc < final(self).decls@.len() && final(self).decls@[cc].kind == Kind::Overwrite ==>
                match #[trigger] new_live@[cc] {
                    Some(lb) => {
                        &&& (lb as int) < final(self).blocks@.len()
                        &&& old(self).blocks@[lb as int].state == BlockState::Free
                        &&& final(self).blocks@[lb as int].state == BlockState::Private
                        &&& final(self).blocks@[lb as int].group == Some(g)
                        &&& final(self).blocks@[lb as int].val@ =~= live_val_seq(
                            final(self).block_size as nat,
                            state_at(final(self).ver as nat, cc as nat, final(self).reqs@[r as int].rec@, d as int),
                        )
                        &&& final(self).blocks@[lb as int].val@[0] == Some(state_at(final(self).ver as nat, cc as nat, final(self).reqs@[r as int].rec@, d as int))
                        &&& forall|r2: int| 0 <= r2 < final(self).reqs@.len() ==> !final(self).spec_holds(r2, lb as int)
                    }
                    None => false,
                },
            forall|c1: int, c2: int|
                0 <= c1 < final(self).decls@.len() && 0 <= c2 < final(self).decls@.len() && c1 != c2 ==>
                    ((#[trigger] new_live@[c1]).is_some() ==> #[trigger] new_live@[c2] != new_live@[c1]),
    {
        let bs = self.block_size;
        let nc = self.decls.len();
        let ghost pre_alloc_blocks = self.blocks@;
        let mut new_live: Vec<Option<usize>> = Vec::new();
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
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
                self.blocks@.len() == pre_alloc_blocks.len(),
                pre_alloc_blocks == old(self).blocks@,
                g == self.reqs@[r as int].group,
                d < self.reqs@[r as int].rec@.len(),
                d < self.max_len,
                self.used@[g as int] as nat + count_ow_from(self.decls@, c as int) <= self.caps@[g as int] as nat,
                self.free_count as nat >= count_ow_from(self.decls@, c as int),
                forall|b: int| 0 <= b < pre_alloc_blocks.len() && pre_alloc_blocks[b].state != BlockState::Free ==>
                    self.blocks@[b] == pre_alloc_blocks[b],
                forall|b: int| 0 <= b < pre_alloc_blocks.len() && (#[trigger] self.blocks@[b]) != pre_alloc_blocks[b] ==>
                    exists|cc: int| 0 <= cc < c as int && new_live@[cc] == Some(b as usize),
                new_live@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Append ==>
                    new_live@[cc].is_none(),
                forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Overwrite ==>
                    match #[trigger] new_live@[cc] {
                        Some(lb) => {
                            &&& (lb as int) < self.blocks@.len()
                            &&& pre_alloc_blocks[lb as int].state == BlockState::Free
                            &&& self.blocks@[lb as int].state == BlockState::Private
                            &&& self.blocks@[lb as int].group == Some(g)
                            &&& self.blocks@[lb as int].val@ =~= live_val_seq(
                                bs as nat,
                                state_at(self.ver as nat, cc as nat, self.reqs@[r as int].rec@, d as int),
                            )
                            &&& self.blocks@[lb as int].val@[0] == Some(state_at(self.ver as nat, cc as nat, self.reqs@[r as int].rec@, d as int))
                            &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, lb as int)
                        }
                        None => false,
                    },
                forall|c1: int, c2: int|
                    0 <= c1 < c as int && 0 <= c2 < c as int && c1 != c2 ==>
                        ((#[trigger] new_live@[c1]).is_some() ==> #[trigger] new_live@[c2] != new_live@[c1]),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Overwrite) {
                let ghost pre = *self;
                let ghost lval = live_val_seq(bs as nat, state_at(self.ver as nat, c as nat, self.reqs@[r as int].rec@, d as int));
                let lb = self.alloc_private_block(g, Ghost(lval));
                proof {
                    assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, lb as int) by {
                        assert(!pre.spec_holds(r2, lb as int));
                        assert(self.spec_holds(r2, lb as int) == pre.spec_holds(r2, lb as int));
                    };
                    assert forall|cc: int| 0 <= cc < c as int implies new_live@[cc] != Some(lb) by {
                        if new_live@[cc] == Some(lb) {
                            assert(self.decls@[cc].kind == Kind::Overwrite);
                        }
                    };
                    assert forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Overwrite implies
                        match #[trigger] new_live@[cc] {
                            Some(lb2) => {
                                &&& (lb2 as int) < self.blocks@.len()
                                &&& pre_alloc_blocks[lb2 as int].state == BlockState::Free
                                &&& self.blocks@[lb2 as int].state == BlockState::Private
                                &&& self.blocks@[lb2 as int].group == Some(g)
                                &&& self.blocks@[lb2 as int].val@ =~= live_val_seq(
                                    bs as nat,
                                    state_at(self.ver as nat, cc as nat, self.reqs@[r as int].rec@, d as int),
                                )
                                &&& self.blocks@[lb2 as int].val@[0] == Some(state_at(self.ver as nat, cc as nat, self.reqs@[r as int].rec@, d as int))
                                &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, lb2 as int)
                            }
                            None => false,
                        }
                    by {
                        let lb2 = new_live@[cc].unwrap();
                        assert(lb2 != lb);
                        assert(self.blocks@[lb2 as int] == pre.blocks@[lb2 as int]);
                        assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, lb2 as int) by {
                            assert(!pre.spec_holds(r2, lb2 as int));
                            assert(self.spec_holds(r2, lb2 as int) == pre.spec_holds(r2, lb2 as int));
                        };
                    };
                }
                let ghost prev_new_live = new_live@;
                new_live.push(Some(lb));
                proof {
                    assert forall|b: int| 0 <= b < pre_alloc_blocks.len() && (#[trigger] self.blocks@[b]) != pre_alloc_blocks[b]
                    implies exists|cc: int| 0 <= cc < (c as int) + 1 && new_live@[cc] == Some(b as usize) by {
                        if b == lb as int {
                            assert(new_live@[c as int] == Some(b as usize));
                        } else {
                            assert(self.blocks@[b] == pre.blocks@[b]);
                            assert(pre.blocks@[b] != pre_alloc_blocks[b]);
                            let cc = choose|cc: int| 0 <= cc < c as int && prev_new_live[cc] == Some(b as usize);
                            assert(new_live@[cc] == prev_new_live[cc]);
                            assert(0 <= cc < (c as int) + 1 && new_live@[cc] == Some(b as usize));
                        }
                    };
                }
            } else {
                let ghost prev_new_live = new_live@;
                new_live.push(None);
                proof {
                    assert forall|b: int| 0 <= b < pre_alloc_blocks.len() && (#[trigger] self.blocks@[b]) != pre_alloc_blocks[b]
                    implies exists|cc: int| 0 <= cc < (c as int) + 1 && new_live@[cc] == Some(b as usize) by {
                        let cc = choose|cc: int| 0 <= cc < c as int && prev_new_live[cc] == Some(b as usize);
                        assert(new_live@[cc] == prev_new_live[cc]);
                        assert(0 <= cc < (c as int) + 1 && new_live@[cc] == Some(b as usize));
                    };
                }
            }
            c = c + 1;
        }
        new_live
    }

    proof fn lemma_admit_step_inv(old_m: &Self, new_m: &Self, r: int, num_k: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.reqs@[r].steps@.len() == 0,
            new_m.reqs@[r].n as int == num_k * (new_m.block_size as int),
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_bound == old_m.max_bound,
            new_m.num_indices == old_m.num_indices,
        ensures
            new_m.step_inv(),
    {
        reveal(Contexts::step_inv);
        let bs = new_m.block_size as int;
        let d = new_m.reqs@[r].n as int;
        assert(spec_sum_bounds(new_m.reqs@[r].steps@) == 0);
        assert(spec_upper(new_m.reqs@[r]) == d);
        assert forall|k: int| 0 <= k < new_m.num_indices as int implies !step_index(k, d, d, bs) by {
            assert(!(k * bs < d && (k + 1) * bs > d)) by (nonlinear_arith)
                requires bs >= 1, d == num_k * bs;
        };
    }

    proof fn lemma_admit_content_inv(
        old_m: &Self,
        new_m: &Self,
        r: int,
        g: usize,
        d: int,
        pre_alloc_blocks: Seq<Block>,
    )
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n as int == d,
            new_m.reqs@[r].steps@.len() == 0,
            d < new_m.max_len as int,
            pre_alloc_blocks.len() == new_m.blocks@.len(),
            forall|b: int| 0 <= b < pre_alloc_blocks.len() && pre_alloc_blocks[b].state != BlockState::Free ==>
                new_m.blocks@[b] == pre_alloc_blocks[b],
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Append ==>
                forall|k: int| 0 <= k < new_m.num_indices as int ==>
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& pre_alloc_blocks[b as int].state == BlockState::Shared
                            &&& forall|j: int| 0 <= j < new_m.block_size as int ==>
                                (#[trigger] pre_alloc_blocks[b as int].val@[j]) == Some(pos_content(
                                    new_m.ver as nat,
                                    cc as nat,
                                    new_m.decls@[cc].by_content,
                                    new_m.reqs@[r].rec@,
                                    k * (new_m.block_size as int) + j,
                                ))
                        }
                        None => true,
                    },
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Overwrite ==>
                match #[trigger] new_m.reqs@[r].live@[cc] {
                    Some(lb) => {
                        &&& (lb as int) < new_m.blocks@.len()
                        &&& new_m.blocks@[lb as int].val@[0] == Some(state_at(
                            new_m.ver as nat,
                            cc as nat,
                            new_m.reqs@[r].rec@,
                            d,
                        ))
                    }
                    None => false,
                },
        ensures
            new_m.content_inv(),
    {
        reveal(Contexts::content_inv);
        let bs = new_m.block_size;
        let ni = new_m.num_indices;
        assert(spec_ran_count(new_m.reqs@[r].steps@) == 0);
        assert(spec_dev_n(new_m.reqs@[r]) == d);
        assert(spec_dev_rec(new_m.reqs@[r]) == new_m.reqs@[r].rec@);
        assert forall|cc: int, i: int|
            0 <= cc < new_m.decls@.len()
            && new_m.decls@[cc].kind == Kind::Append
            && 0 <= i < d
        implies match #[trigger] new_m.reqs@[r].tab@[cc]@[block_of(i, bs as int)] {
            Some(b) => new_m.blocks@[b as int].val@[slot_of(i, bs as int)]
                == Some(pos_content(new_m.ver as nat, cc as nat, new_m.decls@[cc].by_content, new_m.reqs@[r].rec@, i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs as int, new_m.max_len as int, ni as int);
            let k = block_of(i, bs as int);
            let j = slot_of(i, bs as int);
            assert(k * (bs as int) + j == i);
            if let Some(b) = new_m.reqs@[r].tab@[cc]@[k] {
                assert(pre_alloc_blocks[b as int].state == BlockState::Shared);
                assert(new_m.blocks@[b as int] == pre_alloc_blocks[b as int]);
            }
        };
    }

    proof fn lemma_admit_retained_inv(old_m: &Self, new_m: &Self, r: int, num_k: int, d: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n as int == d,
            0 <= num_k <= new_m.num_indices as int,
            d == num_k * (new_m.block_size as int),
            d < new_m.max_len as int,
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Append ==>
                forall|k: int| 0 <= k < num_k &&
                    (new_m.decls@[cc].window == 0
                        || (k + 1) * (new_m.block_size as int) + (new_m.decls@[cc].window as int) > d) ==>
                    (#[trigger] new_m.reqs@[r].tab@[cc]@[k]).is_some(),
        ensures
            new_m.retained_inv(),
    {
        reveal(Contexts::retained_inv);
        let bs = new_m.block_size;
        let ni = new_m.num_indices;
        assert forall|cc: int, i: int|
            0 <= cc < new_m.decls@.len()
            && new_m.decls@[cc].kind == Kind::Append
            && 0 <= i < d
            && reads_pos(new_m.decls@[cc].window as nat, d as nat, i as nat)
        implies (#[trigger] new_m.reqs@[r].tab@[cc]@[block_of(i, bs as int)]).is_some() by {
            lemma_div_mod_bounds(i, bs as int, new_m.max_len as int, ni as int);
            let k = block_of(i, bs as int);
            assert(k < num_k) by (nonlinear_arith)
                requires i < d, d == num_k * (bs as int), bs >= 1, k * (bs as int) <= i;
            assert(i + 1 <= (k + 1) * (bs as int));
        };
    }

    proof fn lemma_admit_priv_unique(
        old_m: &Self,
        new_m: &Self,
        r: int,
        pre_alloc_blocks: Seq<Block>,
    )
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.num_indices == old_m.num_indices,
            pre_alloc_blocks.len() == new_m.blocks@.len(),
            forall|b: int| 0 <= b < pre_alloc_blocks.len() && pre_alloc_blocks[b].state != BlockState::Free ==>
                new_m.blocks@[b] == pre_alloc_blocks[b],
            forall|cc: int, k: int|
                0 <= cc < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                    Some(b) => (b as int) < new_m.blocks@.len() && pre_alloc_blocks[b as int].state == BlockState::Shared,
                    None => true,
                },
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Append ==>
                new_m.reqs@[r].live@[cc].is_none(),
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Overwrite ==>
                match #[trigger] new_m.reqs@[r].live@[cc] {
                    Some(lb) => {
                        &&& (lb as int) < new_m.blocks@.len()
                        &&& new_m.blocks@[lb as int].state == BlockState::Private
                        &&& forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, lb as int)
                    }
                    None => false,
                },
            forall|c1: int, c2: int|
                0 <= c1 < new_m.decls@.len() && 0 <= c2 < new_m.decls@.len() && c1 != c2 ==>
                    ((#[trigger] new_m.reqs@[r].live@[c1]).is_some()
                        ==> #[trigger] new_m.reqs@[r].live@[c2] != new_m.reqs@[r].live@[c1]),
        ensures
            new_m.priv_unique(),
    {
        reveal(Contexts::priv_unique);
        let nc = new_m.decls@.len();
        let ni = new_m.num_indices as int;
        assert forall|r2: int, b: int|
            0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len()
        implies new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b) by {};
        assert forall|b: int| 0 <= b < new_m.blocks@.len()
            && new_m.blocks@[b].state == BlockState::Private
            && new_m.spec_holds(r, b)
        implies forall|r2: int| 0 <= r2 < new_m.reqs@.len() && r2 != r ==> !new_m.spec_holds(r2, b) by {
            if new_m.spec_holds_tab(r, b) {
                let (cc, kk) = choose|cc: int, kk: int|
                    0 <= cc < nc && 0 <= kk < ni && new_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize);
                assert(pre_alloc_blocks[b].state == BlockState::Shared);
                assert(new_m.blocks@[b] == pre_alloc_blocks[b]);
                assert(new_m.blocks@[b].state == BlockState::Shared);
            } else {
                let cc = choose|cc: int| 0 <= cc < nc && new_m.reqs@[r].live@[cc] == Some(b as usize);
                assert(new_m.decls@[cc].kind == Kind::Overwrite);
            }
        };
        assert forall|c1: int, c2: int, k1: int, k2: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
        implies match #[trigger] new_m.reqs@[r].tab@[c1]@[k1] {
            Some(b) => (#[trigger] new_m.reqs@[r].tab@[c2]@[k2] == Some(b)
                && (b as int) < new_m.blocks@.len()
                && new_m.blocks@[b as int].state == BlockState::Private)
                ==> (c1 == c2 && k1 == k2),
            None => true,
        } by {
            if let Some(b) = new_m.reqs@[r].tab@[c1]@[k1] {
                assert(pre_alloc_blocks[b as int].state == BlockState::Shared);
                assert(new_m.blocks@[b as int] == pre_alloc_blocks[b as int]);
            }
        };
        assert forall|c1: int, c2: int, k: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
        implies match #[trigger] new_m.reqs@[r].live@[c1] {
            Some(b) => #[trigger] new_m.reqs@[r].tab@[c2]@[k] != Some(b),
            None => true,
        } by {
            if let Some(b) = new_m.reqs@[r].live@[c1] {
                if new_m.reqs@[r].tab@[c2]@[k] == Some(b) {
                    assert(pre_alloc_blocks[b as int].state == BlockState::Shared);
                    assert(new_m.blocks@[b as int] == pre_alloc_blocks[b as int]);
                    assert(new_m.blocks@[b as int].state == BlockState::Shared);
                }
            }
        };
    }

    proof fn lemma_admit_proves_spec(
        old_m: Contexts,
        pre_set: Contexts,
        new_m: Contexts,
        r: usize,
        num_k: usize,
        d: usize,
    )
        requires
            old_m.wf(),
            pre_set.wf(),
            new_m.wf(),
            (r as int) < old_m.reqs@.len(),
            old_m.reqs@[r as int].state == RequestState::Waiting,
            old_m.reqs@[r as int].steps@.len() == 0,
            spec_same_config(old_m, pre_set),
            spec_same_config(pre_set, new_m),
            pre_set.ver == old_m.ver,
            new_m.ver == old_m.ver,
            pre_set.ever == old_m.ever,
            new_m.ever == old_m.ever,
            pre_set.reqs@ == old_m.reqs@,
            new_m.blocks@ == pre_set.blocks@,
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r as int ==>
                new_m.reqs@[rr] == old_m.reqs@[rr],
            ({
                let g = old_m.reqs@[r as int].group;
                let rec = old_m.reqs@[r as int].rec@;
                let bs = old_m.block_size as int;
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                &&& old_m.used@[g as int] as nat + count_ow_from(old_m.decls@, 0) <= old_m.caps@[g as int] as nat
                &&& old_m.free_count as nat >= count_ow_from(old_m.decls@, 0)
                &&& num_k <= old_m.num_indices
                &&& d as int == (num_k as int) * bs
                &&& (d as int) < rec.len()
                &&& (d as int) < old_m.max_len as int
                &&& forall|c: int| 0 <= c < nc ==> #[trigger] old_m.reaches_spec(r as int, g, c, d as int)
                &&& forall|ck: int|
                    0 <= ck < ni && ck * bs < rec.len() && #[trigger] spec_all_reach_k(old_m, r as int, g, ck)
                    ==> ck * bs <= d as int
                &&& new_m.reqs@[r as int].state == RequestState::Running
                &&& new_m.reqs@[r as int].rec@ == rec
                &&& new_m.reqs@[r as int].n == d
                &&& new_m.reqs@[r as int].group == g
                &&& new_m.reqs@[r as int].steps@.len() == 0
                &&& new_m.reqs@[r as int].tab@.len() == nc
                &&& new_m.reqs@[r as int].live@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_m.reqs@[r as int].tab@[c])@.len() == ni
                &&& forall|c: int, k: int| 0 <= c < nc && old_m.decls@[c].kind == Kind::Append && 0 <= k < ni ==> {
                    let cell = #[trigger] new_m.reqs@[r as int].tab@[c]@[k];
                    if (k + 1) * bs <= d as int
                        && (old_m.decls@[c].window == 0 || (k + 1) * bs + (old_m.decls@[c].window as int) > d as int)
                    {
                        match cell {
                            Some(b) => spec_shared_matches(old_m, g, b, block_key_spec(old_m.ver as nat, c as nat, old_m.decls@[c].by_content, rec, k, bs)),
                            None => false,
                        }
                    } else {
                        cell.is_none()
                    }
                }
                &&& forall|c: int, k: int| 0 <= c < nc && old_m.decls@[c].kind == Kind::Overwrite && 0 <= k < ni ==> {
                    let cell = #[trigger] new_m.reqs@[r as int].tab@[c]@[k];
                    if d > 0 && (k + 1) * bs == d as int {
                        match cell {
                            Some(b) => spec_shared_matches(old_m, g, b, snap_key_spec(old_m.ver as nat, c as nat, rec, d as int)),
                            None => false,
                        }
                    } else {
                        cell.is_none()
                    }
                }
                &&& forall|c: int| 0 <= c < nc && old_m.decls@[c].kind == Kind::Append ==>
                    new_m.reqs@[r as int].live@[c].is_none()
                &&& forall|c: int| 0 <= c < nc && old_m.decls@[c].kind == Kind::Overwrite ==>
                    match #[trigger] new_m.reqs@[r as int].live@[c] {
                        Some(lb) => {
                            &&& (lb as int) < new_m.blocks@.len()
                            &&& old_m.blocks@[lb as int].state == BlockState::Free
                            &&& new_m.blocks@[lb as int].state == BlockState::Private
                            &&& new_m.blocks@[lb as int].group == Some(g)
                            &&& new_m.blocks@[lb as int].val@ =~= live_val_seq(bs as nat, state_at(old_m.ver as nat, c as nat, rec, d as int))
                        }
                        None => false,
                    }
                &&& forall|c1: int, c2: int|
                    0 <= c1 < nc && 0 <= c2 < nc && c1 != c2 ==>
                    ((#[trigger] new_m.reqs@[r as int].live@[c1]).is_some()
                        ==> #[trigger] new_m.reqs@[r as int].live@[c2] != new_m.reqs@[r as int].live@[c1])
                &&& forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.blocks@[b].state != BlockState::Free ==>
                    new_m.blocks@[b] == old_m.blocks@[b]
                &&& forall|b: int| 0 <= b < old_m.blocks@.len() && (#[trigger] new_m.blocks@[b]) != old_m.blocks@[b] ==>
                    exists|cc: int| 0 <= cc < nc && new_m.reqs@[r as int].live@[cc] == Some(b as usize)
            }),
        ensures
            spec_admit(old_m, new_m, r),
    {
        let g = old_m.reqs@[r as int].group;
        let nc = old_m.decls@.len() as int;
        let bs = old_m.block_size as int;
        assert forall|b: int| 0 <= b < old_m.blocks@.len()
            && old_m.blocks@[b].state == BlockState::Free
            && new_m.blocks@[b].state != BlockState::Free
        implies pre_set.blocks@[b].state != BlockState::Free && pre_set.blocks@[b].group == Some(g) by {
            assert(new_m.blocks@[b] != old_m.blocks@[b]);
            let cc = choose|cc: int| 0 <= cc < nc && new_m.reqs@[r as int].live@[cc] == Some(b as usize);
            if old_m.decls@[cc].kind == Kind::Append {
                assert(new_m.reqs@[r as int].live@[cc].is_none());
            } else {
                assert(old_m.decls@[cc].kind == Kind::Overwrite);
            }
        };
        lemma_alloc_phase_implies_room(old_m, pre_set, new_m, g as int);
        lemma_mod_multiples_basic(num_k as int, bs);
        reveal(spec_admit);
        assert(old_m.spec_reqs() == old_m.reqs@);
        assert(old_m.spec_blocks() == old_m.blocks@);
        assert(new_m.spec_reqs() == new_m.reqs@);
        assert(new_m.spec_blocks() == new_m.blocks@);
    }

    proof fn lemma_admit_req_and_wf(
        pre_set: &Self,
        new_m: &Self,
        r: int,
        g: usize,
        num_k: int,
        d: int,
        pre_alloc_blocks: Seq<Block>,
    )
        requires
            pre_set.wf(),
            0 <= r < pre_set.reqs@.len(),
            pre_set.reqs@[r].state == RequestState::Waiting,
            spec_same_config(*pre_set, *new_m),
            new_m.outputs == pre_set.outputs,
            new_m.ver == pre_set.ver,
            new_m.ever == pre_set.ever,
            new_m.blocks@ == pre_set.blocks@,
            new_m.free_count == pre_set.free_count,
            new_m.used@ == pre_set.used@,
            new_m.reqs@.len() == pre_set.reqs@.len(),
            forall|r2: int| 0 <= r2 < pre_set.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == pre_set.reqs@[r2],
            g == pre_set.reqs@[r].group,
            0 <= num_k <= new_m.num_indices as int,
            d == num_k * (new_m.block_size as int),
            d < new_m.max_len as int,
            d < new_m.reqs@[r].rec@.len(),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n as int == d,
            new_m.reqs@[r].group == g,
            new_m.reqs@[r].steps@.len() == 0,
            new_m.reqs@[r].rec@ == pre_set.reqs@[r].rec@,
            new_m.reqs@[r].tab@.len() == new_m.decls@.len(),
            new_m.reqs@[r].live@.len() == new_m.decls@.len(),
            forall|cc: int| 0 <= cc < new_m.decls@.len() ==>
                (#[trigger] new_m.reqs@[r].tab@[cc])@.len() == new_m.num_indices as int,
            pre_alloc_blocks.len() == new_m.blocks@.len(),
            forall|b: int| 0 <= b < pre_alloc_blocks.len() && pre_alloc_blocks[b].state != BlockState::Free ==>
                new_m.blocks@[b] == pre_alloc_blocks[b],
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Append ==> {
                &&& forall|k: int| 0 <= k < new_m.num_indices as int ==>
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& pre_alloc_blocks[b as int].state == BlockState::Shared
                            &&& pre_alloc_blocks[b as int].group == Some(g)
                            &&& (k + 1) * (new_m.block_size as int) <= d
                            &&& forall|j: int| 0 <= j < new_m.block_size as int ==>
                                (#[trigger] pre_alloc_blocks[b as int].val@[j]) == Some(pos_content(
                                    new_m.ver as nat,
                                    cc as nat,
                                    new_m.decls@[cc].by_content,
                                    new_m.reqs@[r].rec@,
                                    k * (new_m.block_size as int) + j,
                                ))
                        }
                        None => true,
                    }
                &&& forall|k: int| 0 <= k < num_k &&
                    (new_m.decls@[cc].window == 0
                        || (k + 1) * (new_m.block_size as int) + (new_m.decls@[cc].window as int) > d) ==>
                    (#[trigger] new_m.reqs@[r].tab@[cc]@[k]).is_some()
            },
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Overwrite ==>
                forall|k: int| 0 <= k < new_m.num_indices as int ==>
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& pre_alloc_blocks[b as int].state == BlockState::Shared
                            &&& pre_alloc_blocks[b as int].group == Some(g)
                        }
                        None => true,
                    },
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Append ==>
                new_m.reqs@[r].live@[cc].is_none(),
            forall|cc: int| 0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Overwrite ==>
                match #[trigger] new_m.reqs@[r].live@[cc] {
                    Some(lb) => {
                        &&& (lb as int) < new_m.blocks@.len()
                        &&& new_m.blocks@[lb as int].state == BlockState::Private
                        &&& new_m.blocks@[lb as int].group == Some(g)
                        &&& new_m.blocks@[lb as int].val@[0] == Some(state_at(
                            new_m.ver as nat,
                            cc as nat,
                            new_m.reqs@[r].rec@,
                            d,
                        ))
                        &&& forall|r2: int| 0 <= r2 < pre_set.reqs@.len() ==> !pre_set.spec_holds(r2, lb as int)
                    }
                    None => false,
                },
            forall|c1: int, c2: int|
                0 <= c1 < new_m.decls@.len() && 0 <= c2 < new_m.decls@.len() && c1 != c2 ==>
                    ((#[trigger] new_m.reqs@[r].live@[c1]).is_some()
                        ==> #[trigger] new_m.reqs@[r].live@[c2] != new_m.reqs@[r].live@[c1]),
        ensures
            new_m.wf(),
    {
        let nc = new_m.decls@.len() as int;
        let ni = new_m.num_indices as int;
        let bs = new_m.block_size as int;
        assert(new_m.config_wf());
        assert(new_m.block_inv());
        assert(new_m.count_inv()) by {
            assert(new_m.free_set() =~= pre_set.free_set());
            assert forall|gg: int| 0 <= gg < new_m.caps@.len() implies
                new_m.group_used_set(gg) =~= pre_set.group_used_set(gg)
            by {};
        };
        assert(spec_sum_bounds(new_m.reqs@[r].steps@) == 0);
        assert(spec_upper(new_m.reqs@[r]) == d);
        assert(new_m.req_inv()) by {
            assert forall|cc: int| 0 <= cc < nc && new_m.decls@[cc].kind == Kind::Append implies {
                forall|k: int| 0 <= k < ni ==>
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& new_m.blocks@[b as int].state != BlockState::Free
                            &&& new_m.blocks@[b as int].group == Some(g)
                            &&& (k + 1) * bs <= d
                            &&& k * bs < d
                        }
                        None => true,
                    }
            } by {
                assert forall|k: int| 0 <= k < ni implies
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& new_m.blocks@[b as int].state != BlockState::Free
                            &&& new_m.blocks@[b as int].group == Some(g)
                            &&& (k + 1) * bs <= d
                            &&& k * bs < d
                        }
                        None => true,
                    }
                by {
                    if let Some(b) = new_m.reqs@[r].tab@[cc]@[k] {
                        assert(pre_alloc_blocks[b as int].state == BlockState::Shared);
                        assert(new_m.blocks@[b as int] == pre_alloc_blocks[b as int]);
                        assert(k * bs < (k + 1) * bs) by (nonlinear_arith)
                            requires bs >= 1;
                    }
                };
            };
            assert forall|cc: int| 0 <= cc < nc && new_m.decls@[cc].kind == Kind::Overwrite implies
                forall|k: int| 0 <= k < ni ==>
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& new_m.blocks@[b as int].state == BlockState::Shared
                            &&& new_m.blocks@[b as int].group == Some(g)
                        }
                        None => true,
                    }
            by {
                assert forall|k: int| 0 <= k < ni implies
                    match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
                        Some(b) => {
                            &&& (b as int) < new_m.blocks@.len()
                            &&& new_m.blocks@[b as int].state == BlockState::Shared
                            &&& new_m.blocks@[b as int].group == Some(g)
                        }
                        None => true,
                    }
                by {
                    if let Some(b) = new_m.reqs@[r].tab@[cc]@[k] {
                        assert(pre_alloc_blocks[b as int].state == BlockState::Shared);
                        assert(new_m.blocks@[b as int] == pre_alloc_blocks[b as int]);
                    }
                };
            };
        };
        assert forall|cc: int, k: int|
            0 <= cc < nc && 0 <= k < ni
        implies match #[trigger] new_m.reqs@[r].tab@[cc]@[k] {
            Some(b) => (b as int) < new_m.blocks@.len() && pre_alloc_blocks[b as int].state == BlockState::Shared,
            None => true,
        } by {
            if new_m.decls@[cc].kind == Kind::Append {
            } else {
                assert(new_m.decls@[cc].kind == Kind::Overwrite);
            }
        };
        Self::lemma_admit_step_inv(pre_set, new_m, r, num_k);
        Self::lemma_admit_content_inv(pre_set, new_m, r, g, d, pre_alloc_blocks);
        Self::lemma_admit_retained_inv(pre_set, new_m, r, num_k, d);
        Self::lemma_admit_priv_unique(pre_set, new_m, r, pre_alloc_blocks);
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    pub(super) fn admit_inner(&mut self, r: usize) -> (res: Option<(usize, usize, Vec<(usize, usize)>)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
        ensures
            final(self).wf(),
            res.is_some() ==> spec_admit(*old(self), *final(self), r),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            res.is_some() ==> {
                &&& old(self).reqs@[r as int].state == RequestState::Waiting
                &&& final(self).reqs@[r as int].state == RequestState::Running
            },
    {
        if !matches!(self.reqs[r].state, RequestState::Waiting) || !self.reqs[r].steps.is_empty() {
            return None;
        }
        let g = self.reqs[r].group;
        let ow_cnt = self.count_overwritten();
        if self.caps[g] < self.used[g] || ow_cnt > self.caps[g] - self.used[g] || ow_cnt > self.free_count {
            return None;
        }

        let (num_k, d) = self.find_admit_depth(r, g);
        let new_tab = self.build_admit_tab(r, g, num_k, d);
        let ghost pre_alloc_blocks = self.blocks@;
        let new_live = self.alloc_admit_live(r, g, d);
        let live_blocks = collect_live_pairs(&new_live);

        let rec_copy = clone_tokens(&self.reqs[r].rec);
        let ghost pre_set = *self;
        self.reqs.set(r, Request {
            state: RequestState::Running,
            rec: rec_copy,
            n: d,
            group: g,
            tab: new_tab,
            live: new_live,
            steps: Vec::new(),
        });
        proof {
            Self::lemma_admit_req_and_wf(
                &pre_set,
                self,
                r as int,
                g,
                num_k as int,
                d as int,
                pre_alloc_blocks,
            );
            Self::lemma_admit_proves_spec(*old(self), pre_set, *self, r, num_k, d);
        }
        Some((g, d, live_blocks))
    }

    // -----------------------------------------------------------------------
    // 4. Pick (`Pick(r)`) and Forward (`Forward(r)`)
    // -----------------------------------------------------------------------

    pub(super) fn clone_live(src: &Vec<Option<usize>>) -> (res: Vec<Option<usize>>)
        ensures
            res@ =~= src@,
    {
        let mut out: Vec<Option<usize>> = Vec::new();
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

    fn concat_tokens(a: &Vec<Token>, b: &Vec<Token>) -> (res: Vec<Token>)
        ensures
            res@ =~= a@ + b@,
    {
        let mut out = clone_tokens(a);
        let nb = b.len();
        let mut i: usize = 0;
        while i < nb
            invariant
                0 <= i <= nb,
                nb == b@.len(),
                out@.len() == a@.len() + i as int,
                forall|j: int| 0 <= j < a@.len() ==> out@[j] == a@[j],
                forall|j: int| 0 <= j < i as int ==> out@[a@.len() + j] == b@[j],
            decreases nb - i,
        {
            out.push(b[i]);
            i = i + 1;
        }
        proof {
            assert(out@ =~= a@ + b@);
        }
        out
    }

    pub(super) fn req_sum_bounds(&self, r: usize) -> (res: usize)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
        ensures
            res as nat == spec_sum_bounds(self.reqs@[r as int].steps@),
            (self.reqs@[r as int].n as int) + (res as int) == spec_upper(self.reqs@[r as int]),
            (self.reqs@[r as int].n as int) + (res as int) <= self.max_len as int,
    {
        let steps = &self.reqs[r].steps;
        let len = steps.len();
        let n = self.reqs[r].n;
        let mut acc: usize = 0;
        let mut i: usize = 0;
        proof {
            assert(steps@.subrange(0, 0) =~= Seq::empty());
            assert(spec_sum_bounds(steps@.subrange(0, 0)) == 0);
        }
        while i < len
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                steps@ == self.reqs@[r as int].steps@,
                len == steps@.len(),
                n == self.reqs@[r as int].n,
                0 <= i <= len,
                acc as nat == spec_sum_bounds(steps@.subrange(0, i as int)),
                (n as int) + (acc as int) <= self.max_len as int,
            decreases len - i,
        {
            let b = steps[i].bound;
            proof {
                let sub_next = steps@.subrange(0, (i as int) + 1);
                assert(sub_next.drop_last() =~= steps@.subrange(0, i as int));
                assert(sub_next.last() == steps@[i as int]);
                assert(spec_sum_bounds(sub_next) == acc as nat + b as nat);
                lemma_sum_bounds_subrange_mono(steps@, (i as int) + 1, len as int);
                assert(steps@.subrange(0, len as int) =~= steps@);
                assert((n as int) + (acc as int) + (b as int) <= self.max_len as int);
            }
            acc = acc + b;
            i = i + 1;
        }
        proof {
            assert(steps@.subrange(0, len as int) =~= steps@);
        }
        acc
    }

    pub(super) fn req_ran_count(&self, r: usize) -> (res: usize)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
        ensures
            res as nat == spec_ran_count(self.reqs@[r as int].steps@),
            res <= self.reqs@[r as int].steps@.len(),
    {
        let steps = &self.reqs[r].steps;
        let len = steps.len();
        let mut i: usize = 0;
        proof {
            reveal(Contexts::step_inv);
            lemma_ran_count_props(steps@);
        }
        while i < len
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                steps@ == self.reqs@[r as int].steps@,
                len == steps@.len(),
                0 <= i <= len,
                forall|j: int| 0 <= j < i as int ==> steps@[j].forwarded,
                forall|j: int| 0 <= j < spec_ran_count(steps@) as int ==> steps@[j].forwarded,
                forall|j: int| spec_ran_count(steps@) as int <= j < len as int ==> !steps@[j].forwarded,
                spec_ran_count(steps@) <= len as nat,
            decreases len - i,
        {
            if !steps[i].forwarded {
                proof {
                    if (i as int) < spec_ran_count(steps@) as int {
                        assert(steps@[i as int].forwarded);
                    }
                    if (i as int) > spec_ran_count(steps@) as int {
                        let rc = spec_ran_count(steps@) as int;
                        assert(0 <= rc < i as int);
                        assert(steps@[rc].forwarded);
                        assert(!steps@[rc].forwarded);
                    }
                }
                return i;
            }
            i = i + 1;
        }
        proof {
            if (spec_ran_count(steps@) as int) < len as int {
                let rc = spec_ran_count(steps@) as int;
                assert(steps@[rc].forwarded);
                assert(!steps@[rc].forwarded);
            }
        }
        len
    }

    pub open spec fn count_pick_need_row(
        row: Seq<Option<usize>>,
        from: int,
        top: int,
        bs: int,
        k: int,
    ) -> nat
        decreases (if 0 <= k <= row.len() { row.len() - k } else { 0 }),
    {
        if k < 0 || k >= row.len() {
            0
        } else {
            let rest = Self::count_pick_need_row(row, from, top, bs, k + 1);
            if step_index(k, from, top, bs) && row[k].is_none() { rest + 1 } else { rest }
        }
    }

    pub open spec fn count_pick_need_from(
        decls: Seq<ContextDecl>,
        tab: Seq<Vec<Option<usize>>>,
        from: int,
        top: int,
        bs: int,
        c: int,
    ) -> nat
        decreases (if 0 <= c <= decls.len() { decls.len() - c } else { 0 }),
    {
        if c < 0 || c >= decls.len() {
            0
        } else {
            let rest = Self::count_pick_need_from(decls, tab, from, top, bs, c + 1);
            if decls[c].kind == Kind::Append {
                Self::count_pick_need_row(tab[c]@, from, top, bs, 0) + rest
            } else {
                rest
            }
        }
    }

    fn count_pick_need_capped(&self, r: usize, from: usize, top: usize, limit: usize) -> (res: Option<usize>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            from as int == spec_upper(self.reqs@[r as int]),
            (from as int) < (top as int) <= (self.max_len as int),
        ensures
            match res {
                Some(cnt) => {
                    &&& cnt <= limit
                    &&& cnt as nat == Self::count_pick_need_from(
                        self.decls@,
                        self.reqs@[r as int].tab@,
                        from as int,
                        top as int,
                        self.block_size as int,
                        0,
                    )
                }
                None => true,
            },
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let bs = self.block_size;
        let mut total: usize = 0;
        let mut c: usize = nc;
        while c > 0
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                total <= limit,
                total as nat == Self::count_pick_need_from(
                    self.decls@,
                    self.reqs@[r as int].tab@,
                    from as int,
                    top as int,
                    bs as int,
                    c as int,
                ),
            decreases c,
        {
            c = c - 1;
            if matches!(self.decls[c].kind, Kind::Append) {
                let ghost prev_total = total as nat;
                let mut row_cnt: usize = 0;
                let mut k: usize = ni;
                while k > 0
                    invariant
                        self.wf(),
                        0 <= c < nc,
                        0 <= k <= ni,
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        bs == self.block_size,
                        (r as int) < self.reqs@.len(),
                        self.decls@[c as int].kind == Kind::Append,
                        total <= limit,
                        row_cnt <= limit - total,
                        row_cnt as nat == Self::count_pick_need_row(
                            self.reqs@[r as int].tab@[c as int]@,
                            from as int,
                            top as int,
                            bs as int,
                            k as int,
                        ),
                    decreases k,
                {
                    k = k - 1;
                    proof {
                        assert(((k as int) + 1) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                            requires k < ni, bs >= 1;
                        assert((k as int) * (bs as int) <= ((k as int) + 1) * (bs as int)) by (nonlinear_arith)
                            requires k >= 0, bs >= 1;
                    }
                    let start = k * bs;
                    let end = (k + 1) * bs;
                    if start < top && end > from && self.reqs[r].tab[c][k].is_none() {
                        if row_cnt == limit - total {
                            return None;
                        }
                        row_cnt = row_cnt + 1;
                    }
                }
                total = total + row_cnt;
                proof {
                    assert(total as nat == row_cnt as nat + prev_total);
                }
            }
        }
        Some(total)
    }

    proof fn lemma_pick_need_ge_from(&self, r: int, c: int, k: int, from: int, top: int)
        requires
            self.wf(),
            0 <= r < self.reqs@.len(),
            self.reqs@[r].state == RequestState::Running,
            0 <= c < self.decls@.len(),
            self.decls@[c].kind == Kind::Append,
            0 <= k < self.num_indices as int,
            from == spec_upper(self.reqs@[r]),
            step_index(k, from, top, self.block_size as int),
            self.reqs@[r].tab@[c]@[k].is_none(),
        ensures
            k * (self.block_size as int) >= from,
            k * (self.block_size as int) >= self.reqs@[r].n as int,
    {
        let bs = self.block_size as int;
        let n = self.reqs@[r].n as int;
        if k * bs < from {
            if k * bs < n {
                let last = n - 1;
                let j = last - k * bs;
                assert(0 <= j < bs) by (nonlinear_arith)
                    requires k * bs < n, n <= from, (k + 1) * bs > from, last == n - 1, j == last - k * bs, bs >= 1;
                lemma_block_slot_roundtrip(k, j, bs);
                assert(block_of(last, bs) == k);
                assert(reads_pos(self.decls@[c].window as nat, n as nat, last as nat));
                reveal(Contexts::retained_inv);
                assert(self.reqs@[r].tab@[c]@[k].is_some());
            } else {
                assert((k + 1) * bs > n) by (nonlinear_arith)
                    requires k * bs >= n, bs >= 1;
                assert(step_index(k, n, from, bs));
                reveal(Contexts::step_inv);
                assert(self.reqs@[r].tab@[c]@[k].is_some());
            }
        }
    }

    #[verifier::rlimit(30)]
    fn alloc_pick_append_row(
        &mut self,
        r: usize,
        c: usize,
        g: usize,
        from: usize,
        top: usize,
    ) -> (row: Vec<Option<usize>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            g == old(self).reqs@[r as int].group,
            (c as int) < old(self).decls@.len(),
            old(self).decls@[c as int].kind == Kind::Append,
            from as int == spec_upper(old(self).reqs@[r as int]),
            (from as int) < (top as int) <= (old(self).max_len as int),
            old(self).used@[g as int] as nat
                + Self::count_pick_need_row(
                    old(self).reqs@[r as int].tab@[c as int]@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ) <= old(self).caps@[g as int] as nat,
            old(self).free_count as nat
                >= Self::count_pick_need_row(
                    old(self).reqs@[r as int].tab@[c as int]@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ),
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
            final(self).used@[g as int] as nat == old(self).used@[g as int] as nat
                + Self::count_pick_need_row(
                    old(self).reqs@[r as int].tab@[c as int]@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ),
            final(self).free_count as nat
                + Self::count_pick_need_row(
                    old(self).reqs@[r as int].tab@[c as int]@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ) == old(self).free_count as nat,
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            forall|b: int| 0 <= b < old(self).blocks@.len() && (#[trigger] final(self).blocks@[b]) != old(self).blocks@[b] ==>
                exists|k: int| 0 <= k < final(self).num_indices as int
                    && step_index(k, from as int, top as int, final(self).block_size as int)
                    && old(self).reqs@[r as int].tab@[c as int]@[k].is_none()
                    && row@[k] == Some(b as usize),
            row@.len() == final(self).num_indices as int,
            forall|k: int| 0 <= k < final(self).num_indices as int ==> {
                let old_cell = old(self).reqs@[r as int].tab@[c as int]@[k];
                let new_cell = #[trigger] row@[k];
                if step_index(k, from as int, top as int, final(self).block_size as int)
                    && old_cell.is_none()
                {
                    match new_cell {
                        Some(b) => {
                            &&& (b as int) < final(self).blocks@.len()
                            &&& old(self).blocks@[b as int].state == BlockState::Free
                            &&& final(self).blocks@[b as int].state == BlockState::Private
                            &&& final(self).blocks@[b as int].group == Some(g)
                            &&& final(self).blocks@[b as int].key == old(self).blocks@[b as int].key
                            &&& final(self).blocks@[b as int].val@ == old(self).blocks@[b as int].val@
                            &&& k * (final(self).block_size as int) >= from as int
                            &&& k * (final(self).block_size as int) < top as int
                            &&& forall|r2: int| 0 <= r2 < final(self).reqs@.len() ==> !final(self).spec_holds(r2, b as int)
                        }
                        None => false,
                    }
                } else {
                    new_cell == old_cell
                }
            },
            forall|k1: int, k2: int|
                0 <= k1 < final(self).num_indices as int && 0 <= k2 < final(self).num_indices as int && k1 != k2 ==>
                match (#[trigger] row@[k1], #[trigger] row@[k2]) {
                    (Some(b1), Some(b2)) => (old(self).blocks@[b1 as int].state == BlockState::Free ==> b1 != b2),
                    _ => true,
                },
    {
        let ni = self.num_indices;
        let bs = self.block_size;
        let ghost pre_blocks = self.blocks@;
        let ghost total_row = Self::count_pick_need_row(self.reqs@[r as int].tab@[c as int]@, from as int, top as int, bs as int, 0);
        let mut row: Vec<Option<usize>> = Vec::new();
        let mut k: usize = 0;
        while k < ni
            invariant
                self.wf(),
                old(self).wf(),
                0 <= k <= ni,
                (c as int) < self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                from as int == spec_upper(self.reqs@[r as int]),
                g == self.reqs@[r as int].group,
                (from as int) < (top as int) <= (self.max_len as int),
                self.decls@[c as int].kind == Kind::Append,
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
                self.blocks@.len() == pre_blocks.len(),
                pre_blocks == old(self).blocks@,
                total_row == Self::count_pick_need_row(self.reqs@[r as int].tab@[c as int]@, from as int, top as int, bs as int, 0),
                self.used@[g as int] as nat
                    + Self::count_pick_need_row(self.reqs@[r as int].tab@[c as int]@, from as int, top as int, bs as int, k as int)
                    == old(self).used@[g as int] as nat + total_row,
                self.free_count as nat
                    + total_row
                    == old(self).free_count as nat
                    + Self::count_pick_need_row(self.reqs@[r as int].tab@[c as int]@, from as int, top as int, bs as int, k as int),
                old(self).used@[g as int] as nat + total_row <= self.caps@[g as int] as nat,
                old(self).free_count as nat >= total_row,
                forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].state != BlockState::Free ==>
                    self.blocks@[b] == pre_blocks[b],
                forall|b: int| 0 <= b < pre_blocks.len() && (#[trigger] self.blocks@[b]) != pre_blocks[b] ==>
                    exists|kk: int| 0 <= kk < k as int
                        && step_index(kk, from as int, top as int, bs as int)
                        && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                        && row@[kk] == Some(b as usize),
                row@.len() == k as int,
                forall|kk: int| 0 <= kk < k as int ==> {
                    let old_cell = self.reqs@[r as int].tab@[c as int]@[kk];
                    let new_cell = #[trigger] row@[kk];
                    if step_index(kk, from as int, top as int, bs as int) && old_cell.is_none() {
                        match new_cell {
                            Some(b) => {
                                &&& (b as int) < self.blocks@.len()
                                &&& pre_blocks[b as int].state == BlockState::Free
                                &&& self.blocks@[b as int].state == BlockState::Private
                                &&& self.blocks@[b as int].group == Some(g)
                                &&& self.blocks@[b as int].key == pre_blocks[b as int].key
                                &&& self.blocks@[b as int].val@ == pre_blocks[b as int].val@
                                &&& kk * (bs as int) >= from as int
                                &&& kk * (bs as int) < top as int
                                &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, b as int)
                            }
                            None => false,
                        }
                    } else {
                        new_cell == old_cell
                    }
                },
                forall|k1: int, k2: int|
                    0 <= k1 < k as int && 0 <= k2 < k as int && k1 != k2 ==>
                    match (#[trigger] row@[k1], #[trigger] row@[k2]) {
                        (Some(b1), Some(b2)) => (pre_blocks[b1 as int].state == BlockState::Free ==> b1 != b2),
                        _ => true,
                    },
            decreases ni - k,
        {
            proof {
                assert(((k as int) + 1) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                    requires k < ni, bs >= 1;
                assert((k as int) * (bs as int) <= ((k as int) + 1) * (bs as int)) by (nonlinear_arith)
                    requires k >= 0, bs >= 1;
            }
            let start = k * bs;
            let end = (k + 1) * bs;
            if start < top && end > from && self.reqs[r].tab[c][k].is_none() {
                let ghost pre = *self;
                proof {
                    self.lemma_pick_need_ge_from(r as int, c as int, k as int, from as int, top as int);
                }
                let b = self.alloc_private_block(g, Ghost(blank_val(bs as nat)));
                proof {
                    assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, b as int) by {
                        assert(!pre.spec_holds(r2, b as int));
                        assert(self.spec_holds(r2, b as int) == pre.spec_holds(r2, b as int));
                    };
                    assert(pre_blocks[b as int].state == BlockState::Free) by {
                        if pre_blocks[b as int].state != BlockState::Free {
                            assert(pre.blocks@[b as int] == pre_blocks[b as int]);
                        }
                    };
                    assert(self.blocks@[b as int].key == pre_blocks[b as int].key);
                    assert(self.blocks@[b as int].val@ =~= pre_blocks[b as int].val@);
                    assert forall|kk: int| 0 <= kk < k as int implies {
                        let old_cell = self.reqs@[r as int].tab@[c as int]@[kk];
                        let new_cell = #[trigger] row@[kk];
                        if step_index(kk, from as int, top as int, bs as int) && old_cell.is_none() {
                            match new_cell {
                                Some(b2) => {
                                    &&& (b2 as int) < self.blocks@.len()
                                    &&& pre_blocks[b2 as int].state == BlockState::Free
                                    &&& self.blocks@[b2 as int].state == BlockState::Private
                                    &&& self.blocks@[b2 as int].group == Some(g)
                                    &&& self.blocks@[b2 as int].key == pre_blocks[b2 as int].key
                                    &&& self.blocks@[b2 as int].val@ == pre_blocks[b2 as int].val@
                                    &&& kk * (bs as int) >= from as int
                                    &&& kk * (bs as int) < top as int
                                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, b2 as int)
                                }
                                None => false,
                            }
                        } else {
                            new_cell == old_cell
                        }
                    } by {
                        if step_index(kk, from as int, top as int, bs as int)
                            && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                        {
                            let b2 = row@[kk].unwrap();
                            assert(b2 != b);
                            assert(self.blocks@[b2 as int] == pre.blocks@[b2 as int]);
                            assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, b2 as int) by {
                                assert(!pre.spec_holds(r2, b2 as int));
                                assert(self.spec_holds(r2, b2 as int) == pre.spec_holds(r2, b2 as int));
                            };
                        }
                    };
                    assert forall|kk: int| 0 <= kk < k as int implies row@[kk] != Some(b) by {
                        if let Some(b2) = row@[kk] {
                            if step_index(kk, from as int, top as int, bs as int)
                                && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                            {
                                assert(pre.blocks@[b2 as int].state == BlockState::Private);
                            } else {
                                assert(pre.reqs@[r as int].tab@[c as int]@[kk] == Some(b2));
                                assert(pre.blocks@[b2 as int].state != BlockState::Free);
                            }
                        }
                    };
                }
                let ghost prev_row = row@;
                row.push(Some(b));
                proof {
                    assert forall|bb: int| 0 <= bb < pre_blocks.len() && (#[trigger] self.blocks@[bb]) != pre_blocks[bb]
                    implies exists|kk: int| 0 <= kk < (k as int) + 1
                        && step_index(kk, from as int, top as int, bs as int)
                        && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                        && row@[kk] == Some(bb as usize)
                    by {
                        if bb == b as int {
                            assert(row@[k as int] == Some(bb as usize));
                        } else {
                            assert(self.blocks@[bb] == pre.blocks@[bb]);
                            assert(pre.blocks@[bb] != pre_blocks[bb]);
                            let kk = choose|kk: int| 0 <= kk < k as int
                                && step_index(kk, from as int, top as int, bs as int)
                                && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                                && prev_row[kk] == Some(bb as usize);
                            assert(row@[kk] == prev_row[kk]);
                            assert(0 <= kk < (k as int) + 1 && row@[kk] == Some(bb as usize));
                        }
                    };
                }
            } else {
                let cell = self.reqs[r].tab[c][k];
                proof {
                    if let Some(b2) = cell {
                        assert(self.blocks@[b2 as int].state != BlockState::Free);
                        assert(pre_blocks[b2 as int].state != BlockState::Free) by {
                            if pre_blocks[b2 as int].state == BlockState::Free {
                                assert(old(self).reqs@[r as int].tab@[c as int]@[k as int] == Some(b2));
                                assert(old(self).req_inv());
                                assert(old(self).blocks@[b2 as int].state != BlockState::Free);
                            }
                        };
                    }
                }
                let ghost prev_row = row@;
                row.push(cell);
                proof {
                    assert forall|bb: int| 0 <= bb < pre_blocks.len() && (#[trigger] self.blocks@[bb]) != pre_blocks[bb]
                    implies exists|kk: int| 0 <= kk < (k as int) + 1
                        && step_index(kk, from as int, top as int, bs as int)
                        && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                        && row@[kk] == Some(bb as usize)
                    by {
                        let kk = choose|kk: int| 0 <= kk < k as int
                            && step_index(kk, from as int, top as int, bs as int)
                            && self.reqs@[r as int].tab@[c as int]@[kk].is_none()
                            && prev_row[kk] == Some(bb as usize);
                        assert(row@[kk] == prev_row[kk]);
                        assert(0 <= kk < (k as int) + 1 && row@[kk] == Some(bb as usize));
                    };
                }
            }
            k = k + 1;
        }
        row
    }

    pub(super) fn clone_tab_row(src: &Vec<Option<usize>>) -> (row: Vec<Option<usize>>)
        ensures
            row@ =~= src@,
    {
        let mut row: Vec<Option<usize>> = Vec::new();
        let ni = src.len();
        let mut k: usize = 0;
        while k < ni
            invariant
                0 <= k <= ni,
                ni == src@.len(),
                row@.len() == k as int,
                forall|kk: int| 0 <= kk < k as int ==> row@[kk] == src@[kk],
            decreases ni - k,
        {
            row.push(src[k]);
            k = k + 1;
        }
        row
    }

    proof fn lemma_alloc_pick_tab_step(
        init_m: &Self,
        pre_m: &Self,
        post_m: &Self,
        r: int,
        c: int,
        g: usize,
        from: int,
        top: int,
        new_tab: Seq<Vec<Option<usize>>>,
        row: Seq<Option<usize>>,
    )
        requires
            init_m.wf(),
            pre_m.wf(),
            post_m.wf(),
            0 <= r < init_m.reqs@.len(),
            0 <= c < init_m.decls@.len(),
            init_m.decls@[c].kind == Kind::Append,
            pre_m.reqs@ == init_m.reqs@,
            post_m.reqs@ == init_m.reqs@,
            pre_m.decls@ == init_m.decls@,
            post_m.decls@ == init_m.decls@,
            pre_m.block_size == init_m.block_size,
            post_m.block_size == init_m.block_size,
            pre_m.num_indices == init_m.num_indices,
            post_m.num_indices == init_m.num_indices,
            pre_m.blocks@.len() == init_m.blocks@.len(),
            post_m.blocks@.len() == init_m.blocks@.len(),
            forall|b: int| 0 <= b < init_m.blocks@.len() && init_m.blocks@[b].state != BlockState::Free ==>
                pre_m.blocks@[b] == init_m.blocks@[b],
            forall|b: int| 0 <= b < pre_m.blocks@.len() && pre_m.blocks@[b].state != BlockState::Free ==>
                post_m.blocks@[b] == pre_m.blocks@[b],
            new_tab.len() == c,
            forall|cc: int| 0 <= cc < c ==> (#[trigger] new_tab[cc])@.len() == init_m.num_indices as int,
            row.len() == init_m.num_indices as int,
            forall|cc: int, kk: int|
                0 <= cc < c && 0 <= kk < init_m.num_indices as int ==> {
                    let old_cell = init_m.reqs@[r].tab@[cc]@[kk];
                    let new_cell = #[trigger] new_tab[cc]@[kk];
                    if init_m.decls@[cc].kind == Kind::Append
                        && step_index(kk, from, top, init_m.block_size as int)
                        && old_cell.is_none()
                    {
                        match new_cell {
                            Some(b) => {
                                &&& (b as int) < pre_m.blocks@.len()
                                &&& init_m.blocks@[b as int].state == BlockState::Free
                                &&& pre_m.blocks@[b as int].state == BlockState::Private
                                &&& pre_m.blocks@[b as int].group == Some(g)
                                &&& pre_m.blocks@[b as int].key == init_m.blocks@[b as int].key
                                &&& pre_m.blocks@[b as int].val@ == init_m.blocks@[b as int].val@
                                &&& kk * (init_m.block_size as int) >= from
                                &&& kk * (init_m.block_size as int) < top
                                &&& forall|r2: int| 0 <= r2 < pre_m.reqs@.len() ==> !pre_m.spec_holds(r2, b as int)
                            }
                            None => false,
                        }
                    } else {
                        new_cell == old_cell
                    }
                },
            forall|kk: int| 0 <= kk < init_m.num_indices as int ==> {
                let old_cell = init_m.reqs@[r].tab@[c]@[kk];
                let new_cell = #[trigger] row[kk];
                if step_index(kk, from, top, init_m.block_size as int) && old_cell.is_none() {
                    match new_cell {
                        Some(b) => {
                            &&& (b as int) < post_m.blocks@.len()
                            &&& pre_m.blocks@[b as int].state == BlockState::Free
                            &&& post_m.blocks@[b as int].state == BlockState::Private
                            &&& post_m.blocks@[b as int].group == Some(g)
                            &&& post_m.blocks@[b as int].key == pre_m.blocks@[b as int].key
                            &&& post_m.blocks@[b as int].val@ == pre_m.blocks@[b as int].val@
                            &&& kk * (init_m.block_size as int) >= from
                            &&& kk * (init_m.block_size as int) < top
                            &&& forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, b as int)
                        }
                        None => false,
                    }
                } else {
                    new_cell == old_cell
                }
            },
            forall|k1: int, k2: int|
                0 <= k1 < init_m.num_indices as int && 0 <= k2 < init_m.num_indices as int && k1 != k2 ==>
                match (#[trigger] row[k1], #[trigger] row[k2]) {
                    (Some(b1), Some(b2)) => (pre_m.blocks@[b1 as int].state == BlockState::Free ==> b1 != b2),
                    _ => true,
                },
        ensures
            forall|cc: int, kk: int|
                0 <= cc < c && 0 <= kk < init_m.num_indices as int ==> {
                    let old_cell = init_m.reqs@[r].tab@[cc]@[kk];
                    let new_cell = #[trigger] new_tab[cc]@[kk];
                    if init_m.decls@[cc].kind == Kind::Append
                        && step_index(kk, from, top, init_m.block_size as int)
                        && old_cell.is_none()
                    {
                        match new_cell {
                            Some(b2) => {
                                &&& (b2 as int) < post_m.blocks@.len()
                                &&& init_m.blocks@[b2 as int].state == BlockState::Free
                                &&& post_m.blocks@[b2 as int].state == BlockState::Private
                                &&& post_m.blocks@[b2 as int].group == Some(g)
                                &&& post_m.blocks@[b2 as int].key == init_m.blocks@[b2 as int].key
                                &&& post_m.blocks@[b2 as int].val@ == init_m.blocks@[b2 as int].val@
                                &&& kk * (init_m.block_size as int) >= from
                                &&& kk * (init_m.block_size as int) < top
                                &&& forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, b2 as int)
                            }
                            None => false,
                        }
                    } else {
                        new_cell == old_cell
                    }
                },
            forall|kk: int| 0 <= kk < init_m.num_indices as int ==> {
                let old_cell = init_m.reqs@[r].tab@[c]@[kk];
                let new_cell = #[trigger] row[kk];
                if step_index(kk, from, top, init_m.block_size as int) && old_cell.is_none() {
                    match new_cell {
                        Some(b) => {
                            &&& init_m.blocks@[b as int].state == BlockState::Free
                            &&& post_m.blocks@[b as int].key == init_m.blocks@[b as int].key
                            &&& post_m.blocks@[b as int].val@ == init_m.blocks@[b as int].val@
                        }
                        None => false,
                    }
                } else {
                    true
                }
            },
            forall|cc: int, k1: int, k2: int|
                0 <= cc < c && 0 <= k1 < init_m.num_indices as int && 0 <= k2 < init_m.num_indices as int ==>
                match (#[trigger] new_tab[cc]@[k1], #[trigger] row[k2]) {
                    (Some(b1), Some(b2)) =>
                        ((init_m.blocks@[b1 as int].state == BlockState::Free
                            || init_m.blocks@[b2 as int].state == BlockState::Free) ==> b1 != b2),
                    _ => true,
                },
            forall|k1: int, k2: int|
                0 <= k1 < init_m.num_indices as int && 0 <= k2 < init_m.num_indices as int && k1 != k2 ==>
                match (#[trigger] row[k1], #[trigger] row[k2]) {
                    (Some(b1), Some(b2)) => (init_m.blocks@[b1 as int].state == BlockState::Free ==> b1 != b2),
                    _ => true,
                },
    {
        let ni = init_m.num_indices as int;
        let bs = init_m.block_size as int;
        assert forall|cc: int, kk: int|
            0 <= cc < c && 0 <= kk < ni
        implies {
            let old_cell = init_m.reqs@[r].tab@[cc]@[kk];
            let new_cell = #[trigger] new_tab[cc]@[kk];
            if init_m.decls@[cc].kind == Kind::Append
                && step_index(kk, from, top, bs)
                && old_cell.is_none()
            {
                match new_cell {
                    Some(b2) => {
                        &&& (b2 as int) < post_m.blocks@.len()
                        &&& init_m.blocks@[b2 as int].state == BlockState::Free
                        &&& post_m.blocks@[b2 as int].state == BlockState::Private
                        &&& post_m.blocks@[b2 as int].group == Some(g)
                        &&& post_m.blocks@[b2 as int].key == init_m.blocks@[b2 as int].key
                        &&& post_m.blocks@[b2 as int].val@ == init_m.blocks@[b2 as int].val@
                        &&& kk * bs >= from
                        &&& kk * bs < top
                        &&& forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, b2 as int)
                    }
                    None => false,
                }
            } else {
                new_cell == old_cell
            }
        } by {
            if init_m.decls@[cc].kind == Kind::Append
                && step_index(kk, from, top, bs)
                && init_m.reqs@[r].tab@[cc]@[kk].is_none()
            {
                let b2 = new_tab[cc]@[kk].unwrap();
                assert(pre_m.blocks@[b2 as int].state == BlockState::Private);
                assert(post_m.blocks@[b2 as int] == pre_m.blocks@[b2 as int]);
                assert forall|r2: int| 0 <= r2 < post_m.reqs@.len() implies !post_m.spec_holds(r2, b2 as int) by {
                    assert(!pre_m.spec_holds(r2, b2 as int));
                    assert(post_m.spec_holds(r2, b2 as int) == pre_m.spec_holds(r2, b2 as int));
                };
            }
        };
        assert forall|kk: int| 0 <= kk < ni implies {
            let old_cell = init_m.reqs@[r].tab@[c]@[kk];
            let new_cell = #[trigger] row[kk];
            if step_index(kk, from, top, bs) && old_cell.is_none() {
                match new_cell {
                    Some(b) => {
                        &&& init_m.blocks@[b as int].state == BlockState::Free
                        &&& post_m.blocks@[b as int].key == init_m.blocks@[b as int].key
                        &&& post_m.blocks@[b as int].val@ == init_m.blocks@[b as int].val@
                    }
                    None => false,
                }
            } else {
                true
            }
        } by {
            if step_index(kk, from, top, bs) && init_m.reqs@[r].tab@[c]@[kk].is_none() {
                let b = row[kk].unwrap();
                assert(pre_m.blocks@[b as int].state == BlockState::Free);
                if init_m.blocks@[b as int].state != BlockState::Free {
                    assert(pre_m.blocks@[b as int] == init_m.blocks@[b as int]);
                }
                assert(init_m.blocks@[b as int].key == pre_m.blocks@[b as int].key);
                assert(init_m.blocks@[b as int].val@ =~= pre_m.blocks@[b as int].val@);
            }
        };
        assert forall|cc: int, k1: int, k2: int|
            0 <= cc < c && 0 <= k1 < ni && 0 <= k2 < ni
        implies match (#[trigger] new_tab[cc]@[k1], #[trigger] row[k2]) {
            (Some(b1), Some(b2)) =>
                ((init_m.blocks@[b1 as int].state == BlockState::Free
                    || init_m.blocks@[b2 as int].state == BlockState::Free) ==> b1 != b2),
            _ => true,
        } by {
            if let (Some(b1), Some(b2)) = (new_tab[cc]@[k1], row[k2]) {
                if init_m.blocks@[b1 as int].state == BlockState::Free {
                    assert(pre_m.blocks@[b1 as int].state == BlockState::Private);
                    if step_index(k2, from, top, bs) && init_m.reqs@[r].tab@[c]@[k2].is_none() {
                        assert(pre_m.blocks@[b2 as int].state == BlockState::Free);
                    } else {
                        assert(init_m.reqs@[r].tab@[c]@[k2] == Some(b2));
                        assert(init_m.blocks@[b2 as int].state != BlockState::Free);
                    }
                } else if init_m.blocks@[b2 as int].state == BlockState::Free {
                    assert(pre_m.blocks@[b2 as int].state == BlockState::Free);
                    assert(init_m.reqs@[r].tab@[cc]@[k1] == Some(b1));
                    assert(init_m.blocks@[b1 as int].state != BlockState::Free);
                }
            }
        };
        assert forall|k1: int, k2: int|
            0 <= k1 < ni && 0 <= k2 < ni && k1 != k2
        implies match (#[trigger] row[k1], #[trigger] row[k2]) {
            (Some(b1), Some(b2)) => (init_m.blocks@[b1 as int].state == BlockState::Free ==> b1 != b2),
            _ => true,
        } by {
            if let (Some(b1), Some(b2)) = (row[k1], row[k2]) {
                if init_m.blocks@[b1 as int].state == BlockState::Free {
                    assert(step_index(k1, from, top, bs) && init_m.reqs@[r].tab@[c]@[k1].is_none());
                    assert(pre_m.blocks@[b1 as int].state == BlockState::Free);
                }
            }
        };
    }

    #[verifier::opaque]
    spec fn spec_pick_alloc_frame(
        pre: Contexts,
        post: Contexts,
        r: int,
        from: int,
        top: int,
        new_tab: Seq<Vec<Option<usize>>>,
    ) -> bool {
        &&& forall|b: int| 0 <= b < pre.blocks@.len() && (#[trigger] post.blocks@[b]) != pre.blocks@[b] ==>
            exists|cc: int, kk: int|
                0 <= cc < post.decls@.len() && 0 <= kk < post.num_indices as int
                && spec_pick_need(pre, r, from, top, cc, kk)
                && new_tab[cc]@[kk] == Some(b as usize)
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
            && spec_pick_need(pre, r, from, top, c, k) ==>
            match #[trigger] new_tab[c]@[k] {
                Some(b) => (b as int) < post.blocks@.len()
                    && post.blocks@[b as int].key == pre.blocks@[b as int].key
                    && post.blocks@[b as int].val@ == pre.blocks@[b as int].val@,
                None => false,
            }
    }

    #[verifier::opaque]
    spec fn spec_pick_alloc_prefix(
        init: Contexts,
        cur: Contexts,
        r: int,
        from: int,
        top: int,
        new_tab: Seq<Vec<Option<usize>>>,
        c_lim: int,
    ) -> bool {
        &&& cur.blocks@.len() == init.blocks@.len()
        &&& new_tab.len() == c_lim
        &&& forall|b: int| 0 <= b < init.blocks@.len() && (#[trigger] cur.blocks@[b]) != init.blocks@[b] ==>
            exists|cc: int, kk: int|
                0 <= cc < c_lim && 0 <= kk < init.num_indices as int
                && spec_pick_need(init, r, from, top, cc, kk)
                && new_tab[cc]@[kk] == Some(b as usize)
        &&& forall|cc: int, kk: int|
            0 <= cc < c_lim && 0 <= kk < init.num_indices as int
            && spec_pick_need(init, r, from, top, cc, kk) ==>
            match #[trigger] new_tab[cc]@[kk] {
                Some(b) => (b as int) < cur.blocks@.len()
                    && cur.blocks@[b as int].key == init.blocks@[b as int].key
                    && cur.blocks@[b as int].val@ == init.blocks@[b as int].val@,
                None => false,
            }
    }

    proof fn lemma_pick_alloc_prefix_append_step(
        init: Contexts,
        pre: Contexts,
        post: Contexts,
        r: int,
        from: int,
        top: int,
        c: int,
        prev_tab: Seq<Vec<Option<usize>>>,
        row: Vec<Option<usize>>,
    )
        requires
            0 <= r < init.reqs@.len(),
            0 <= c < init.decls@.len(),
            init.decls@[c].kind == Kind::Append,
            pre.reqs@ == init.reqs@,
            post.reqs@ == init.reqs@,
            pre.decls@ == init.decls@,
            post.decls@ == init.decls@,
            pre.block_size == init.block_size,
            post.block_size == init.block_size,
            pre.num_indices == init.num_indices,
            post.num_indices == init.num_indices,
            pre.blocks@.len() == init.blocks@.len(),
            post.blocks@.len() == init.blocks@.len(),
            Self::spec_pick_alloc_prefix(init, pre, r, from, top, prev_tab, c),
            forall|b: int| 0 <= b < pre.blocks@.len() && pre.blocks@[b].state != BlockState::Free ==>
                post.blocks@[b] == pre.blocks@[b],
            forall|b: int| 0 <= b < pre.blocks@.len() && (#[trigger] post.blocks@[b]) != pre.blocks@[b] ==>
                exists|kk: int| 0 <= kk < init.num_indices as int
                    && step_index(kk, from, top, pre.block_size as int)
                    && pre.reqs@[r].tab@[c]@[kk].is_none()
                    && row@[kk] == Some(b as usize),
            forall|cc: int, kk: int| 0 <= cc < c && 0 <= kk < init.num_indices as int
                && spec_pick_need(init, r, from, top, cc, kk) ==>
                match #[trigger] prev_tab[cc]@[kk] {
                    Some(b2) => (b2 as int) < post.blocks@.len()
                        && post.blocks@[b2 as int].key == init.blocks@[b2 as int].key
                        && post.blocks@[b2 as int].val@ == init.blocks@[b2 as int].val@,
                    None => false,
                },
            forall|kk: int| 0 <= kk < init.num_indices as int
                && step_index(kk, from, top, init.block_size as int)
                && init.reqs@[r].tab@[c]@[kk].is_none() ==>
                match #[trigger] row@[kk] {
                    Some(b) => (b as int) < post.blocks@.len()
                        && post.blocks@[b as int].key == init.blocks@[b as int].key
                        && post.blocks@[b as int].val@ == init.blocks@[b as int].val@,
                    None => false,
                },
        ensures
            Self::spec_pick_alloc_prefix(init, post, r, from, top, prev_tab.push(row), c + 1),
    {
        reveal(Contexts::spec_pick_alloc_prefix);
        let new_tab = prev_tab.push(row);
        let ni = init.num_indices as int;
        assert forall|b: int| 0 <= b < init.blocks@.len() && (#[trigger] post.blocks@[b]) != init.blocks@[b]
        implies exists|cc: int, kk: int|
            0 <= cc < c + 1 && 0 <= kk < ni
            && spec_pick_need(init, r, from, top, cc, kk)
            && new_tab[cc]@[kk] == Some(b as usize)
        by {
            if post.blocks@[b] != pre.blocks@[b] {
                let kk = choose|kk: int| 0 <= kk < ni
                    && step_index(kk, from, top, pre.block_size as int)
                    && pre.reqs@[r].tab@[c]@[kk].is_none()
                    && row@[kk] == Some(b as usize);
                assert(spec_pick_need(init, r, from, top, c, kk));
                assert(new_tab[c]@[kk] == Some(b as usize));
            } else {
                assert(pre.blocks@[b] != init.blocks@[b]);
                let (cc, kk) = choose|cc: int, kk: int|
                    0 <= cc < c && 0 <= kk < ni
                    && spec_pick_need(init, r, from, top, cc, kk)
                    && prev_tab[cc]@[kk] == Some(b as usize);
                assert(new_tab[cc] == prev_tab[cc]);
                assert(0 <= cc < c + 1 && new_tab[cc]@[kk] == Some(b as usize));
            }
        };
        assert forall|cc: int, kk: int|
            0 <= cc < c + 1 && 0 <= kk < ni && spec_pick_need(init, r, from, top, cc, kk)
        implies match #[trigger] new_tab[cc]@[kk] {
            Some(b) => (b as int) < post.blocks@.len()
                && post.blocks@[b as int].key == init.blocks@[b as int].key
                && post.blocks@[b as int].val@ == init.blocks@[b as int].val@,
            None => false,
        } by {
            if cc < c {
                assert(new_tab[cc] == prev_tab[cc]);
            } else {
                assert(cc == c);
                assert(new_tab[c] == row);
            }
        };
    }

    proof fn lemma_pick_alloc_prefix_keep_step(
        init: Contexts,
        cur: Contexts,
        r: int,
        from: int,
        top: int,
        c: int,
        prev_tab: Seq<Vec<Option<usize>>>,
        row: Vec<Option<usize>>,
    )
        requires
            0 <= r < init.reqs@.len(),
            0 <= c < init.decls@.len(),
            init.decls@[c].kind != Kind::Append,
            Self::spec_pick_alloc_prefix(init, cur, r, from, top, prev_tab, c),
        ensures
            Self::spec_pick_alloc_prefix(init, cur, r, from, top, prev_tab.push(row), c + 1),
    {
        reveal(Contexts::spec_pick_alloc_prefix);
        let new_tab = prev_tab.push(row);
        let ni = init.num_indices as int;
        assert forall|b: int| 0 <= b < init.blocks@.len() && (#[trigger] cur.blocks@[b]) != init.blocks@[b]
        implies exists|cc: int, kk: int|
            0 <= cc < c + 1 && 0 <= kk < ni
            && spec_pick_need(init, r, from, top, cc, kk)
            && new_tab[cc]@[kk] == Some(b as usize)
        by {
            let (cc, kk) = choose|cc: int, kk: int|
                0 <= cc < c && 0 <= kk < ni
                && spec_pick_need(init, r, from, top, cc, kk)
                && prev_tab[cc]@[kk] == Some(b as usize);
            assert(new_tab[cc] == prev_tab[cc]);
            assert(0 <= cc < c + 1 && new_tab[cc]@[kk] == Some(b as usize));
        };
        assert forall|cc: int, kk: int|
            0 <= cc < c + 1 && 0 <= kk < ni && spec_pick_need(init, r, from, top, cc, kk)
        implies match #[trigger] new_tab[cc]@[kk] {
            Some(b) => (b as int) < cur.blocks@.len()
                && cur.blocks@[b as int].key == init.blocks@[b as int].key
                && cur.blocks@[b as int].val@ == init.blocks@[b as int].val@,
            None => false,
        } by {
            assert(cc < c);
            assert(new_tab[cc] == prev_tab[cc]);
        };
    }

    proof fn lemma_pick_alloc_prefix_finish(
        init: Contexts,
        post: Contexts,
        r: int,
        from: int,
        top: int,
        new_tab: Seq<Vec<Option<usize>>>,
    )
        requires
            post.decls@ == init.decls@,
            post.num_indices == init.num_indices,
            Self::spec_pick_alloc_prefix(init, post, r, from, top, new_tab, init.decls@.len() as int),
        ensures
            Self::spec_pick_alloc_frame(init, post, r, from, top, new_tab),
    {
        reveal(Contexts::spec_pick_alloc_prefix);
        reveal(Contexts::spec_pick_alloc_frame);
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    fn alloc_pick_tab(&mut self, r: usize, g: usize, from: usize, top: usize) -> (new_tab: Vec<Vec<Option<usize>>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            g == old(self).reqs@[r as int].group,
            from as int == spec_upper(old(self).reqs@[r as int]),
            (from as int) < (top as int) <= (old(self).max_len as int),
            old(self).used@[g as int] as nat
                + Self::count_pick_need_from(
                    old(self).decls@,
                    old(self).reqs@[r as int].tab@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ) <= old(self).caps@[g as int] as nat,
            old(self).free_count as nat
                >= Self::count_pick_need_from(
                    old(self).decls@,
                    old(self).reqs@[r as int].tab@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ),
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
            Self::spec_pick_alloc_frame(*old(self), *final(self), r as int, from as int, top as int, new_tab@),
            new_tab@.len() == final(self).decls@.len(),
            forall|c: int| 0 <= c < final(self).decls@.len() ==> (#[trigger] new_tab@[c])@.len() == final(self).num_indices as int,
            forall|c: int, k: int|
                0 <= c < final(self).decls@.len() && 0 <= k < final(self).num_indices as int ==> {
                    let old_cell = old(self).reqs@[r as int].tab@[c]@[k];
                    let new_cell = #[trigger] new_tab@[c]@[k];
                    if final(self).decls@[c].kind == Kind::Append
                        && step_index(k, from as int, top as int, final(self).block_size as int)
                        && old_cell.is_none()
                    {
                        match new_cell {
                            Some(b) => {
                                &&& (b as int) < final(self).blocks@.len()
                                &&& old(self).blocks@[b as int].state == BlockState::Free
                                &&& final(self).blocks@[b as int].state == BlockState::Private
                                &&& final(self).blocks@[b as int].group == Some(g)
                                &&& k * (final(self).block_size as int) >= from as int
                                &&& k * (final(self).block_size as int) < top as int
                                &&& forall|r2: int| 0 <= r2 < final(self).reqs@.len() ==> !final(self).spec_holds(r2, b as int)
                            }
                            None => false,
                        }
                    } else {
                        new_cell == old_cell
                    }
                },
            forall|c1: int, c2: int, k1: int, k2: int|
                0 <= c1 < final(self).decls@.len() && 0 <= c2 < final(self).decls@.len()
                && 0 <= k1 < final(self).num_indices as int && 0 <= k2 < final(self).num_indices as int
                && (c1 != c2 || k1 != k2) ==>
                match (#[trigger] new_tab@[c1]@[k1], #[trigger] new_tab@[c2]@[k2]) {
                    (Some(b1), Some(b2)) =>
                        (old(self).blocks@[b1 as int].state == BlockState::Free ==> b1 != b2),
                    _ => true,
                },
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let bs = self.block_size;
        let ghost pre_blocks = self.blocks@;
        let mut new_tab: Vec<Vec<Option<usize>>> = Vec::new();
        let mut c: usize = 0;
        proof {
            assert(Self::spec_pick_alloc_prefix(*old(self), *self, r as int, from as int, top as int, new_tab@, 0)) by {
                reveal(Contexts::spec_pick_alloc_prefix);
            };
        }
        while c < nc
            invariant
                self.wf(),
                old(self).wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                from as int == spec_upper(self.reqs@[r as int]),
                g == self.reqs@[r as int].group,
                (from as int) < (top as int) <= (self.max_len as int),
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
                self.blocks@.len() == pre_blocks.len(),
                pre_blocks == old(self).blocks@,
                self.used@[g as int] as nat
                    + Self::count_pick_need_from(self.decls@, self.reqs@[r as int].tab@, from as int, top as int, bs as int, c as int)
                    <= self.caps@[g as int] as nat,
                self.free_count as nat
                    >= Self::count_pick_need_from(self.decls@, self.reqs@[r as int].tab@, from as int, top as int, bs as int, c as int),
                forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].state != BlockState::Free ==>
                    self.blocks@[b] == pre_blocks[b],
                Self::spec_pick_alloc_prefix(*old(self), *self, r as int, from as int, top as int, new_tab@, c as int),
                new_tab@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> (#[trigger] new_tab@[cc])@.len() == ni as int,
                forall|cc: int, kk: int|
                    0 <= cc < c as int && 0 <= kk < ni as int ==> {
                        let old_cell = self.reqs@[r as int].tab@[cc]@[kk];
                        let new_cell = #[trigger] new_tab@[cc]@[kk];
                        if self.decls@[cc].kind == Kind::Append
                            && step_index(kk, from as int, top as int, bs as int)
                            && old_cell.is_none()
                        {
                            match new_cell {
                                Some(b) => {
                                    &&& (b as int) < self.blocks@.len()
                                    &&& pre_blocks[b as int].state == BlockState::Free
                                    &&& self.blocks@[b as int].state == BlockState::Private
                                    &&& self.blocks@[b as int].group == Some(g)
                                    &&& self.blocks@[b as int].key == pre_blocks[b as int].key
                                    &&& self.blocks@[b as int].val@ == pre_blocks[b as int].val@
                                    &&& kk * (bs as int) >= from as int
                                    &&& kk * (bs as int) < top as int
                                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, b as int)
                                }
                                None => false,
                            }
                        } else {
                            new_cell == old_cell
                        }
                    },
                forall|c1: int, c2: int, k1: int, k2: int|
                    0 <= c1 < c as int && 0 <= c2 < c as int
                    && 0 <= k1 < ni as int && 0 <= k2 < ni as int
                    && (c1 != c2 || k1 != k2) ==>
                    match (#[trigger] new_tab@[c1]@[k1], #[trigger] new_tab@[c2]@[k2]) {
                        (Some(b1), Some(b2)) =>
                            (pre_blocks[b1 as int].state == BlockState::Free ==> b1 != b2),
                        _ => true,
                    },
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let ghost pre = *self;
                let row = self.alloc_pick_append_row(r, c, g, from, top);
                proof {
                    Self::lemma_alloc_pick_tab_step(
                        old(self),
                        &pre,
                        self,
                        r as int,
                        c as int,
                        g,
                        from as int,
                        top as int,
                        new_tab@,
                        row@,
                    );
                    Self::lemma_pick_alloc_prefix_append_step(
                        *old(self),
                        pre,
                        *self,
                        r as int,
                        from as int,
                        top as int,
                        c as int,
                        new_tab@,
                        row,
                    );
                }
                new_tab.push(row);
            } else {
                let row = Self::clone_tab_row(&self.reqs[r].tab[c]);
                proof {
                    assert forall|k2: int| 0 <= k2 < ni as int implies match #[trigger] row@[k2] {
                        Some(b2) => (b2 as int) < pre_blocks.len() && pre_blocks[b2 as int].state != BlockState::Free,
                        None => true,
                    } by {
                        if let Some(b2) = row@[k2] {
                            assert(old(self).reqs@[r as int].tab@[c as int]@[k2] == Some(b2));
                            assert(old(self).blocks@[b2 as int].state == BlockState::Shared);
                        }
                    };
                    Self::lemma_pick_alloc_prefix_keep_step(
                        *old(self),
                        *self,
                        r as int,
                        from as int,
                        top as int,
                        c as int,
                        new_tab@,
                        row,
                    );
                }
                new_tab.push(row);
            }
            c = c + 1;
        }
        proof {
            Self::lemma_pick_alloc_prefix_finish(*old(self), *self, r as int, from as int, top as int, new_tab@);
        }
        new_tab
    }

    proof fn lemma_pick_step_inv(old_m: &Self, new_m: &Self, r: int, from: int, bound: usize, top: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_bound == old_m.max_bound,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            from == spec_upper(old_m.reqs@[r]),
            1 <= bound <= new_m.max_bound,
            top == from + (bound as int),
            top <= new_m.max_len as int,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].steps@.len() == old_m.reqs@[r].steps@.len() + 1,
            forall|j: int| 0 <= j < old_m.reqs@[r].steps@.len() ==>
                new_m.reqs@[r].steps@[j] == old_m.reqs@[r].steps@[j],
            ({
                let s = new_m.reqs@[r].steps@[old_m.reqs@[r].steps@.len() as int];
                &&& s.bound == bound
                &&& !s.forwarded
                &&& s.blocks@.len() == new_m.decls@.len()
                &&& forall|c: int| 0 <= c < new_m.decls@.len() ==> (#[trigger] s.blocks@[c])@.len() == new_m.num_indices as int
                &&& forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                    s.blocks@[c]@[k] == new_m.reqs@[r].tab@[c]@[k]
            }),
            forall|c: int, k: int|
                0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Append
                && 0 <= k < new_m.num_indices as int ==> {
                    let old_cell = old_m.reqs@[r].tab@[c]@[k];
                    let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                    if step_index(k, from, top, new_m.block_size as int) && old_cell.is_none() {
                        match new_cell {
                            Some(b) => (b as int) < new_m.blocks@.len()
                                && new_m.blocks@[b as int].state == BlockState::Private
                                && k * (new_m.block_size as int) >= from
                                && k * (new_m.block_size as int) < top,
                            None => false,
                        }
                    } else {
                        new_cell == old_cell
                    }
                },
        ensures
            new_m.step_inv(),
            spec_upper(new_m.reqs@[r]) == top,
    {
        reveal(Contexts::step_inv);
        let old_req = old_m.reqs@[r];
        let new_req = new_m.reqs@[r];
        let bs = new_m.block_size as int;
        let old_len = old_req.steps@.len() as int;
        assert(new_req.steps@.drop_last() =~= old_req.steps@);
        assert(spec_sum_bounds(new_req.steps@) == spec_sum_bounds(old_req.steps@) + bound as nat);
        assert(spec_upper(new_req) == top);

        assert forall|c: int, k: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= k < new_m.num_indices as int
            && step_index(k, new_req.n as int, top, bs)
        implies match #[trigger] new_req.tab@[c]@[k] {
            Some(b) => (b as int) < new_m.blocks@.len()
                && new_m.blocks@[b as int].state == BlockState::Private,
            None => false,
        } by {
            if k * bs < from {
                assert(step_index(k, old_req.n as int, from, bs));
                assert(old_req.tab@[c]@[k].is_some());
                assert(new_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
            } else {
                assert((k + 1) * bs > from) by (nonlinear_arith)
                    requires k * bs >= from, bs >= 1;
                assert(step_index(k, from, top, bs));
                if old_req.tab@[c]@[k].is_some() {
                    assert(k * bs < from);
                }
            }
        };

        assert forall|i: int, j: int|
            0 <= j < i < new_req.steps@.len() && new_req.steps@[i].forwarded
        implies new_req.steps@[j].forwarded by {
            assert(i < old_len);
        };

        assert forall|j: int| 0 <= j < new_req.steps@.len() implies {
            let s = #[trigger] new_req.steps@[j];
            let step_top_bound = new_req.n as int + spec_sum_bounds(new_req.steps@.subrange(0, j + 1)) as int;
            &&& 1 <= s.bound <= new_m.max_bound
            &&& s.blocks@.len() == new_m.decls@.len()
            &&& forall|c: int| 0 <= c < new_m.decls@.len() ==>
                (#[trigger] s.blocks@[c])@.len() == new_m.num_indices as int
            &&& forall|c: int, k: int|
                0 <= c < new_m.decls@.len()
                && new_m.decls@[c].kind == Kind::Append
                && 0 <= k < new_m.num_indices as int
                && step_index(k, new_req.n as int, step_top_bound, bs) ==>
                (#[trigger] s.blocks@[c]@[k]) == new_req.tab@[c]@[k]
            &&& s.forwarded ==> {
                let prev_n = if j == 0 { new_req.n as int } else { new_req.steps@[j - 1].committed_pos as int };
                let prev_rec = if j == 0 { new_req.rec@ } else { new_req.steps@[j - 1].out@ };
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
            if j < old_len {
                assert(new_req.steps@.subrange(0, j + 1) =~= old_req.steps@.subrange(0, j + 1));
                lemma_sum_bounds_subrange_mono(old_req.steps@, j + 1, old_len);
                assert(old_req.steps@.subrange(0, old_len) =~= old_req.steps@);
                let step_top_bound = new_req.n as int + spec_sum_bounds(old_req.steps@.subrange(0, j + 1)) as int;
                assert(step_top_bound <= from);
                assert forall|c: int, k: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Append
                    && 0 <= k < new_m.num_indices as int
                    && step_index(k, new_req.n as int, step_top_bound, bs)
                implies (#[trigger] new_req.steps@[j].blocks@[c]@[k]) == new_req.tab@[c]@[k] by {
                    assert(step_index(k, old_req.n as int, from, bs));
                    assert(old_req.tab@[c]@[k].is_some());
                    assert(new_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
                };
            }
        };
    }

    proof fn lemma_pick_content_inv(old_m: &Self, new_m: &Self, r: int, from: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            from == spec_upper(old_m.reqs@[r]),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            new_m.reqs@[r].steps@.len() == old_m.reqs@[r].steps@.len() + 1,
            forall|j: int| 0 <= j < old_m.reqs@[r].steps@.len() ==>
                new_m.reqs@[r].steps@[j] == old_m.reqs@[r].steps@[j],
            !new_m.reqs@[r].steps@[old_m.reqs@[r].steps@.len() as int].forwarded,
            forall|c: int, k: int|
                0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Append
                && 0 <= k < new_m.num_indices as int ==> {
                    let old_cell = old_m.reqs@[r].tab@[c]@[k];
                    let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                    (new_cell != old_cell) ==> k * (new_m.block_size as int) >= from
                },
        ensures
            new_m.content_inv(),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        let old_req = old_m.reqs@[r];
        let new_req = new_m.reqs@[r];
        let last_s = new_req.steps@[old_req.steps@.len() as int];
        assert(new_req.steps@ =~= old_req.steps@.push(last_s));
        lemma_ran_count_push_unfwd(old_req.steps@, last_s);
        lemma_ran_count_props(old_req.steps@);
        assert(spec_ran_count(new_req.steps@) == spec_ran_count(old_req.steps@));
        assert(spec_dev_n(new_req) == spec_dev_n(old_req));
        assert(spec_dev_rec(new_req) == spec_dev_rec(old_req));
        lemma_step_chain_bounds(old_req, old_m.max_len as int);
        let dn = spec_dev_n(old_req);
        assert(dn <= from);
        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < dn
        implies match #[trigger] new_req.tab@[c]@[block_of(i, bs)] {
            Some(b) => new_m.blocks@[b as int].val@[slot_of(i, bs)]
                == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, spec_dev_rec(new_req), i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            assert(k * bs <= i < dn <= from);
            assert(new_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
        };
    }

    proof fn lemma_pick_retained_inv(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            forall|c: int, k: int|
                0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Append
                && 0 <= k < new_m.num_indices as int
                && old_m.reqs@[r].tab@[c]@[k].is_some() ==>
                (#[trigger] new_m.reqs@[r].tab@[c]@[k]).is_some(),
        ensures
            new_m.retained_inv(),
    {
        reveal(Contexts::retained_inv);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        let n = new_m.reqs@[r].n as int;
        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < n
            && reads_pos(new_m.decls@[c].window as nat, n as nat, i as nat)
        implies (#[trigger] new_m.reqs@[r].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            assert(old_m.reqs@[r].tab@[c]@[k].is_some());
        };
    }

    proof fn lemma_pick_priv_unique(
        old_m: &Self,
        new_m: &Self,
        r: int,
        pre_blocks: Seq<Block>,
    )
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.num_indices == old_m.num_indices,
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            pre_blocks.len() == new_m.blocks@.len(),
            forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].state != BlockState::Free ==>
                new_m.blocks@[b] == pre_blocks[b],
            forall|c: int, k: int|
                0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                    let old_cell = old_m.reqs@[r].tab@[c]@[k];
                    let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                    if new_cell != old_cell {
                        match new_cell {
                            Some(b) => {
                                &&& old_cell.is_none()
                                &&& (b as int) < new_m.blocks@.len()
                                &&& pre_blocks[b as int].state == BlockState::Free
                                &&& new_m.blocks@[b as int].state == BlockState::Private
                                &&& forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, b as int)
                            }
                            None => false,
                        }
                    } else {
                        true
                    }
                },
            forall|c1: int, c2: int, k1: int, k2: int|
                0 <= c1 < new_m.decls@.len() && 0 <= c2 < new_m.decls@.len()
                && 0 <= k1 < new_m.num_indices as int && 0 <= k2 < new_m.num_indices as int
                && (c1 != c2 || k1 != k2) ==>
                match (#[trigger] new_m.reqs@[r].tab@[c1]@[k1], #[trigger] new_m.reqs@[r].tab@[c2]@[k2]) {
                    (Some(b1), Some(b2)) =>
                        (pre_blocks[b1 as int].state == BlockState::Free ==> b1 != b2),
                    _ => true,
                },
        ensures
            new_m.priv_unique(),
    {
        reveal(Contexts::priv_unique);
        let nc = new_m.decls@.len();
        let ni = new_m.num_indices as int;
        assert forall|r2: int, b: int|
            0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len()
        implies new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b) by {};
        assert forall|b: int| 0 <= b < new_m.blocks@.len()
            && new_m.blocks@[b].state == BlockState::Private
            && new_m.spec_holds(r, b)
        implies forall|r2: int| 0 <= r2 < new_m.reqs@.len() && r2 != r ==> !new_m.spec_holds(r2, b) by {
            if new_m.spec_holds_live(r, b) {
                assert(old_m.spec_holds_live(r, b));
                assert(old_m.spec_holds(r, b));
            } else {
                let (cc, kk) = choose|cc: int, kk: int|
                    0 <= cc < nc && 0 <= kk < ni && new_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize);
                if old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize) {
                    assert(old_m.spec_holds_tab(r, b));
                    assert(old_m.spec_holds(r, b));
                }
            }
        };
        assert forall|c1: int, c2: int, k1: int, k2: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
        implies match #[trigger] new_m.reqs@[r].tab@[c1]@[k1] {
            Some(b) => (#[trigger] new_m.reqs@[r].tab@[c2]@[k2] == Some(b)
                && (b as int) < new_m.blocks@.len()
                && new_m.blocks@[b as int].state == BlockState::Private)
                ==> (c1 == c2 && k1 == k2),
            None => true,
        } by {
            if let Some(b) = new_m.reqs@[r].tab@[c1]@[k1] {
                if new_m.reqs@[r].tab@[c2]@[k2] == Some(b) && (b as int) < new_m.blocks@.len()
                    && new_m.blocks@[b as int].state == BlockState::Private && (c1 != c2 || k1 != k2)
                {
                    if new_m.reqs@[r].tab@[c1]@[k1] != old_m.reqs@[r].tab@[c1]@[k1] {
                        assert(pre_blocks[b as int].state == BlockState::Free);
                        assert(false);
                    } else if new_m.reqs@[r].tab@[c2]@[k2] != old_m.reqs@[r].tab@[c2]@[k2] {
                        assert(pre_blocks[b as int].state == BlockState::Free);
                        assert(false);
                    }
                }
            }
        };
        assert forall|c1: int, c2: int, k: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
        implies match #[trigger] new_m.reqs@[r].live@[c1] {
            Some(b) => #[trigger] new_m.reqs@[r].tab@[c2]@[k] != Some(b),
            None => true,
        } by {
            if let Some(b) = new_m.reqs@[r].live@[c1] {
                if new_m.reqs@[r].tab@[c2]@[k] == Some(b) {
                    assert(old_m.spec_holds_live(r, b as int));
                    assert(old_m.spec_holds(r, b as int));
                    if new_m.reqs@[r].tab@[c2]@[k] != old_m.reqs@[r].tab@[c2]@[k] {
                        assert(!old_m.spec_holds(r, b as int));
                    }
                }
            }
        };
    }

    proof fn lemma_pick_req_inv(old_m: &Self, new_m: &Self, r: int, from: int, bound: usize, top: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            old_m.reqs@[r].steps@.len() < new_m.max_in_flight as nat,
            from == spec_upper(old_m.reqs@[r]),
            top == from + (bound as int),
            top <= new_m.max_len as int,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].group == old_m.reqs@[r].group,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            new_m.reqs@[r].steps@.len() == old_m.reqs@[r].steps@.len() + 1,
            spec_upper(new_m.reqs@[r]) == top,
            forall|c: int, k: int|
                0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                    let old_cell = old_m.reqs@[r].tab@[c]@[k];
                    let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                    if new_m.decls@[c].kind == Kind::Append
                        && step_index(k, from, top, new_m.block_size as int)
                        && old_cell.is_none()
                    {
                        match new_cell {
                            Some(b) => (b as int) < new_m.blocks@.len()
                                && new_m.blocks@[b as int].state == BlockState::Private
                                && new_m.blocks@[b as int].group == Some(new_m.reqs@[r].group)
                                && k * (new_m.block_size as int) < top,
                            None => false,
                        }
                    } else {
                        new_cell == old_cell
                    }
                },
        ensures
            new_m.req_inv(),
    {
    }

    proof fn lemma_pick_proves_spec(
        old_m: Contexts,
        pre_set: Contexts,
        new_m: Contexts,
        r: usize,
        from: usize,
        bound: usize,
    )
        requires
            old_m.wf(),
            pre_set.wf(),
            new_m.wf(),
            (r as int) < old_m.reqs@.len(),
            old_m.reqs@[r as int].state == RequestState::Running,
            old_m.reqs@[r as int].steps@.len() < old_m.max_in_flight as nat,
            1 <= bound <= old_m.max_bound,
            from as int == spec_upper(old_m.reqs@[r as int]),
            spec_same_config(old_m, pre_set),
            spec_same_config(pre_set, new_m),
            pre_set.ver == old_m.ver,
            new_m.ver == old_m.ver,
            pre_set.ever == old_m.ever,
            new_m.ever == old_m.ever,
            pre_set.reqs@ == old_m.reqs@,
            new_m.blocks@ == pre_set.blocks@,
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r as int ==>
                new_m.reqs@[rr] == old_m.reqs@[rr],
            ({
                let old_req = old_m.reqs@[r as int];
                let g = old_req.group;
                let top = (from as int) + (bound as int);
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let bs = old_m.block_size as int;
                &&& top <= old_m.max_len as int
                &&& old_m.used@[g as int] as nat + Self::count_pick_need_from(old_m.decls@, old_req.tab@, from as int, top, bs, 0) <= old_m.caps@[g as int] as nat
                &&& old_m.free_count as nat >= Self::count_pick_need_from(old_m.decls@, old_req.tab@, from as int, top, bs, 0)
                &&& new_m.reqs@[r as int].state == RequestState::Running
                &&& new_m.reqs@[r as int].rec@ == old_req.rec@
                &&& new_m.reqs@[r as int].n == old_req.n
                &&& new_m.reqs@[r as int].group == g
                &&& new_m.reqs@[r as int].live@ == old_req.live@
                &&& new_m.reqs@[r as int].tab@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_m.reqs@[r as int].tab@[c])@.len() == ni
                &&& Self::spec_pick_alloc_frame(old_m, pre_set, r as int, from as int, top, new_m.reqs@[r as int].tab@)
                &&& forall|c: int, idx: int| 0 <= c < nc && 0 <= idx < ni ==> {
                    let new_cell = #[trigger] new_m.reqs@[r as int].tab@[c]@[idx];
                    if spec_pick_need(old_m, r as int, from as int, top, c, idx) {
                        match new_cell {
                            Some(b) => {
                                &&& (b as int) < new_m.blocks@.len()
                                &&& old_m.blocks@[b as int].state == BlockState::Free
                                &&& new_m.blocks@[b as int].state == BlockState::Private
                                &&& new_m.blocks@[b as int].group == Some(g)
                            }
                            None => false,
                        }
                    } else {
                        new_cell == old_req.tab@[c]@[idx]
                    }
                }
                &&& forall|c1: int, c2: int, k1: int, k2: int|
                    0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni && (c1 != c2 || k1 != k2) ==>
                    match (#[trigger] new_m.reqs@[r as int].tab@[c1]@[k1], #[trigger] new_m.reqs@[r as int].tab@[c2]@[k2]) {
                        (Some(b1), Some(b2)) => (old_m.blocks@[b1 as int].state == BlockState::Free ==> b1 != b2),
                        _ => true,
                    }
                &&& forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.blocks@[b].state != BlockState::Free ==>
                    new_m.blocks@[b] == old_m.blocks@[b]
                &&& new_m.reqs@[r as int].steps@.len() == old_req.steps@.len() + 1
                &&& forall|j: int| 0 <= j < old_req.steps@.len() ==>
                    new_m.reqs@[r as int].steps@[j] == old_req.steps@[j]
                &&& ({
                    let s = new_m.reqs@[r as int].steps@[old_req.steps@.len() as int];
                    &&& s.bound == bound
                    &&& !s.forwarded
                    &&& s.base == 0
                    &&& s.top == 0
                    &&& s.committed_pos == 0
                    &&& s.out@.len() == 0
                    &&& s.spec_inputs().len() == 0
                    &&& spec_tab_eq(s.blocks@, new_m.reqs@[r as int].tab@, nc, ni)
                })
            }),
        ensures
            spec_pick(old_m, new_m, r, bound),
    {
        reveal(Contexts::spec_pick_alloc_frame);
        let g = old_m.reqs@[r as int].group;
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let top = (from as int) + (bound as int);
        assert forall|b: int| 0 <= b < old_m.blocks@.len()
            && old_m.blocks@[b].state == BlockState::Free
            && new_m.blocks@[b].state != BlockState::Free
        implies pre_set.blocks@[b].state != BlockState::Free && pre_set.blocks@[b].group == Some(g) by {
            assert(pre_set.blocks@[b] != old_m.blocks@[b]);
            let (cc, kk) = choose|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni
                && spec_pick_need(old_m, r as int, from as int, top, cc, kk)
                && new_m.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize);
            assert(new_m.blocks@[b].group == Some(g));
        };
        lemma_alloc_phase_implies_room(old_m, pre_set, new_m, g as int);
        reveal(spec_pick);
        assert(old_m.spec_reqs() == old_m.reqs@);
        assert(old_m.spec_blocks() == old_m.blocks@);
        assert(new_m.spec_reqs() == new_m.reqs@);
        assert(new_m.spec_blocks() == new_m.blocks@);
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    fn finish_pick(&mut self, r: usize, g: usize, from: usize, bound: usize, top: usize) -> (allocated: Vec<(usize, usize, usize)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() < old(self).max_in_flight as nat,
            g == old(self).reqs@[r as int].group,
            from as int == spec_upper(old(self).reqs@[r as int]),
            1 <= bound <= old(self).max_bound,
            top as int == (from as int) + (bound as int),
            (top as int) <= (old(self).max_len as int),
            old(self).used@[g as int] as nat
                + Self::count_pick_need_from(
                    old(self).decls@,
                    old(self).reqs@[r as int].tab@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ) <= old(self).caps@[g as int] as nat,
            old(self).free_count as nat
                >= Self::count_pick_need_from(
                    old(self).decls@,
                    old(self).reqs@[r as int].tab@,
                    from as int,
                    top as int,
                    old(self).block_size as int,
                    0,
                ),
        ensures
            final(self).wf(),
            spec_pick(*old(self), *final(self), r, bound),
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].steps@.len() == old(self).reqs@[r as int].steps@.len() + 1,
    {
        let ghost pre_blocks = self.blocks@;
        let new_tab = self.alloc_pick_tab(r, g, from, top);
        let allocated = collect_allocated_triples(&self.reqs[r].tab, &new_tab);
        let nc = self.decls.len();
        let ni = self.num_indices;
        let blocks = Self::clone_tab(&new_tab, nc, ni);

        let ghost pre_set = *self;
        let mut req = Request {
            state: RequestState::Done,
            rec: Vec::new(),
            n: 0,
            group: 0,
            tab: Vec::new(),
            live: Vec::new(),
            steps: Vec::new(),
        };
        self.reqs.set_and_swap(r, &mut req);
        req.tab = new_tab;
        req.steps.push(Step {
            bound,
            blocks,
            forwarded: false,
            base: 0,
            top: 0,
            committed_pos: 0,
            out: Vec::new(),
            inputs: Ghost(Seq::empty()),
        });
        self.reqs.set_and_swap(r, &mut req);

        proof {
            Self::lemma_same_blocks_preserves_block_count_inv(&pre_set, self);
            assert(self.config_wf()) by {
                assert(self.state_config_wf());
            };
            Self::lemma_pick_step_inv(&pre_set, self, r as int, from as int, bound, top as int);
            Self::lemma_pick_req_inv(&pre_set, self, r as int, from as int, bound, top as int);
            Self::lemma_pick_content_inv(&pre_set, self, r as int, from as int);
            Self::lemma_pick_retained_inv(&pre_set, self, r as int);
            Self::lemma_pick_priv_unique(&pre_set, self, r as int, pre_blocks);
            assert(spec_tab_eq(
                self.reqs@[r as int].steps@[pre_set.reqs@[r as int].steps@.len() as int].blocks@,
                self.reqs@[r as int].tab@,
                nc as int,
                ni as int,
            ));
            Self::lemma_pick_proves_spec(*old(self), pre_set, *self, r, from, bound);
        }
        allocated
    }

    pub(super) fn pick_inner(&mut self, r: usize, bound: usize) -> (res: Option<(usize, usize, Vec<(usize, usize, usize)>)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
        ensures
            final(self).wf(),
            res.is_some() ==> spec_pick(*old(self), *final(self), r, bound),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            res.is_some() ==> {
                &&& old(self).reqs@[r as int].state == RequestState::Running
                &&& final(self).reqs@[r as int].state == RequestState::Running
                &&& final(self).reqs@[r as int].steps@.len() == old(self).reqs@[r as int].steps@.len() + 1
            },
    {
        if !matches!(self.reqs[r].state, RequestState::Running) {
            return None;
        }
        if self.reqs[r].steps.len() >= self.max_in_flight {
            return None;
        }
        if bound == 0 || bound > self.max_bound {
            return None;
        }
        let n = self.reqs[r].n;
        let sum_b = self.req_sum_bounds(r);
        let from = n + sum_b;
        if bound > self.max_len - from {
            return None;
        }
        let top = from + bound;

        let g = self.reqs[r].group;
        if self.caps[g] < self.used[g] {
            return None;
        }
        let grp_avail = self.caps[g] - self.used[g];
        let limit = if grp_avail < self.free_count { grp_avail } else { self.free_count };
        let need_opt = self.count_pick_need_capped(r, from, top, limit);
        if need_opt.is_none() {
            return None;
        }

        let allocated = self.finish_pick(r, g, from, bound, top);
        Some((from, top, allocated))
    }

    proof fn lemma_write_step_block_preserves_step_inv(old_m: &Self, new_m: &Self, b: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@[b].state == BlockState::Private,
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_bound == old_m.max_bound,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            new_m.blocks@[b].state == BlockState::Private,
            forall|i: int| 0 <= i < old_m.blocks@.len() && i != b ==> new_m.blocks@[i] == old_m.blocks@[i],
        ensures
            new_m.step_inv(),
    {
        reveal(Contexts::step_inv);
    }

    proof fn lemma_write_step_block_preserves_content_inv(
        old_m: &Self,
        new_m: &Self,
        r: int,
        c: int,
        k: int,
        b: int,
    )
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            0 <= c < old_m.decls@.len(),
            0 <= k < old_m.num_indices as int,
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@[b].state == BlockState::Private,
            old_m.reqs@[r].tab@[c]@[k] == Some(b as usize),
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|i: int| 0 <= i < old_m.blocks@.len() && i != b ==> new_m.blocks@[i] == old_m.blocks@[i],
            forall|j: int|
                0 <= j < new_m.block_size as int
                && k * (new_m.block_size as int) + j < spec_dev_n(new_m.reqs@[r]) ==>
                new_m.blocks@[b].val@[j] == old_m.blocks@[b].val@[j],
        ensures
            new_m.content_inv(),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        reveal(Contexts::priv_unique);
        assert(old_m.spec_holds_tab(r, b));
        assert(old_m.spec_holds(r, b));
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        assert forall|r2: int| 0 <= r2 < new_m.reqs@.len() && (#[trigger] new_m.reqs@[r2]).state == RequestState::Running
        implies {
            let req = new_m.reqs@[r2];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|cc: int, i: int|
                0 <= cc < new_m.decls@.len()
                && new_m.decls@[cc].kind == Kind::Append
                && 0 <= i < dn ==>
                match #[trigger] req.tab@[cc]@[block_of(i, bs)] {
                    Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                        == Some(pos_content(new_m.ver as nat, cc as nat, new_m.decls@[cc].by_content, drec, i)),
                    None => true,
                }
            &&& forall|cc: int|
                0 <= cc < new_m.decls@.len()
                && new_m.decls@[cc].kind == Kind::Overwrite ==>
                match req.live@[cc] {
                    Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, cc as nat, drec, dn)),
                    None => false,
                }
        } by {
            let req = new_m.reqs@[r2];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            lemma_step_chain_bounds(req, new_m.max_len as int);
            assert forall|cc: int, i: int|
                0 <= cc < new_m.decls@.len()
                && new_m.decls@[cc].kind == Kind::Append
                && 0 <= i < dn
            implies match #[trigger] req.tab@[cc]@[block_of(i, bs)] {
                Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                    == Some(pos_content(new_m.ver as nat, cc as nat, new_m.decls@[cc].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
                let kk = block_of(i, bs);
                let jj = slot_of(i, bs);
                if let Some(bb) = req.tab@[cc]@[kk] {
                    if bb as int == b {
                        assert(old_m.spec_holds_tab(r2, b));
                        assert(old_m.spec_holds(r2, b));
                        assert(r2 == r);
                        assert(cc == c && kk == k);
                        assert(k * bs + jj == i < dn);
                    }
                }
            };
            assert forall|cc: int|
                0 <= cc < new_m.decls@.len() && new_m.decls@[cc].kind == Kind::Overwrite
            implies match req.live@[cc] {
                Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, cc as nat, drec, dn)),
                None => false,
            } by {
                if let Some(lb) = req.live@[cc] {
                    if lb as int == b {
                        assert(old_m.spec_holds_live(r2, b));
                        assert(old_m.spec_holds(r2, b));
                        assert(r2 == r);
                        assert(old_m.reqs@[r].live@[cc] != old_m.reqs@[r].tab@[c]@[k]);
                    }
                }
            };
        };
    }

    pub(super) proof fn lemma_same_holds_preserves_retained_priv(old_m: &Self, new_m: &Self)
        requires
            old_m.wf(),
            new_m.config_wf(),
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|b: int| 0 <= b < new_m.blocks@.len() ==> new_m.blocks@[b].state == old_m.blocks@[b].state,
            forall|r: int| 0 <= r < new_m.reqs@.len() ==> {
                &&& new_m.reqs@[r].state == old_m.reqs@[r].state
                &&& new_m.reqs@[r].n == old_m.reqs@[r].n
                &&& new_m.reqs@[r].live@ == old_m.reqs@[r].live@
                &&& forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                    new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k]
            },
        ensures
            new_m.retained_inv(),
            new_m.priv_unique(),
    {
        reveal(Contexts::retained_inv);
        reveal(Contexts::priv_unique);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        assert forall|r: int, c: int, i: int|
            0 <= r < new_m.reqs@.len()
            && new_m.reqs@[r].state == RequestState::Running
            && 0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < new_m.reqs@[r].n as int
            && reads_pos(new_m.decls@[c].window as nat, new_m.reqs@[r].n as nat, i as nat)
        implies (#[trigger] new_m.reqs@[r].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            assert(new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k]);
        };
        assert forall|r: int, b: int| 0 <= r < new_m.reqs@.len() && 0 <= b < new_m.blocks@.len()
            implies new_m.spec_holds(r, b) == old_m.spec_holds(r, b)
        by {
            assert(new_m.spec_holds_tab(r, b) == old_m.spec_holds_tab(r, b));
            assert(new_m.spec_holds_live(r, b) == old_m.spec_holds_live(r, b));
        };
    }

    fn write_step_block(
        &mut self,
        r: usize,
        c: usize,
        k: usize,
        b: usize,
        base: usize,
        top: usize,
        inputs: Ghost<Seq<Token>>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            base as int == spec_dev_n(old(self).reqs@[r as int]),
            (base as int) < (top as int) <= spec_upper(old(self).reqs@[r as int]),
            inputs@.len() == top as int,
            (c as int) < old(self).decls@.len(),
            old(self).decls@[c as int].kind == Kind::Append,
            (k as int) < old(self).num_indices as int,
            step_index(k as int, base as int, top as int, old(self).block_size as int),
            old(self).reqs@[r as int].tab@[c as int]@[k as int] == Some(b),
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
            forall|i: int| 0 <= i < old(self).blocks@.len() && i != b as int ==>
                final(self).blocks@[i] == old(self).blocks@[i],
            final(self).blocks@[b as int].state == BlockState::Private,
            final(self).blocks@[b as int].group == old(self).blocks@[b as int].group,
            final(self).blocks@[b as int].key == old(self).blocks@[b as int].key,
            ({
                let bs = old(self).block_size as int;
                &&& forall|j: int| 0 <= j < bs && (base as int) <= (k as int) * bs + j < (top as int) ==>
                    (#[trigger] final(self).blocks@[b as int].val@[j]) == Some(pos_content(
                        final(self).ver as nat,
                        c as nat,
                        final(self).decls@[c as int].by_content,
                        inputs@,
                        (k as int) * bs + j,
                    ))
                &&& forall|j: int| 0 <= j < bs && !((base as int) <= (k as int) * bs + j < (top as int)) ==>
                    (#[trigger] final(self).blocks@[b as int].val@[j]) == old(self).blocks@[b as int].val@[j]
            }),
    {
        let ghost pre = *self;
        let bs = self.block_size;
        let g = self.reqs[r].group;
        proof {
            reveal(Contexts::step_inv);
            lemma_step_chain_bounds(self.reqs@[r as int], self.max_len as int);
            assert(self.reqs@[r as int].n as int <= base as int);
            assert(step_index(k as int, self.reqs@[r as int].n as int, spec_upper(self.reqs@[r as int]), bs as int));
            assert((b as int) < self.blocks@.len()
                && self.blocks@[b as int].state == BlockState::Private);
            assert(self.blocks@[b as int].group == Some(g));
            assert(self.spec_holds_tab(r as int, b as int));
            assert(self.spec_holds(r as int, b as int));
        }
        let ghost old_val = self.blocks@[b as int].val@;
        let ghost new_val = Seq::new(
            bs as nat,
            |j: int| if (base as int) <= (k as int) * (bs as int) + j < (top as int) {
                Some(pos_content(
                    self.ver as nat,
                    c as nat,
                    self.decls@[c as int].by_content,
                    inputs@,
                    (k as int) * (bs as int) + j,
                ))
            } else {
                old_val[j]
            },
        );
        self.blocks.set(b, Block {
            state: BlockState::Private,
            group: Some(g),
            key: None,
            val: Ghost(new_val),
        });
        proof {
            Self::lemma_same_group_nonfree_counts(pre.blocks@, self.blocks@, b as int, self.caps@.len());
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            Self::lemma_write_step_block_preserves_step_inv(&pre, self, b as int);
            Self::lemma_write_step_block_preserves_content_inv(&pre, self, r as int, c as int, k as int, b as int);
            assert(self.reqs@[r as int].live@ =~= pre.reqs@[r as int].live@);
            Self::lemma_same_holds_preserves_retained_priv(&pre, self);
        }
    }

    #[verifier::rlimit(30)]
    proof fn lemma_forward_finish_step_inv(old_m: &Self, new_m: &Self, r: int, rc: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_bound == old_m.max_bound,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() ==> new_m.blocks@[b].state == old_m.blocks@[b].state,
            old_m.reqs@[r].state == RequestState::Running,
            rc == spec_ran_count(old_m.reqs@[r].steps@) as int,
            0 <= rc < old_m.reqs@[r].steps@.len(),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k],
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            new_m.reqs@[r].steps@.len() == old_m.reqs@[r].steps@.len(),
            forall|j: int| 0 <= j < old_m.reqs@[r].steps@.len() && j != rc ==>
                new_m.reqs@[r].steps@[j] == old_m.reqs@[r].steps@[j],
            ({
                let os = old_m.reqs@[r].steps@[rc];
                let ns = new_m.reqs@[r].steps@[rc];
                let prev_n = spec_dev_n(old_m.reqs@[r]);
                let prev_rec = spec_dev_rec(old_m.reqs@[r]);
                &&& ns.bound == os.bound
                &&& ns.forwarded
                &&& ns.base as int == prev_n
                &&& ns.top as int == ns.base as int + ns.bound as int
                &&& ns.base < ns.committed_pos
                &&& ns.committed_pos <= ns.top
                &&& ns.inputs@.len() == ns.top as int
                &&& ns.out@.len() >= prev_rec.len()
                &&& (ns.committed_pos as int) < ns.out@.len()
                &&& ns.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                &&& ns.out@.subrange(0, ns.committed_pos as int) =~= ns.inputs@.subrange(0, ns.committed_pos as int)
                &&& ns.blocks@.len() == os.blocks@.len()
                &&& forall|c: int| 0 <= c < new_m.decls@.len() ==> (#[trigger] ns.blocks@[c])@ == os.blocks@[c]@
            }),
        ensures
            new_m.step_inv(),
            spec_upper(new_m.reqs@[r]) == spec_upper(old_m.reqs@[r]),
            spec_ran_count(new_m.reqs@[r].steps@) == (rc + 1) as nat,
    {
        reveal(Contexts::step_inv);
        let old_req = old_m.reqs@[r];
        let new_req = new_m.reqs@[r];
        let ns = new_req.steps@[rc];
        assert(new_req.steps@ =~= old_req.steps@.update(rc, ns));
        lemma_sum_bounds_update(old_req.steps@, rc, ns);
        assert(spec_upper(new_req) == spec_upper(old_req));
        lemma_ran_count_update_fwd(old_req.steps@, rc, ns);
        assert forall|j: int| 0 <= j < new_req.steps@.len() implies {
            let s = #[trigger] new_req.steps@[j];
            let step_top_bound = new_req.n as int + spec_sum_bounds(new_req.steps@.subrange(0, j + 1)) as int;
            &&& 1 <= s.bound <= new_m.max_bound
            &&& s.blocks@.len() == new_m.decls@.len()
            &&& forall|c: int| 0 <= c < new_m.decls@.len() ==>
                (#[trigger] s.blocks@[c])@.len() == new_m.num_indices as int
            &&& forall|c: int, k: int|
                0 <= c < new_m.decls@.len()
                && new_m.decls@[c].kind == Kind::Append
                && 0 <= k < new_m.num_indices as int
                && step_index(k, new_req.n as int, step_top_bound, new_m.block_size as int) ==>
                (#[trigger] s.blocks@[c]@[k]) == new_req.tab@[c]@[k]
            &&& s.forwarded ==> {
                let prev_n = if j == 0 { new_req.n as int } else { new_req.steps@[j - 1].committed_pos as int };
                let prev_rec = if j == 0 { new_req.rec@ } else { new_req.steps@[j - 1].out@ };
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
            lemma_sum_bounds_subrange_update(old_req.steps@, rc, ns, j + 1);
            if j == rc {
                assert(spec_ran_count(old_req.steps@) as int == rc);
            } else if j > rc {
                lemma_ran_count_props(old_req.steps@);
                assert(!old_req.steps@[j].forwarded);
            }
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    proof fn lemma_forward_finish_content_inv_other(old_m: &Self, new_m: &Self, r: int, r2: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            0 <= r2 < old_m.reqs@.len(),
            r2 != r,
            new_m.reqs@.len() == old_m.reqs@.len(),
            new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.reqs@[r2].state == RequestState::Running,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() && !old_m.spec_holds_live(r, b) ==>
                new_m.blocks@[b] == old_m.blocks@[b],
        ensures
            ({
                let bs = new_m.block_size as int;
                let req = new_m.reqs@[r2];
                let dn = spec_dev_n(req);
                let drec = spec_dev_rec(req);
                &&& forall|c: int, i: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Append
                    && 0 <= i < dn ==>
                    match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                        Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                            == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)),
                        None => true,
                    }
                &&& forall|c: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Overwrite ==>
                    match req.live@[c] {
                        Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, c as nat, drec, dn)),
                        None => false,
                    }
            }),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        reveal(Contexts::priv_unique);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        let req = new_m.reqs@[r2];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        lemma_step_chain_bounds(old_m.reqs@[r2], old_m.max_len as int);
        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < dn
        implies match #[trigger] req.tab@[c]@[block_of(i, bs)] {
            Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            if let Some(bb) = req.tab@[c]@[k] {
                assert(!old_m.spec_holds_live(r, bb as int)) by {
                    if old_m.spec_holds_live(r, bb as int) {
                        let cc = choose|cc: int| 0 <= cc < new_m.decls@.len() && old_m.reqs@[r].live@[cc] == Some(bb);
                        assert(old_m.blocks@[bb as int].state == BlockState::Private);
                        assert(old_m.spec_holds(r, bb as int));
                        assert(old_m.spec_holds_tab(r2, bb as int));
                        assert(old_m.spec_holds(r2, bb as int));
                    }
                };
            }
        };
        assert forall|c: int|
            0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Overwrite
        implies match req.live@[c] {
            Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, c as nat, drec, dn)),
            None => false,
        } by {
            let lb = req.live@[c].unwrap();
            assert(!old_m.spec_holds_live(r, lb as int)) by {
                if old_m.spec_holds_live(r, lb as int) {
                    assert(old_m.spec_holds(r, lb as int));
                    assert(old_m.spec_holds_live(r2, lb as int));
                    assert(old_m.spec_holds(r2, lb as int));
                }
            };
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(80)]
    proof fn lemma_forward_finish_content_inv_r(old_m: &Self, new_m: &Self, r: int, rc: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            new_m.step_inv(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            old_m.reqs@[r].state == RequestState::Running,
            rc == spec_ran_count(old_m.reqs@[r].steps@) as int,
            0 <= rc < old_m.reqs@[r].steps@.len(),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k],
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            spec_ran_count(new_m.reqs@[r].steps@) == (rc + 1) as nat,
            new_m.reqs@[r].steps@.len() == old_m.reqs@[r].steps@.len(),
            forall|j: int| 0 <= j < rc ==> new_m.reqs@[r].steps@[j] == old_m.reqs@[r].steps@[j],
            new_m.reqs@[r].steps@[rc].inputs@.len() == new_m.reqs@[r].steps@[rc].top as int,
            new_m.reqs@[r].steps@[rc].out@.subrange(0, new_m.reqs@[r].steps@[rc].committed_pos as int)
                =~= new_m.reqs@[r].steps@[rc].inputs@.subrange(0, new_m.reqs@[r].steps@[rc].committed_pos as int),
            forall|b: int| 0 <= b < old_m.blocks@.len() && !old_m.spec_holds_live(r, b) ==>
                new_m.blocks@[b] == old_m.blocks@[b],
            ({
                let ns = new_m.reqs@[r].steps@[rc];
                let base = spec_dev_n(old_m.reqs@[r]);
                let bs = new_m.block_size as int;
                &&& ns.base as int == base
                &&& ns.top as int <= new_m.max_len as int
                &&& forall|c: int, k: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Append
                    && 0 <= k < new_m.num_indices as int
                    && step_index(k, base, ns.top as int, bs) ==>
                    match #[trigger] new_m.reqs@[r].tab@[c]@[k] {
                        Some(b) => (b as int) < new_m.blocks@.len()
                            && forall|j: int| 0 <= j < bs && base <= k * bs + j < (ns.top as int) ==>
                                (#[trigger] old_m.blocks@[b as int].val@[j]) == Some(pos_content(
                                    new_m.ver as nat,
                                    c as nat,
                                    new_m.decls@[c].by_content,
                                    ns.inputs@,
                                    k * bs + j,
                                )),
                        None => false,
                    }
                &&& forall|c: int| 0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Overwrite ==>
                    match #[trigger] new_m.reqs@[r].live@[c] {
                        Some(lb) => (lb as int) < new_m.blocks@.len()
                            && new_m.blocks@[lb as int].val@[0] == Some(state_at(
                                new_m.ver as nat,
                                c as nat,
                                ns.inputs@,
                                ns.committed_pos as int,
                            )),
                        None => false,
                    }
            }),
        ensures
            ({
                let bs = new_m.block_size as int;
                let req = new_m.reqs@[r];
                let dn = spec_dev_n(req);
                let drec = spec_dev_rec(req);
                &&& forall|c: int, i: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Append
                    && 0 <= i < dn ==>
                    match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                        Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                            == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)),
                        None => true,
                    }
                &&& forall|c: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Overwrite ==>
                    match req.live@[c] {
                        Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, c as nat, drec, dn)),
                        None => false,
                    }
            }),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::priv_unique);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        let old_req = old_m.reqs@[r];
        let req = new_m.reqs@[r];
        let ns = req.steps@[rc];
        let old_dn = spec_dev_n(old_req);
        let old_drec = spec_dev_rec(old_req);
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        assert(
            old_dn < old_drec.len()
            && dn == ns.committed_pos as int
            && drec == ns.out@
            && old_dn < dn
            && dn <= ns.top as int
            && dn < drec.len()
            && drec.len() >= old_drec.len()
            && drec.subrange(0, old_drec.len() as int) =~= old_drec
            && drec.subrange(0, dn) =~= ns.inputs@.subrange(0, dn)
        ) by {
            reveal(Contexts::step_inv);
            lemma_step_chain_bounds(old_req, old_m.max_len as int);
            lemma_ran_count_props(req.steps@);
            assert(ns.forwarded);
            if rc > 0 {
                assert(req.steps@[rc - 1] == old_req.steps@[rc - 1]);
            }
            assert(drec.subrange(0, old_drec.len() as int) =~= old_drec);
            assert(drec.subrange(0, dn) =~= ns.inputs@.subrange(0, dn));
        };

        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < dn
        implies match #[trigger] req.tab@[c]@[block_of(i, bs)] {
            Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            let j = slot_of(i, bs);
            if let Some(bb) = req.tab@[c]@[k] {
                assert(!old_m.spec_holds_live(r, bb as int)) by {
                    if old_m.spec_holds_live(r, bb as int) {
                        let cc = choose|cc: int| 0 <= cc < new_m.decls@.len() && old_m.reqs@[r].live@[cc] == Some(bb);
                        assert(old_m.reqs@[r].tab@[c]@[k] != Some(bb));
                    }
                };
                assert(new_m.blocks@[bb as int] == old_m.blocks@[bb as int]);
                if i < old_dn {
                    assert(old_req.tab@[c]@[block_of(i, bs)] == Some(bb));
                    assert(old_m.blocks@[bb as int].val@[j]
                        == Some(pos_content(old_m.ver as nat, c as nat, old_m.decls@[c].by_content, old_drec, i)));
                    assert(drec.subrange(0, i + 1) =~= old_drec.subrange(0, i + 1)) by {
                        assert forall|idx: int| 0 <= idx < i + 1 implies drec[idx] == old_drec[idx] by {
                            assert(drec.subrange(0, old_drec.len() as int)[idx] == old_drec[idx]);
                        };
                    };
                    assert(drec[i] == old_drec[i]);
                    assert(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)
                        == pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, old_drec, i));
                } else {
                    assert(old_dn <= i < ns.top as int);
                    assert(k * bs + j == i);
                    assert(step_index(k, old_dn, ns.top as int, bs)) by (nonlinear_arith)
                        requires bs >= 1, 0 <= j < bs, k * bs + j == i, old_dn <= i < ns.top as int;
                    assert(new_m.reqs@[r].tab@[c]@[k] == Some(bb));
                    assert(old_m.blocks@[bb as int].val@[j]
                        == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, ns.inputs@, k * bs + j)));
                    assert(drec.subrange(0, i + 1) =~= ns.inputs@.subrange(0, i + 1)) by {
                        assert forall|idx: int| 0 <= idx < i + 1 implies drec[idx] == ns.inputs@[idx] by {
                            assert(drec.subrange(0, dn)[idx] == ns.inputs@.subrange(0, dn)[idx]);
                        };
                    };
                    assert(drec.subrange(0, i + 1)[i] == ns.inputs@.subrange(0, i + 1)[i]);
                    assert(drec[i] == ns.inputs@[i]);
                    assert(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)
                        == pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, ns.inputs@, i));
                }
            }
        };
        assert forall|c: int|
            0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Overwrite
        implies match req.live@[c] {
            Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, c as nat, drec, dn)),
            None => false,
        } by {
            assert(state_at(new_m.ver as nat, c as nat, drec, dn)
                == state_at(new_m.ver as nat, c as nat, ns.inputs@, ns.committed_pos as int));
        };
    }

    proof fn lemma_forward_finish_content_inv(old_m: &Self, new_m: &Self, r: int, rc: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            new_m.step_inv(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.blocks@.len() == old_m.blocks@.len(),
            old_m.reqs@[r].state == RequestState::Running,
            rc == spec_ran_count(old_m.reqs@[r].steps@) as int,
            0 <= rc < old_m.reqs@[r].steps@.len(),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k],
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            spec_ran_count(new_m.reqs@[r].steps@) == (rc + 1) as nat,
            new_m.reqs@[r].steps@.len() == old_m.reqs@[r].steps@.len(),
            forall|j: int| 0 <= j < rc ==> new_m.reqs@[r].steps@[j] == old_m.reqs@[r].steps@[j],
            new_m.reqs@[r].steps@[rc].inputs@.len() == new_m.reqs@[r].steps@[rc].top as int,
            new_m.reqs@[r].steps@[rc].out@.subrange(0, new_m.reqs@[r].steps@[rc].committed_pos as int)
                =~= new_m.reqs@[r].steps@[rc].inputs@.subrange(0, new_m.reqs@[r].steps@[rc].committed_pos as int),
            forall|b: int| 0 <= b < old_m.blocks@.len() && !old_m.spec_holds_live(r, b) ==>
                new_m.blocks@[b] == old_m.blocks@[b],
            ({
                let ns = new_m.reqs@[r].steps@[rc];
                let base = spec_dev_n(old_m.reqs@[r]);
                let bs = new_m.block_size as int;
                &&& ns.base as int == base
                &&& ns.top as int <= new_m.max_len as int
                &&& forall|c: int, k: int|
                    0 <= c < new_m.decls@.len()
                    && new_m.decls@[c].kind == Kind::Append
                    && 0 <= k < new_m.num_indices as int
                    && step_index(k, base, ns.top as int, bs) ==>
                    match #[trigger] new_m.reqs@[r].tab@[c]@[k] {
                        Some(b) => (b as int) < new_m.blocks@.len()
                            && forall|j: int| 0 <= j < bs && base <= k * bs + j < (ns.top as int) ==>
                                (#[trigger] old_m.blocks@[b as int].val@[j]) == Some(pos_content(
                                    new_m.ver as nat,
                                    c as nat,
                                    new_m.decls@[c].by_content,
                                    ns.inputs@,
                                    k * bs + j,
                                )),
                        None => false,
                    }
                &&& forall|c: int| 0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Overwrite ==>
                    match #[trigger] new_m.reqs@[r].live@[c] {
                        Some(lb) => (lb as int) < new_m.blocks@.len()
                            && new_m.blocks@[lb as int].val@[0] == Some(state_at(
                                new_m.ver as nat,
                                c as nat,
                                ns.inputs@,
                                ns.committed_pos as int,
                            )),
                        None => false,
                    }
            }),
        ensures
            new_m.content_inv(),
    {
        reveal(Contexts::content_inv);
        let bs = new_m.block_size as int;
        assert forall|r2: int| 0 <= r2 < new_m.reqs@.len() && (#[trigger] new_m.reqs@[r2]).state == RequestState::Running
        implies {
            let req = new_m.reqs@[r2];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < new_m.decls@.len()
                && new_m.decls@[c].kind == Kind::Append
                && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                        == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < new_m.decls@.len()
                && new_m.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        } by {
            if r2 != r {
                Self::lemma_forward_finish_content_inv_other(old_m, new_m, r, r2);
            } else {
                Self::lemma_forward_finish_content_inv_r(old_m, new_m, r, rc);
            }
        };
    }

    #[verifier::opaque]
    spec fn spec_forward_appended_frame(
        pre: Contexts,
        mid: Contexts,
        r: int,
        base: int,
        top: int,
        inputs: Seq<Token>,
    ) -> bool {
        let bs = pre.block_size as int;
        &&& spec_same_config(pre, mid)
        &&& mid.ver == pre.ver
        &&& mid.ever == pre.ever
        &&& mid.used@ == pre.used@
        &&& mid.free_count == pre.free_count
        &&& mid.reqs@ == pre.reqs@
        &&& forall|b: int| 0 <= b < mid.blocks@.len() ==> {
            &&& mid.blocks@[b].state == pre.blocks@[b].state
            &&& mid.blocks@[b].group == pre.blocks@[b].group
            &&& mid.blocks@[b].key == pre.blocks@[b].key
        }
        &&& forall|b: int, j: int|
            0 <= b < mid.blocks@.len() && 0 <= j < bs
            && (#[trigger] mid.blocks@[b].val@[j]) != pre.blocks@[b].val@[j] ==>
            exists|cc: int, kk: int|
                0 <= cc < mid.decls@.len()
                && mid.decls@[cc].kind == Kind::Append
                && 0 <= kk < mid.num_indices as int
                && pre.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                && base <= kk * bs + j < top
        &&& forall|cc: int, kk: int|
            0 <= cc < mid.decls@.len()
            && mid.decls@[cc].kind == Kind::Append
            && 0 <= kk < mid.num_indices as int
            && step_index(kk, base, top, bs) ==>
            match #[trigger] pre.reqs@[r].tab@[cc]@[kk] {
                Some(b) => (b as int) < mid.blocks@.len()
                    && forall|j: int| 0 <= j < bs && base <= kk * bs + j < top ==>
                        (#[trigger] mid.blocks@[b as int].val@[j]) == Some(pos_content(
                            pre.ver as nat,
                            cc as nat,
                            pre.decls@[cc].by_content,
                            inputs,
                            kk * bs + j,
                        )),
                None => false,
            }
    }

    #[verifier::opaque]
    spec fn spec_forward_live_frame(
        mid: Contexts,
        post: Contexts,
        r: int,
        rc: int,
        base: int,
        top: int,
        m: int,
        out: Seq<Token>,
        inputs: Seq<Token>,
    ) -> bool {
        let os = mid.reqs@[r].steps@[rc];
        let nc = mid.decls@.len() as int;
        let ni = mid.num_indices as int;
        &&& spec_same_config(mid, post)
        &&& post.ver == mid.ver
        &&& post.ever == mid.ever
        &&& post.used@ == mid.used@
        &&& post.free_count == mid.free_count
        &&& post.reqs@.len() == mid.reqs@.len()
        &&& forall|rr: int| 0 <= rr < mid.reqs@.len() && rr != r ==>
            post.reqs@[rr] == mid.reqs@[rr]
        &&& post.reqs@[r].state == RequestState::Running
        &&& post.reqs@[r].rec@ == mid.reqs@[r].rec@
        &&& post.reqs@[r].n == mid.reqs@[r].n
        &&& post.reqs@[r].group == mid.reqs@[r].group
        &&& spec_tab_eq(post.reqs@[r].tab@, mid.reqs@[r].tab@, nc, ni)
        &&& post.reqs@[r].live@ == mid.reqs@[r].live@
        &&& post.reqs@[r].steps@.len() == mid.reqs@[r].steps@.len()
        &&& forall|j: int| 0 <= j < mid.reqs@[r].steps@.len() && j != rc ==>
            post.reqs@[r].steps@[j] == mid.reqs@[r].steps@[j]
        &&& ({
            let ns = post.reqs@[r].steps@[rc];
            &&& ns.bound == os.bound
            &&& ns.forwarded
            &&& ns.base as int == base
            &&& ns.top as int == top
            &&& ns.committed_pos as int == m
            &&& ns.out@ =~= out
            &&& ns.inputs@ == inputs
            &&& spec_tab_eq(ns.blocks@, os.blocks@, nc, ni)
        })
        &&& forall|b: int| 0 <= b < post.blocks@.len() ==> {
            &&& post.blocks@[b].state == mid.blocks@[b].state
            &&& post.blocks@[b].group == mid.blocks@[b].group
            &&& post.blocks@[b].key == mid.blocks@[b].key
        }
        &&& forall|b: int| 0 <= b < post.blocks@.len() && !mid.spec_holds_live(r, b) ==>
            post.blocks@[b] == mid.blocks@[b]
        &&& forall|b: int, j: int|
            0 <= b < post.blocks@.len() && 1 <= j < post.block_size as int ==>
            post.blocks@[b].val@[j] == mid.blocks@[b].val@[j]
        &&& forall|cc: int| 0 <= cc < nc && mid.decls@[cc].kind == Kind::Overwrite ==>
            match #[trigger] mid.reqs@[r].live@[cc] {
                Some(lb) => (lb as int) < post.blocks@.len()
                    && post.blocks@[lb as int].val@[0] == Some(state_at(
                        mid.ver as nat,
                        cc as nat,
                        inputs,
                        m,
                    )),
                None => false,
            }
    }

    fn forward_write_appended(
        &mut self,
        r: usize,
        base: usize,
        top: usize,
        inputs: Ghost<Seq<Token>>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            base as int == spec_dev_n(old(self).reqs@[r as int]),
            (base as int) < (top as int) <= spec_upper(old(self).reqs@[r as int]),
            inputs@.len() == top as int,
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
            Self::spec_forward_appended_frame(*old(self), *final(self), r as int, base as int, top as int, inputs@),
            forall|cc: int, kk: int|
                0 <= cc < final(self).decls@.len()
                && final(self).decls@[cc].kind == Kind::Append
                && 0 <= kk < final(self).num_indices as int
                && step_index(kk, base as int, top as int, final(self).block_size as int) ==>
                match #[trigger] final(self).reqs@[r as int].tab@[cc]@[kk] {
                    Some(b) => (b as int) < final(self).blocks@.len()
                        && forall|j: int| 0 <= j < final(self).block_size as int
                            && (base as int) <= kk * (final(self).block_size as int) + j < (top as int) ==>
                            (#[trigger] final(self).blocks@[b as int].val@[j]) == Some(pos_content(
                                final(self).ver as nat,
                                cc as nat,
                                final(self).decls@[cc].by_content,
                                inputs@,
                                kk * (final(self).block_size as int) + j,
                            )),
                    None => false,
                },
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let bs = self.block_size;
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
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
                base as int == spec_dev_n(self.reqs@[r as int]),
                (base as int) < (top as int) <= spec_upper(self.reqs@[r as int]),
                inputs@.len() == top as int,
                forall|b: int| 0 <= b < self.blocks@.len() ==> {
                    &&& self.blocks@[b].state == old(self).blocks@[b].state
                    &&& self.blocks@[b].group == old(self).blocks@[b].group
                    &&& self.blocks@[b].key == old(self).blocks@[b].key
                },
                forall|b: int, j: int|
                    0 <= b < self.blocks@.len() && 0 <= j < bs as int
                    && (#[trigger] self.blocks@[b].val@[j]) != old(self).blocks@[b].val@[j] ==>
                    exists|cc: int, kk: int|
                        0 <= cc < nc as int
                        && self.decls@[cc].kind == Kind::Append
                        && 0 <= kk < ni as int
                        && old(self).reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                        && (base as int) <= kk * (bs as int) + j < (top as int),
                forall|cc: int, kk: int|
                    0 <= cc < c as int
                    && self.decls@[cc].kind == Kind::Append
                    && 0 <= kk < ni as int
                    && step_index(kk, base as int, top as int, bs as int) ==>
                    match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                        Some(b) => (b as int) < self.blocks@.len()
                            && forall|j: int| 0 <= j < bs as int && (base as int) <= kk * (bs as int) + j < (top as int) ==>
                                (#[trigger] self.blocks@[b as int].val@[j]) == Some(pos_content(
                                    self.ver as nat,
                                    cc as nat,
                                    self.decls@[cc].by_content,
                                    inputs@,
                                    kk * (bs as int) + j,
                                )),
                        None => false,
                    },
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.wf(),
                        0 <= c < nc,
                        0 <= k <= ni,
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        bs == self.block_size,
                        (r as int) < self.reqs@.len(),
                        self.decls@[c as int].kind == Kind::Append,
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
                        base as int == spec_dev_n(self.reqs@[r as int]),
                        (base as int) < (top as int) <= spec_upper(self.reqs@[r as int]),
                        inputs@.len() == top as int,
                        forall|b: int| 0 <= b < self.blocks@.len() ==> {
                            &&& self.blocks@[b].state == old(self).blocks@[b].state
                            &&& self.blocks@[b].group == old(self).blocks@[b].group
                            &&& self.blocks@[b].key == old(self).blocks@[b].key
                        },
                        forall|b: int, j: int|
                            0 <= b < self.blocks@.len() && 0 <= j < bs as int
                            && (#[trigger] self.blocks@[b].val@[j]) != old(self).blocks@[b].val@[j] ==>
                            exists|cc: int, kk: int|
                                0 <= cc < nc as int
                                && self.decls@[cc].kind == Kind::Append
                                && 0 <= kk < ni as int
                                && old(self).reqs@[r as int].tab@[cc]@[kk] == Some(b as usize)
                                && (base as int) <= kk * (bs as int) + j < (top as int),
                        forall|cc: int, kk: int|
                            ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                            && self.decls@[cc].kind == Kind::Append
                            && step_index(kk, base as int, top as int, bs as int) ==>
                            match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                                Some(b) => (b as int) < self.blocks@.len()
                                    && forall|j: int| 0 <= j < bs as int && (base as int) <= kk * (bs as int) + j < (top as int) ==>
                                        (#[trigger] self.blocks@[b as int].val@[j]) == Some(pos_content(
                                            self.ver as nat,
                                            cc as nat,
                                            self.decls@[cc].by_content,
                                            inputs@,
                                            kk * (bs as int) + j,
                                        )),
                                None => false,
                            },
                    decreases ni - k,
                {
                    proof {
                        assert(((k as int) + 1) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                            requires k < ni, bs >= 1;
                        assert((k as int) * (bs as int) <= ((k as int) + 1) * (bs as int)) by (nonlinear_arith)
                            requires k >= 0, bs >= 1;
                    }
                    let start = k * bs;
                    let end = (k + 1) * bs;
                    if start < top && end > base {
                        let b = match self.reqs[r].tab[c][k] {
                            Some(b) => b,
                            None => {
                                proof {
                                    reveal(Contexts::step_inv);
                                    lemma_step_chain_bounds(self.reqs@[r as int], self.max_len as int);
                                    assert(step_index(k as int, self.reqs@[r as int].n as int, spec_upper(self.reqs@[r as int]), bs as int));
                                    assert(false);
                                }
                                0
                            }
                        };
                        let ghost pre_b = *self;
                        self.write_step_block(r, c, k, b, base, top, inputs);
                        proof {
                            assert forall|bb: int, j: int|
                                0 <= bb < self.blocks@.len() && 0 <= j < bs as int
                                && (#[trigger] self.blocks@[bb].val@[j]) != old(self).blocks@[bb].val@[j]
                            implies exists|cc: int, kk: int|
                                0 <= cc < nc as int
                                && self.decls@[cc].kind == Kind::Append
                                && 0 <= kk < ni as int
                                && old(self).reqs@[r as int].tab@[cc]@[kk] == Some(bb as usize)
                                && (base as int) <= kk * (bs as int) + j < (top as int)
                            by {
                                if bb == b as int && self.blocks@[bb].val@[j] != pre_b.blocks@[bb].val@[j] {
                                    assert((base as int) <= (k as int) * (bs as int) + j < (top as int));
                                    assert(old(self).reqs@[r as int].tab@[c as int]@[k as int] == Some(bb as usize));
                                } else {
                                    assert(pre_b.blocks@[bb].val@[j] != old(self).blocks@[bb].val@[j]);
                                }
                            };
                            reveal(Contexts::priv_unique);
                            assert forall|cc: int, kk: int|
                                ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                                && self.decls@[cc].kind == Kind::Append
                                && step_index(kk, base as int, top as int, bs as int)
                            implies match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                                Some(b2) => (b2 as int) < self.blocks@.len()
                                    && forall|j: int| 0 <= j < bs as int && (base as int) <= kk * (bs as int) + j < (top as int) ==>
                                        (#[trigger] self.blocks@[b2 as int].val@[j]) == Some(pos_content(
                                            self.ver as nat,
                                            cc as nat,
                                            self.decls@[cc].by_content,
                                            inputs@,
                                            kk * (bs as int) + j,
                                        )),
                                None => false,
                            } by {
                                let b2 = self.reqs@[r as int].tab@[cc]@[kk].unwrap();
                                assert(b2 != b) by {
                                    if b2 == b {
                                        assert(cc == c as int && kk == k as int);
                                    }
                                };
                                assert(self.blocks@[b2 as int] == pre_b.blocks@[b2 as int]);
                            };
                        }
                    }
                    k = k + 1;
                }
            }
            c = c + 1;
        }
        proof {
            reveal(Contexts::spec_forward_appended_frame);
        }
    }

    fn forward_write_live(&mut self, r: usize, m: usize, inputs: Ghost<Seq<Token>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (m as int) <= inputs@.len(),
        ensures
            final(self).config_wf(),
            final(self).block_inv(),
            final(self).count_inv(),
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
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].state == old(self).blocks@[b].state
                &&& final(self).blocks@[b].group == old(self).blocks@[b].group
                &&& final(self).blocks@[b].key == old(self).blocks@[b].key
            },
            forall|b: int| 0 <= b < final(self).blocks@.len() && !old(self).spec_holds_live(r as int, b) ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            forall|b: int, j: int|
                0 <= b < final(self).blocks@.len() && 1 <= j < final(self).block_size as int ==>
                final(self).blocks@[b].val@[j] == old(self).blocks@[b].val@[j],
            forall|cc: int| 0 <= cc < final(self).decls@.len() && final(self).decls@[cc].kind == Kind::Overwrite ==>
                match #[trigger] final(self).reqs@[r as int].live@[cc] {
                    Some(lb) => (lb as int) < final(self).blocks@.len()
                        && final(self).blocks@[lb as int].val@[0] == Some(state_at(
                            final(self).ver as nat,
                            cc as nat,
                            inputs@,
                            m as int,
                        )),
                    None => false,
                },
    {
        let nc = self.decls.len();
        let bs = self.block_size;
        let g = self.reqs[r].group;
        let ghost pre_live = *self;
        let mut c: usize = 0;
        while c < nc
            invariant
                pre_live.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@ == pre_live.reqs@,
                self.decls@ == pre_live.decls@,
                self.caps@ == pre_live.caps@,
                self.used@ == pre_live.used@,
                self.free_count == pre_live.free_count,
                self.ver == pre_live.ver,
                self.ever == pre_live.ever,
                self.block_size == pre_live.block_size,
                self.max_len == pre_live.max_len,
                self.max_bound == pre_live.max_bound,
                self.max_in_flight == pre_live.max_in_flight,
                self.num_indices == pre_live.num_indices,
                self.blocks@.len() == pre_live.blocks@.len(),
                self.config_wf(),
                self.block_inv(),
                self.count_inv(),
                pre_live.reqs@[r as int].state == RequestState::Running,
                g == self.reqs@[r as int].group,
                forall|b: int| 0 <= b < self.blocks@.len() ==> {
                    &&& self.blocks@[b].state == pre_live.blocks@[b].state
                    &&& self.blocks@[b].group == pre_live.blocks@[b].group
                    &&& self.blocks@[b].key == pre_live.blocks@[b].key
                },
                forall|b: int| 0 <= b < self.blocks@.len() && !pre_live.spec_holds_live(r as int, b) ==>
                    self.blocks@[b] == pre_live.blocks@[b],
                forall|b: int, j: int|
                    0 <= b < self.blocks@.len() && 1 <= j < bs as int ==>
                    self.blocks@[b].val@[j] == pre_live.blocks@[b].val@[j],
                forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Overwrite ==>
                    match #[trigger] self.reqs@[r as int].live@[cc] {
                        Some(lb) => (lb as int) < self.blocks@.len()
                            && self.blocks@[lb as int].val@[0] == Some(state_at(
                                self.ver as nat,
                                cc as nat,
                                inputs@,
                                m as int,
                            )),
                        None => false,
                    },
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Overwrite) {
                let lb = match self.reqs[r].live[c] {
                    Some(lb) => lb,
                    None => {
                        proof { assert(false); }
                        0
                    }
                };
                let ghost prev_blocks = self.blocks@;
                let ghost lval = prev_blocks[lb as int].val@.update(
                    0,
                    Some(state_at(self.ver as nat, c as nat, inputs@, m as int)),
                );
                self.blocks.set(lb, Block {
                    state: BlockState::Private,
                    group: Some(g),
                    key: None,
                    val: Ghost(lval),
                });
                proof {
                    Self::lemma_same_group_nonfree_counts(prev_blocks, self.blocks@, lb as int, self.caps@.len());
                    assert(pre_live.spec_holds_live(r as int, lb as int));
                    reveal(Contexts::priv_unique);
                    assert forall|cc: int| 0 <= cc < c as int && self.decls@[cc].kind == Kind::Overwrite
                    implies match #[trigger] self.reqs@[r as int].live@[cc] {
                        Some(lb2) => (lb2 as int) < self.blocks@.len()
                            && self.blocks@[lb2 as int].val@[0] == Some(state_at(
                                self.ver as nat,
                                cc as nat,
                                inputs@,
                                m as int,
                            )),
                        None => false,
                    } by {
                        let lb2 = self.reqs@[r as int].live@[cc].unwrap();
                        assert(lb2 != lb);
                    };
                }
            }
            c = c + 1;
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    proof fn lemma_forward_finish_basic_wf(pre_live: &Self, pre_set: &Self, post: &Self, r: int)
        requires
            pre_live.wf(),
            pre_set.config_wf(),
            pre_set.block_inv(),
            pre_set.count_inv(),
            0 <= r < pre_live.reqs@.len(),
            spec_same_config(*pre_live, *pre_set),
            spec_same_config(*pre_set, *post),
            pre_set.ver == pre_live.ver,
            post.ver == pre_set.ver,
            pre_set.ever == pre_live.ever,
            post.ever == pre_set.ever,
            pre_set.used@ == pre_live.used@,
            post.used@ == pre_set.used@,
            pre_set.free_count == pre_live.free_count,
            post.free_count == pre_set.free_count,
            post.outputs == pre_set.outputs,
            pre_set.reqs@ == pre_live.reqs@,
            post.reqs@.len() == pre_set.reqs@.len(),
            forall|rr: int| 0 <= rr < pre_set.reqs@.len() && rr != r ==> post.reqs@[rr] == pre_set.reqs@[rr],
            post.blocks@ == pre_set.blocks@,
            forall|b: int| 0 <= b < pre_live.blocks@.len() ==> {
                &&& pre_set.blocks@[b].state == pre_live.blocks@[b].state
                &&& pre_set.blocks@[b].group == pre_live.blocks@[b].group
                &&& pre_set.blocks@[b].key == pre_live.blocks@[b].key
            },
            pre_live.reqs@[r].state == RequestState::Running,
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].rec@ == pre_live.reqs@[r].rec@,
            post.reqs@[r].n == pre_live.reqs@[r].n,
            post.reqs@[r].group == pre_live.reqs@[r].group,
            post.reqs@[r].steps@.len() == pre_live.reqs@[r].steps@.len(),
            spec_upper(post.reqs@[r]) == spec_upper(pre_live.reqs@[r]),
            post.reqs@[r].tab@.len() == pre_live.decls@.len(),
            forall|cc: int| 0 <= cc < pre_live.decls@.len() ==>
                (#[trigger] post.reqs@[r].tab@[cc])@ =~= pre_live.reqs@[r].tab@[cc]@,
            post.reqs@[r].live@ =~= pre_live.reqs@[r].live@,
        ensures
            post.config_wf(),
            post.block_inv(),
            post.count_inv(),
            post.req_inv(),
    {
        Self::lemma_same_blocks_preserves_block_count_inv(pre_set, post);
        assert(post.config_wf()) by {
            assert(post.state_config_wf());
        };
        assert(post.req_inv()) by {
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
                                    &&& k * (post.block_size as int) < spec_upper(req)
                                    &&& ((k + 1) * (post.block_size as int) > req.n as int ==>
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
                    assert forall|cc: int| 0 <= cc < post.decls@.len() implies
                        (#[trigger] post.reqs@[rr].tab@[cc])@ =~= pre_live.reqs@[rr].tab@[cc]@
                    by {};
                    assert(post.reqs@[rr].live@ =~= pre_live.reqs@[rr].live@);
                } else {
                    assert(post.reqs@[rr] == pre_live.reqs@[rr]);
                }
            };
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(80)]
    fn forward_write_live_and_mark(
        &mut self,
        r: usize,
        rc: usize,
        base: usize,
        top: usize,
        m: usize,
        out: Vec<Token>,
        inputs: Ghost<Seq<Token>>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            rc as nat == spec_ran_count(old(self).reqs@[r as int].steps@),
            (rc as int) < old(self).reqs@[r as int].steps@.len(),
            base as int == spec_dev_n(old(self).reqs@[r as int]),
            top as int == (base as int) + (old(self).reqs@[r as int].steps@[rc as int].bound as int),
            (top as int) <= (old(self).max_len as int),
            base < m,
            m <= top,
            out@.len() >= spec_dev_rec(old(self).reqs@[r as int]).len(),
            (m as int) < out@.len(),
            out@.subrange(0, spec_dev_rec(old(self).reqs@[r as int]).len() as int) =~= spec_dev_rec(old(self).reqs@[r as int]),
            inputs@.len() == top as int,
            out@.subrange(0, m as int) =~= inputs@.subrange(0, m as int),
            forall|cc: int, kk: int|
                0 <= cc < old(self).decls@.len()
                && old(self).decls@[cc].kind == Kind::Append
                && 0 <= kk < old(self).num_indices as int
                && step_index(kk, base as int, top as int, old(self).block_size as int) ==>
                match #[trigger] old(self).reqs@[r as int].tab@[cc]@[kk] {
                    Some(b) => (b as int) < old(self).blocks@.len()
                        && forall|j: int| 0 <= j < old(self).block_size as int
                            && (base as int) <= kk * (old(self).block_size as int) + j < (top as int) ==>
                            (#[trigger] old(self).blocks@[b as int].val@[j]) == Some(pos_content(
                                old(self).ver as nat,
                                cc as nat,
                                old(self).decls@[cc].by_content,
                                inputs@,
                                kk * (old(self).block_size as int) + j,
                            )),
                    None => false,
                },
        ensures
            final(self).wf(),
            Self::spec_forward_live_frame(*old(self), *final(self), r as int, rc as int, base as int, top as int, m as int, out@, inputs@),
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].n == old(self).reqs@[r as int].n,
            spec_ran_count(final(self).reqs@[r as int].steps@) == (rc as nat) + 1,
    {
        let ghost out_spec = out@;
        let ghost pre_live = *self;
        self.forward_write_live(r, m, inputs);
        let ghost pre_set = *self;

        let mut req = Request {
            state: RequestState::Done,
            rec: Vec::new(),
            n: 0,
            group: 0,
            tab: Vec::new(),
            live: Vec::new(),
            steps: Vec::new(),
        };
        self.reqs.set_and_swap(r, &mut req);
        let mut step = Step {
            bound: 0,
            blocks: Vec::new(),
            forwarded: false,
            base: 0,
            top: 0,
            committed_pos: 0,
            out: Vec::new(),
            inputs: Ghost(Seq::empty()),
        };
        req.steps.set_and_swap(rc, &mut step);
        step.forwarded = true;
        step.base = base;
        step.top = top;
        step.committed_pos = m;
        step.out = out;
        step.inputs = inputs;
        req.steps.set_and_swap(rc, &mut step);
        self.reqs.set_and_swap(r, &mut req);

        proof {
            assert(self.reqs@[r as int].tab@ == pre_live.reqs@[r as int].tab@);
            assert(self.reqs@[r as int].live@ == pre_live.reqs@[r as int].live@);
            assert(self.config_wf()) by {
                assert(self.state_config_wf());
            };
            Self::lemma_forward_finish_step_inv(&pre_live, self, r as int, rc as int);
            Self::lemma_forward_finish_basic_wf(&pre_live, &pre_set, self, r as int);
            Self::lemma_forward_finish_content_inv(&pre_live, self, r as int, rc as int);
            Self::lemma_same_holds_preserves_retained_priv(&pre_live, self);
            Self::lemma_forward_live_frame_pack(&pre_live, &pre_set, self, r as int, rc as int, base as int, top as int, m as int, out_spec, inputs@);
        }
    }

    proof fn lemma_forward_live_frame_pack(
        pre_live: &Self,
        pre_set: &Self,
        post: &Self,
        r: int,
        rc: int,
        base: int,
        top: int,
        m: int,
        out: Seq<Token>,
        inputs: Seq<Token>,
    )
        requires
            pre_live.wf(),
            0 <= r < pre_live.reqs@.len(),
            0 <= rc < pre_live.reqs@[r].steps@.len(),
            spec_same_config(*pre_live, *pre_set),
            spec_same_config(*pre_set, *post),
            pre_set.ver == pre_live.ver,
            post.ver == pre_set.ver,
            pre_set.ever == pre_live.ever,
            post.ever == pre_set.ever,
            pre_set.used@ == pre_live.used@,
            post.used@ == pre_set.used@,
            pre_set.free_count == pre_live.free_count,
            post.free_count == pre_set.free_count,
            pre_set.reqs@ == pre_live.reqs@,
            post.reqs@.len() == pre_set.reqs@.len(),
            forall|rr: int| 0 <= rr < pre_set.reqs@.len() && rr != r ==> post.reqs@[rr] == pre_set.reqs@[rr],
            post.blocks@ == pre_set.blocks@,
            post.reqs@[r].state == RequestState::Running,
            post.reqs@[r].rec@ == pre_live.reqs@[r].rec@,
            post.reqs@[r].n == pre_live.reqs@[r].n,
            post.reqs@[r].group == pre_live.reqs@[r].group,
            post.reqs@[r].tab@ == pre_live.reqs@[r].tab@,
            post.reqs@[r].live@ == pre_live.reqs@[r].live@,
            post.reqs@[r].steps@.len() == pre_live.reqs@[r].steps@.len(),
            forall|j: int| 0 <= j < pre_live.reqs@[r].steps@.len() && j != rc ==>
                post.reqs@[r].steps@[j] == pre_live.reqs@[r].steps@[j],
            ({
                let os = pre_live.reqs@[r].steps@[rc];
                let ns = post.reqs@[r].steps@[rc];
                &&& ns.bound == os.bound
                &&& ns.forwarded
                &&& ns.base as int == base
                &&& ns.top as int == top
                &&& ns.committed_pos as int == m
                &&& ns.out@ =~= out
                &&& ns.inputs@ == inputs
                &&& ns.blocks@ == os.blocks@
            }),
            forall|b: int| 0 <= b < pre_live.blocks@.len() ==> {
                &&& pre_set.blocks@[b].state == pre_live.blocks@[b].state
                &&& pre_set.blocks@[b].group == pre_live.blocks@[b].group
                &&& pre_set.blocks@[b].key == pre_live.blocks@[b].key
                &&& pre_set.blocks@[b].val@.len() == pre_live.block_size as int
                &&& forall|j: int| 1 <= j < pre_live.block_size as int ==>
                    pre_set.blocks@[b].val@[j] == pre_live.blocks@[b].val@[j]
            },
            forall|b: int| 0 <= b < pre_live.blocks@.len() && !pre_live.spec_holds_live(r, b) ==>
                pre_set.blocks@[b] == pre_live.blocks@[b],
            forall|cc: int| 0 <= cc < pre_live.decls@.len() && pre_live.decls@[cc].kind == Kind::Overwrite ==>
                match #[trigger] pre_live.reqs@[r].live@[cc] {
                    Some(lb) => (lb as int) < pre_set.blocks@.len()
                        && pre_set.blocks@[lb as int].val@[0] == Some(state_at(
                            pre_live.ver as nat,
                            cc as nat,
                            inputs,
                            m,
                        )),
                    None => false,
                },
        ensures
            Self::spec_forward_live_frame(*pre_live, *post, r, rc, base, top, m, out, inputs),
    {
        reveal(Contexts::spec_forward_live_frame);
        reveal(Contexts::step_inv);
        assert(spec_tab_eq(post.reqs@[r].tab@, pre_live.reqs@[r].tab@, pre_live.decls@.len() as int, pre_live.num_indices as int));
        assert(spec_tab_eq(post.reqs@[r].steps@[rc].blocks@, pre_live.reqs@[r].steps@[rc].blocks@, pre_live.decls@.len() as int, pre_live.num_indices as int));
    }

    #[verifier::rlimit(30)]
    proof fn lemma_forward_slot(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        r: usize,
        rc: int,
        base: int,
        top: int,
        m: int,
        out: Seq<Token>,
        inputs: Seq<Token>,
        b: int,
        j: int,
    )
        requires
            pre.wf(),
            mid.wf(),
            post.wf(),
            (r as int) < pre.reqs@.len(),
            pre.reqs@[r as int].state == RequestState::Running,
            rc == spec_ran_count(pre.reqs@[r as int].steps@) as int,
            0 <= rc < pre.reqs@[r as int].steps@.len(),
            base == spec_dev_n(pre.reqs@[r as int]),
            top == base + (pre.reqs@[r as int].steps@[rc].bound as int),
            Self::spec_forward_appended_frame(pre, mid, r as int, base, top, inputs),
            Self::spec_forward_live_frame(mid, post, r as int, rc, base, top, m, out, inputs),
            0 <= b < pre.blocks@.len(),
            0 <= j < pre.block_size as int,
        ensures
            post.blocks@[b].state == pre.blocks@[b].state,
            post.blocks@[b].group == pre.blocks@[b].group,
            post.blocks@[b].key == pre.blocks@[b].key,
            post.blocks@[b].val@.len() == pre.block_size as int,
            ({
                let nc = pre.decls@.len() as int;
                let ni = pre.num_indices as int;
                let bs = pre.block_size as int;
                let s = pre.reqs@[r as int].steps@[rc];
                if exists|c: int, k: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Append
                    && 0 <= k < ni
                    && s.blocks@[c]@[k] == Some(b as usize)
                    && base <= k * bs + j < top
                {
                    forall|c: int, k: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && s.blocks@[c]@[k] == Some(b as usize)
                        && base <= k * bs + j < top ==>
                        post.blocks@[b].val@[j] == Some(pos_content(
                            pre.ver as nat,
                            c as nat,
                            pre.decls@[c].by_content,
                            inputs,
                            k * bs + j,
                        ))
                } else if j == 0 && exists|c: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                    && pre.reqs@[r as int].live@[c] == Some(b as usize)
                {
                    forall|c: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                        && pre.reqs@[r as int].live@[c] == Some(b as usize) ==>
                        post.blocks@[b].val@[0] == Some(state_at(
                            pre.ver as nat,
                            c as nat,
                            inputs,
                            m,
                        ))
                } else {
                    post.blocks@[b].val@[j] == pre.blocks@[b].val@[j]
                }
            }),
    {
        reveal(Contexts::spec_forward_appended_frame);
        reveal(Contexts::spec_forward_live_frame);
        reveal(Contexts::step_inv);
        reveal(Contexts::priv_unique);
        let nc = pre.decls@.len() as int;
        let ni = pre.num_indices as int;
        let bs = pre.block_size as int;
        let req = pre.reqs@[r as int];
        let s = req.steps@[rc];
        lemma_step_chain_bounds(req, pre.max_len as int);
        let step_top_bound = req.n as int + spec_sum_bounds(req.steps@.subrange(0, rc + 1)) as int;
        assert(req.steps@.subrange(0, rc + 1).drop_last() =~= req.steps@.subrange(0, rc));
        assert(req.steps@.subrange(0, rc + 1).last() == s);
        assert(req.n as int <= base);
        assert(top <= step_top_bound) by {
            if rc == 0 {
                assert(req.steps@.subrange(0, 0) =~= Seq::empty());
                assert(base == req.n as int);
            } else {
                assert(req.steps@[rc - 1].committed_pos as int <= req.steps@[rc - 1].top as int);
                assert(req.steps@[rc - 1].top as int <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, rc)) as int);
            }
        };
        if exists|c: int, k: int|
            0 <= c < nc && pre.decls@[c].kind == Kind::Append
            && 0 <= k < ni
            && s.blocks@[c]@[k] == Some(b as usize)
            && base <= k * bs + j < top
        {
            assert forall|c: int, k: int|
                0 <= c < nc && pre.decls@[c].kind == Kind::Append
                && 0 <= k < ni
                && s.blocks@[c]@[k] == Some(b as usize)
                && base <= k * bs + j < top
            implies post.blocks@[b].val@[j] == Some(pos_content(
                pre.ver as nat,
                c as nat,
                pre.decls@[c].by_content,
                inputs,
                k * bs + j,
            )) by {
                assert(step_index(k, base, top, bs)) by {
                    assert(k * bs <= k * bs + j && k * bs + j < (k + 1) * bs) by (nonlinear_arith)
                        requires 0 <= j < bs;
                };
                assert(step_index(k, req.n as int, step_top_bound, bs));
                assert(req.tab@[c]@[k] == s.blocks@[c]@[k]);
                assert(req.tab@[c]@[k] == Some(b as usize));
                assert(!mid.spec_holds_live(r as int, b)) by {
                    if mid.spec_holds_live(r as int, b) {
                        let lc = choose|lc: int| 0 <= lc < nc && req.live@[lc] == Some(b as usize);
                        assert(req.tab@[c]@[k] != Some(b as usize));
                    }
                };
                assert(post.blocks@[b] == mid.blocks@[b]);
            };
        } else if j == 0 && exists|c: int|
            0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
            && req.live@[c] == Some(b as usize)
        {
        } else {
            assert(mid.blocks@[b].val@[j] == pre.blocks@[b].val@[j]) by {
                if mid.blocks@[b].val@[j] != pre.blocks@[b].val@[j] {
                    let (cc, kk) = choose|cc: int, kk: int|
                        0 <= cc < nc && pre.decls@[cc].kind == Kind::Append
                        && 0 <= kk < ni
                        && req.tab@[cc]@[kk] == Some(b as usize)
                        && base <= kk * bs + j < top;
                    assert(kk * bs <= kk * bs + j && kk * bs + j < (kk + 1) * bs) by (nonlinear_arith)
                        requires 0 <= j < bs;
                    assert(step_index(kk, req.n as int, step_top_bound, bs));
                    assert(s.blocks@[cc]@[kk] == req.tab@[cc]@[kk]);
                }
            };
            if j == 0 {
                assert(!mid.spec_holds_live(r as int, b)) by {
                    if mid.spec_holds_live(r as int, b) {
                        let cc = choose|cc: int| 0 <= cc < nc && req.live@[cc] == Some(b as usize);
                        assert(pre.decls@[cc].kind == Kind::Overwrite);
                    }
                };
                assert(post.blocks@[b] == mid.blocks@[b]);
            } else {
                assert(post.blocks@[b].val@[j] == mid.blocks@[b].val@[j]);
            }
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(80)]
    proof fn lemma_forward_proves_spec(
        pre: Contexts,
        mid: Contexts,
        post: Contexts,
        r: usize,
        rc: int,
        base: int,
        top: int,
        m: int,
        tokens: Seq<Token>,
        out: Seq<Token>,
        inputs: Seq<Token>,
    )
        requires
            pre.wf(),
            mid.wf(),
            post.wf(),
            (r as int) < pre.reqs@.len(),
            pre.reqs@[r as int].state == RequestState::Running,
            rc == spec_ran_count(pre.reqs@[r as int].steps@) as int,
            0 <= rc < pre.reqs@[r as int].steps@.len(),
            base == spec_dev_n(pre.reqs@[r as int]),
            top == base + (pre.reqs@[r as int].steps@[rc].bound as int),
            ({
                let dev = spec_dev_rec(pre.reqs@[r as int]);
                let l = dev.len() as int;
                &&& if top < l {
                    tokens.len() == 0 && m == top && out =~= dev
                } else {
                    1 <= tokens.len() && (tokens.len() as int) <= top - l + 1
                        && m == l + (tokens.len() as int) - 1 && out =~= dev + tokens
                }
                &&& inputs.len() == top
                &&& inputs.subrange(0, m) =~= out.subrange(0, m)
            }),
            Self::spec_forward_appended_frame(pre, mid, r as int, base, top, inputs),
            Self::spec_forward_live_frame(mid, post, r as int, rc, base, top, m, out, inputs),
        ensures
            spec_forward(pre, post, r, tokens),
    {
        reveal(Contexts::spec_forward_appended_frame);
        reveal(Contexts::spec_forward_live_frame);
        reveal(Contexts::step_inv);
        lemma_ran_count_props(pre.reqs@[r as int].steps@);
        let nc = pre.decls@.len() as int;
        let ni = pre.num_indices as int;
        let bs = pre.block_size as int;
        let nb = pre.blocks@.len() as int;
        let s = pre.reqs@[r as int].steps@[rc];
        assert forall|b: int| 0 <= b < nb implies {
            let ob = pre.blocks@[b];
            let pb = #[trigger] post.blocks@[b];
            &&& pb.state == ob.state
            &&& pb.group == ob.group
            &&& pb.key == ob.key
            &&& pb.val@.len() == bs
            &&& forall|j: int| 0 <= j < bs ==> {
                if exists|c: int, k: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Append
                    && 0 <= k < ni
                    && s.blocks@[c]@[k] == Some(b as usize)
                    && base <= k * bs + j < top
                {
                    forall|c: int, k: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && s.blocks@[c]@[k] == Some(b as usize)
                        && base <= k * bs + j < top ==>
                        pb.val@[j] == Some(pos_content(
                            pre.ver as nat,
                            c as nat,
                            pre.decls@[c].by_content,
                            inputs,
                            k * bs + j,
                        ))
                } else if j == 0 && exists|c: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                    && pre.reqs@[r as int].live@[c] == Some(b as usize)
                {
                    forall|c: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                        && pre.reqs@[r as int].live@[c] == Some(b as usize) ==>
                        pb.val@[0] == Some(state_at(
                            pre.ver as nat,
                            c as nat,
                            inputs,
                            m,
                        ))
                } else {
                    pb.val@[j] == ob.val@[j]
                }
            }
        } by {
            Self::lemma_forward_slot(pre, mid, post, r, rc, base, top, m, out, inputs, b, 0);
            assert forall|j: int| 0 <= j < bs implies {
                if exists|c: int, k: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Append
                    && 0 <= k < ni
                    && s.blocks@[c]@[k] == Some(b as usize)
                    && base <= k * bs + j < top
                {
                    forall|c: int, k: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && s.blocks@[c]@[k] == Some(b as usize)
                        && base <= k * bs + j < top ==>
                        post.blocks@[b].val@[j] == Some(pos_content(
                            pre.ver as nat,
                            c as nat,
                            pre.decls@[c].by_content,
                            inputs,
                            k * bs + j,
                        ))
                } else if j == 0 && exists|c: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                    && pre.reqs@[r as int].live@[c] == Some(b as usize)
                {
                    forall|c: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                        && pre.reqs@[r as int].live@[c] == Some(b as usize) ==>
                        post.blocks@[b].val@[0] == Some(state_at(
                            pre.ver as nat,
                            c as nat,
                            inputs,
                            m,
                        ))
                } else {
                    post.blocks@[b].val@[j] == pre.blocks@[b].val@[j]
                }
            } by {
                Self::lemma_forward_slot(pre, mid, post, r, rc, base, top, m, out, inputs, b, j);
            };
        };
        reveal(spec_forward);
        assert(pre.spec_decls() == pre.decls@);
        assert(pre.spec_reqs() == pre.reqs@);
        assert(pre.spec_blocks() == pre.blocks@);
        assert(post.spec_reqs() == post.reqs@);
        assert(post.spec_blocks() == post.blocks@);
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(80)]
    pub(super) fn forward(&mut self, r: usize, tokens: Vec<Token>) -> (ok: bool)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
        ensures
            final(self).wf(),
            ok ==> spec_forward(*old(self), *final(self), r, tokens@),
            !ok ==> spec_stutter(*old(self), *final(self)),
            ok ==> {
                &&& old(self).reqs@[r as int].state == RequestState::Running
                &&& final(self).reqs@[r as int].state == RequestState::Running
                &&& final(self).reqs@[r as int].n == old(self).reqs@[r as int].n
            },
    {
        if !matches!(self.reqs[r].state, RequestState::Running) {
            return false;
        }
        let rc = self.req_ran_count(r);
        if rc >= self.reqs[r].steps.len() {
            return false;
        }
        let base = if rc == 0 {
            self.reqs[r].n
        } else {
            self.reqs[r].steps[rc - 1].committed_pos
        };
        let l = if rc == 0 {
            self.reqs[r].rec.len()
        } else {
            self.reqs[r].steps[rc - 1].out.len()
        };
        let bound = self.reqs[r].steps[rc].bound;
        proof {
            reveal(Contexts::step_inv);
            let req = self.reqs@[r as int];
            lemma_step_chain_bounds(req, self.max_len as int);
            assert(base as int == spec_dev_n(req));
            assert(l as int == spec_dev_rec(req).len());
            assert(base < l);
            let sub_next = req.steps@.subrange(0, (rc as int) + 1);
            assert(sub_next.drop_last() =~= req.steps@.subrange(0, rc as int));
            assert(sub_next.last() == req.steps@[rc as int]);
            lemma_sum_bounds_subrange_mono(req.steps@, (rc as int) + 1, req.steps@.len() as int);
            assert(req.steps@.subrange(0, req.steps@.len() as int) =~= req.steps@);
            if rc == 0 {
                assert(req.steps@.subrange(0, 0) =~= Seq::empty());
                assert((base as int) + (bound as int) <= spec_upper(req));
            } else {
                assert(req.steps@[rc - 1].committed_pos as int <= req.steps@[rc - 1].top as int);
                assert(req.steps@[rc - 1].top as int <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, rc as int)) as int);
                assert((base as int) + (bound as int) <= req.n as int + spec_sum_bounds(sub_next) as int);
                assert((base as int) + (bound as int) <= spec_upper(req));
            }
            assert((base as int) + (bound as int) <= self.max_len as int);
            assert(1 <= bound);
        }
        let top = base + bound;
        let tlen = tokens.len();
        let m: usize;
        let out: Vec<Token>;
        if top < l {
            if tlen != 0 {
                return false;
            }
            m = top;
            out = if rc == 0 {
                clone_tokens(&self.reqs[r].rec)
            } else {
                clone_tokens(&self.reqs[r].steps[rc - 1].out)
            };
        } else {
            if tlen == 0 || tlen > top - l + 1 {
                return false;
            }
            m = l + tlen - 1;
            out = if rc == 0 {
                Self::concat_tokens(&self.reqs[r].rec, &tokens)
            } else {
                Self::concat_tokens(&self.reqs[r].steps[rc - 1].out, &tokens)
            };
        }
        let ghost tokens_spec = tokens@;
        let ghost out_spec = out@;
        let ghost inputs = Seq::new(
            top as nat,
            |i: int| if i < m as int { out_spec[i] } else { 0u32 },
        );
        proof {
            assert(out_spec.subrange(0, m as int) =~= inputs.subrange(0, m as int));
            assert(out_spec.subrange(0, l as int) =~= spec_dev_rec(self.reqs@[r as int]));
        }
        self.forward_write_appended(r, base, top, Ghost(inputs));
        let ghost mid = *self;
        self.forward_write_live_and_mark(r, rc, base, top, m, out, Ghost(inputs));
        proof {
            Self::lemma_forward_proves_spec(*old(self), mid, *self, r, rc as int, base as int, top as int, m as int, tokens_spec, out_spec, inputs);
        }
        true
    }

    // -----------------------------------------------------------------------
    // 5. Private block tail clearing and Fault (`Fault`, C8 FaultKeeps)
    // -----------------------------------------------------------------------

    pub(super) fn clear_private_block_range(
        &mut self,
        r: usize,
        c: usize,
        k: usize,
        b: usize,
        lo: usize,
        hi: usize,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (lo as int) >= spec_dev_n(old(self).reqs@[r as int]),
            (c as int) < old(self).decls@.len(),
            old(self).decls@[c as int].kind == Kind::Append,
            (k as int) < old(self).num_indices as int,
            old(self).reqs@[r as int].tab@[c as int]@[k as int] == Some(b),
            (b as int) < old(self).blocks@.len(),
            old(self).blocks@[b as int].state == BlockState::Private,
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
            forall|i: int| 0 <= i < old(self).blocks@.len() && i != b as int ==>
                final(self).blocks@[i] == old(self).blocks@[i],
            final(self).blocks@[b as int].state == BlockState::Private,
            final(self).blocks@[b as int].group == old(self).blocks@[b as int].group,
            final(self).blocks@[b as int].key == old(self).blocks@[b as int].key,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).blocks@[b as int].val@.len() == old(self).block_size as int,
            forall|j: int| 0 <= j < old(self).block_size as int ==>
                final(self).blocks@[b as int].val@[j] == (
                    if (lo as int) <= (k as int) * (old(self).block_size as int) + j
                        && (k as int) * (old(self).block_size as int) + j < (hi as int)
                    {
                        None
                    } else {
                        old(self).blocks@[b as int].val@[j]
                    }
                ),
    {
        let ghost pre = *self;
        let bs = self.block_size;
        let g = self.reqs[r].group;
        let ghost old_val = self.blocks@[b as int].val@;
        let ghost new_val = Seq::new(
            bs as nat,
            |j: int| if (lo as int) <= (k as int) * (bs as int) + j && (k as int) * (bs as int) + j < (hi as int) {
                None
            } else {
                old_val[j]
            },
        );
        self.blocks.set(b, Block {
            state: BlockState::Private,
            group: Some(g),
            key: None,
            val: Ghost(new_val),
        });
        proof {
            assert(pre.spec_holds_tab(r as int, b as int));
            assert(pre.spec_holds(r as int, b as int));
            Self::lemma_same_group_nonfree_counts(pre.blocks@, self.blocks@, b as int, self.caps@.len());
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            Self::lemma_write_step_block_preserves_step_inv(&pre, self, b as int);
            Self::lemma_write_step_block_preserves_content_inv(&pre, self, r as int, c as int, k as int, b as int);
            assert(self.reqs@[r as int].live@ =~= pre.reqs@[r as int].live@);
            Self::lemma_same_holds_preserves_retained_priv(&pre, self);
        }
    }
}

} // verus!
