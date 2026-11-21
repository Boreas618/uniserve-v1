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

    #[verifier::opaque]
    spec fn spec_fault_trim_complete(
        m: Contexts,
        r: int,
        base: int,
        to_free: Seq<usize>,
        c_lim: int,
        k_lim: int,
    ) -> bool {
        let ni = m.num_indices as int;
        let bs = m.block_size as int;
        forall|cc: int, kk: int|
            ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
            && m.decls@[cc].kind == Kind::Append
            && kk * bs >= base
            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some() ==>
            exists|i: int| 0 <= i < to_free.len() && to_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap()
    }

    proof fn lemma_fault_trim_complete_step(
        m: Contexts,
        r: int,
        base: int,
        prev_free: Seq<usize>,
        next_free: Seq<usize>,
        c: int,
        k: int,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= c < m.decls@.len(),
            m.decls@[c].kind == Kind::Append,
            0 <= k < m.num_indices as int,
            Self::spec_fault_trim_complete(m, r, base, prev_free, c, k),
            if k * (m.block_size as int) >= base && m.reqs@[r].tab@[c]@[k].is_some() {
                next_free == prev_free.push(m.reqs@[r].tab@[c]@[k].unwrap())
            } else {
                next_free == prev_free
            },
        ensures
            Self::spec_fault_trim_complete(m, r, base, next_free, c, k + 1),
    {
        reveal(Contexts::spec_fault_trim_complete);
        let ni = m.num_indices as int;
        let bs = m.block_size as int;
        assert forall|cc: int, kk: int|
            ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
            && m.decls@[cc].kind == Kind::Append
            && kk * bs >= base
            && (#[trigger] m.reqs@[r].tab@[cc]@[kk]).is_some()
        implies exists|i: int| 0 <= i < next_free.len() && next_free[i] == m.reqs@[r].tab@[cc]@[kk].unwrap() by {
            let b = m.reqs@[r].tab@[cc]@[kk].unwrap();
            if cc == c && kk == k {
                assert(next_free[prev_free.len() as int] == b);
            } else {
                let i = choose|i: int| 0 <= i < prev_free.len() && prev_free[i] == b;
                assert(next_free[i] == prev_free[i]);
            }
        };
    }

    proof fn lemma_fault_trim_complete_next_row(
        m: Contexts,
        r: int,
        base: int,
        to_free: Seq<usize>,
        c: int,
    )
        requires
            0 <= c < m.decls@.len(),
            Self::spec_fault_trim_complete(
                m,
                r,
                base,
                to_free,
                c,
                if m.decls@[c].kind == Kind::Append { m.num_indices as int } else { 0 },
            ),
        ensures
            Self::spec_fault_trim_complete(m, r, base, to_free, c + 1, 0),
    {
        reveal(Contexts::spec_fault_trim_complete);
    }

    #[verifier::rlimit(30)]
    fn collect_and_trim_fault_tab(
        &self,
        r: usize,
        base: usize,
    ) -> (res: (Vec<Vec<Option<usize>>>, Vec<usize>))
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            base == self.reqs@[r as int].n,
        ensures
            res.0@.len() == self.decls@.len(),
            forall|c: int| 0 <= c < self.decls@.len() ==> (#[trigger] res.0@[c])@.len() == self.num_indices as int,
            forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==> {
                let old_cell = self.reqs@[r as int].tab@[c]@[k];
                let new_cell = #[trigger] res.0@[c]@[k];
                if self.decls@[c].kind == Kind::Append && k * (self.block_size as int) >= base as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
            },
            forall|i: int| 0 <= i < res.1@.len() ==> {
                let b = (#[trigger] res.1@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
                &&& self.spec_holds(r as int, b)
                &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                &&& (exists|cc: int, kk: int|
                    0 <= cc < self.decls@.len()
                    && self.decls@[cc].kind == Kind::Append
                    && 0 <= kk < self.num_indices as int
                    && kk * (self.block_size as int) >= base as int
                    && self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize))
            },
            forall|i: int, j: int|
                0 <= i < res.1@.len() && 0 <= j < res.1@.len() && i != j ==> res.1@[i] != res.1@[j],
            Self::spec_fault_trim_complete(*self, r as int, base as int, res.1@, self.decls@.len() as int, 0),
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let bs = self.block_size;
        let mut new_tab: Vec<Vec<Option<usize>>> = Vec::new();
        let mut to_free: Vec<usize> = Vec::new();
        let mut c: usize = 0;
        proof {
            assert(Self::spec_fault_trim_complete(*self, r as int, base as int, to_free@, 0, 0)) by {
                reveal(Contexts::spec_fault_trim_complete);
            };
        }
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                base == self.reqs@[r as int].n,
                new_tab@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> (#[trigger] new_tab@[cc])@.len() == ni as int,
                forall|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int ==> {
                    let old_cell = self.reqs@[r as int].tab@[cc]@[kk];
                    let new_cell = #[trigger] new_tab@[cc]@[kk];
                    if self.decls@[cc].kind == Kind::Append && kk * (bs as int) >= base as int {
                        new_cell.is_none()
                    } else {
                        new_cell == old_cell
                    }
                },
                forall|i: int| 0 <= i < to_free@.len() ==> {
                    let b = (#[trigger] to_free@[i]) as int;
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state == BlockState::Private
                    &&& self.spec_holds(r as int, b)
                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                    &&& (exists|cc: int, kk: int|
                        0 <= cc < c as int
                        && self.decls@[cc].kind == Kind::Append
                        && 0 <= kk < ni as int
                        && kk * (bs as int) >= base as int
                        && self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize))
                },
                forall|i: int, j: int|
                    0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==> to_free@[i] != to_free@[j],
                Self::spec_fault_trim_complete(*self, r as int, base as int, to_free@, c as int, 0),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let mut row: Vec<Option<usize>> = Vec::new();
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
                        self.reqs@[r as int].state == RequestState::Running,
                        base == self.reqs@[r as int].n,
                        self.decls@[c as int].kind == Kind::Append,
                        row@.len() == k as int,
                        forall|kk: int| 0 <= kk < k as int ==> {
                            let old_cell = self.reqs@[r as int].tab@[c as int]@[kk];
                            let new_cell = #[trigger] row@[kk];
                            if kk * (bs as int) >= base as int { new_cell.is_none() } else { new_cell == old_cell }
                        },
                        forall|i: int| 0 <= i < to_free@.len() ==> {
                            let b = (#[trigger] to_free@[i]) as int;
                            &&& 0 <= b < self.blocks@.len()
                            &&& self.blocks@[b].state == BlockState::Private
                            &&& self.spec_holds(r as int, b)
                            &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                            &&& (exists|cc: int, kk: int|
                                ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                                && self.decls@[cc].kind == Kind::Append
                                && kk * (bs as int) >= base as int
                                && self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize))
                        },
                        forall|i: int, j: int|
                            0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==> to_free@[i] != to_free@[j],
                        Self::spec_fault_trim_complete(*self, r as int, base as int, to_free@, c as int, k as int),
                    decreases ni - k,
                {
                    let ghost prev_to_free = to_free@;
                    proof {
                        assert(((k as int) + 1) * (bs as int) <= (ni as int) * (bs as int)) by (nonlinear_arith)
                            requires k < ni, bs >= 1;
                        assert((k as int) * (bs as int) < ((k as int) + 1) * (bs as int)) by (nonlinear_arith)
                            requires k >= 0, bs >= 1;
                    }
                    if k * bs >= base {
                        if let Some(tb) = self.reqs[r].tab[c][k] {
                            proof {
                                reveal(Contexts::priv_unique);
                                assert(((k as int) + 1) * (bs as int) > base as int);
                                assert(self.blocks@[tb as int].state == BlockState::Private);
                                assert(self.spec_holds_tab(r as int, tb as int));
                                assert(self.spec_holds(r as int, tb as int));
                                assert forall|i: int| 0 <= i < to_free@.len() implies to_free@[i] != tb by {
                                    let (cc, kk) = choose|cc: int, kk: int|
                                        ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                                        && self.decls@[cc].kind == Kind::Append
                                        && kk * (bs as int) >= base as int
                                        && self.reqs@[r as int].tab@[cc]@[kk] == Some(to_free@[i]);
                                    assert(!(cc == c as int && kk == k as int));
                                };
                            }
                            to_free.push(tb);
                        }
                        row.push(None);
                    } else {
                        row.push(self.reqs[r].tab[c][k]);
                    }
                    proof {
                        Self::lemma_fault_trim_complete_step(*self, r as int, base as int, prev_to_free, to_free@, c as int, k as int);
                    }
                    k = k + 1;
                }
                new_tab.push(row);
            } else {
                let row = Self::clone_tab_row(&self.reqs[r].tab[c]);
                new_tab.push(row);
            }
            proof {
                Self::lemma_fault_trim_complete_next_row(*self, r as int, base as int, to_free@, c as int);
            }
            c = c + 1;
        }
        (new_tab, to_free)
    }

    proof fn lemma_fault_keep_step_inv(old_m: &Self, new_m: &Self, r: int)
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
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].steps@.len() == 0,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                let old_cell = old_m.reqs@[r].tab@[c]@[k];
                let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                if new_m.decls@[c].kind == Kind::Append && k * (new_m.block_size as int) >= new_m.reqs@[r].n as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
            },
        ensures
            new_m.step_inv(),
    {
        reveal(Contexts::step_inv);
        let bs = new_m.block_size as int;
        let old_req = old_m.reqs@[r];
        let new_req = new_m.reqs@[r];
        assert(spec_upper(new_req) == old_req.n as int);
        assert(spec_upper(old_req) >= old_req.n as int);
        assert forall|c: int, k: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= k < new_m.num_indices as int
            && step_index(k, new_req.n as int, spec_upper(new_req), bs)
        implies match #[trigger] new_req.tab@[c]@[k] {
            Some(b) => (b as int) < new_m.blocks@.len()
                && new_m.blocks@[b as int].state == BlockState::Private,
            None => false,
        } by {
            assert(k * bs < old_req.n as int);
            assert(step_index(k, old_req.n as int, spec_upper(old_req), bs));
            assert(new_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
        };
    }

    proof fn lemma_fault_keep_content_inv(old_m: &Self, new_m: &Self, r: int)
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
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            old_m.reqs@[r].steps@.len() >= 1,
            spec_ran_count(old_m.reqs@[r].steps@) == 0 || !old_m.has_overwritten_spec(),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            new_m.reqs@[r].steps@.len() == 0,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                let old_cell = old_m.reqs@[r].tab@[c]@[k];
                let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                if new_m.decls@[c].kind == Kind::Append && k * (new_m.block_size as int) >= new_m.reqs@[r].n as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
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
        let n = new_req.n as int;
        lemma_step_chain_bounds(old_req, old_m.max_len as int);
        assert(spec_dev_n(new_req) == n);
        assert(spec_dev_rec(new_req) == new_req.rec@);
        assert(n <= spec_dev_n(old_req));
        assert(spec_dev_rec(old_req).subrange(0, old_req.rec@.len() as int) =~= old_req.rec@);
        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Append && 0 <= i < n
        implies match #[trigger] new_req.tab@[c]@[block_of(i, bs)] {
            Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, bs)]
                == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, new_req.rec@, i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            assert(k * bs <= i < n);
            assert(new_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
            if let Some(bb) = new_req.tab@[c]@[k] {
                assert(i < spec_dev_n(old_req));
                let by_c = new_m.decls@[c].by_content;
                assert(old_m.blocks@[bb as int].val@[slot_of(i, bs)]
                    == Some(pos_content(old_m.ver as nat, c as nat, by_c, spec_dev_rec(old_req), i)));
                if by_c {
                    assert(spec_dev_rec(old_req)[i] == spec_dev_rec(old_req).subrange(0, old_req.rec@.len() as int)[i]);
                    assert(spec_dev_rec(old_req)[i] == old_req.rec@[i]);
                } else {
                    assert(spec_dev_rec(old_req).subrange(0, i + 1) =~= old_req.rec@.subrange(0, i + 1));
                }
            }
        };
        assert forall|c: int|
            0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Overwrite
        implies match new_req.live@[c] {
            Some(lb) => new_m.blocks@[lb as int].val@[0] == Some(state_at(new_m.ver as nat, c as nat, new_req.rec@, n)),
            None => false,
        } by {
            assert(old_m.has_overwritten_spec());
            assert(spec_ran_count(old_req.steps@) == 0);
            assert(spec_dev_n(old_req) == n);
            assert(spec_dev_rec(old_req) == old_req.rec@);
        };
    }

    proof fn lemma_fault_keep_retained_inv(old_m: &Self, new_m: &Self, r: int)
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
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                let old_cell = old_m.reqs@[r].tab@[c]@[k];
                let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                if new_m.decls@[c].kind == Kind::Append && k * (new_m.block_size as int) >= new_m.reqs@[r].n as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
            },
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
            assert(k * bs <= i < n);
            assert(new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k]);
        };
    }

    proof fn lemma_fault_keep_priv_unique(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                let old_cell = old_m.reqs@[r].tab@[c]@[k];
                let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                if new_m.decls@[c].kind == Kind::Append && k * (new_m.block_size as int) >= new_m.reqs@[r].n as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
            },
        ensures
            new_m.priv_unique(),
            forall|r2: int, b: int| 0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len() ==>
                new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b),
            forall|b: int| 0 <= b < new_m.blocks@.len()
                && new_m.blocks@[b].state == BlockState::Private
                && (exists|cc: int, kk: int|
                    0 <= cc < new_m.decls@.len()
                    && new_m.decls@[cc].kind == Kind::Append
                    && 0 <= kk < new_m.num_indices as int
                    && kk * (new_m.block_size as int) >= new_m.reqs@[r].n as int
                    && old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize)) ==>
                !new_m.spec_holds(r, b),
    {
        reveal(Contexts::priv_unique);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        let n = new_m.reqs@[r].n as int;
        assert forall|r2: int, b: int| 0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len()
            implies new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b)
        by {};
        assert forall|b: int| 0 <= b < new_m.blocks@.len() && new_m.spec_holds(r, b)
            implies old_m.spec_holds(r, b)
        by {
            if new_m.spec_holds_live(r, b) {
                assert(old_m.spec_holds_live(r, b));
            } else {
                let (c, k) = choose|c: int, k: int|
                    0 <= c < new_m.decls@.len() && 0 <= k < ni && new_m.reqs@[r].tab@[c]@[k] == Some(b as usize);
                assert(old_m.reqs@[r].tab@[c]@[k] == Some(b as usize));
                assert(old_m.spec_holds_tab(r, b));
            }
        };
        assert forall|b: int| 0 <= b < new_m.blocks@.len()
            && new_m.blocks@[b].state == BlockState::Private
            && (exists|cc: int, kk: int|
                0 <= cc < new_m.decls@.len()
                && new_m.decls@[cc].kind == Kind::Append
                && 0 <= kk < ni
                && kk * bs >= n
                && old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize))
        implies !new_m.spec_holds(r, b) by {
            let (cc, kk) = choose|cc: int, kk: int|
                0 <= cc < new_m.decls@.len()
                && new_m.decls@[cc].kind == Kind::Append
                && 0 <= kk < ni
                && kk * bs >= n
                && old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize);
            if new_m.spec_holds_live(r, b) {
                let c1 = choose|c1: int| 0 <= c1 < new_m.decls@.len() && new_m.reqs@[r].live@[c1] == Some(b as usize);
                assert(old_m.reqs@[r].live@[c1] == Some(b as usize));
                assert(old_m.reqs@[r].tab@[cc]@[kk] != Some(b as usize));
            }
            if new_m.spec_holds_tab(r, b) {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < new_m.decls@.len() && 0 <= k2 < ni && new_m.reqs@[r].tab@[c2]@[k2] == Some(b as usize);
                assert(old_m.reqs@[r].tab@[c2]@[k2] == Some(b as usize));
                assert(c2 == cc && k2 == kk);
                assert(new_m.reqs@[r].tab@[cc]@[kk].is_none());
            }
        };
    }

    proof fn lemma_fault_keep_preserves_opaque(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            new_m.block_inv(),
            new_m.count_inv(),
            new_m.req_inv(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.caps@ == old_m.caps@,
            new_m.ver == old_m.ver,
            new_m.ever == old_m.ever,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_bound == old_m.max_bound,
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            old_m.reqs@[r].steps@.len() >= 1,
            spec_ran_count(old_m.reqs@[r].steps@) == 0 || !old_m.has_overwritten_spec(),
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].live@ == old_m.reqs@[r].live@,
            new_m.reqs@[r].steps@.len() == 0,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==> {
                let old_cell = old_m.reqs@[r].tab@[c]@[k];
                let new_cell = #[trigger] new_m.reqs@[r].tab@[c]@[k];
                if new_m.decls@[c].kind == Kind::Append && k * (new_m.block_size as int) >= new_m.reqs@[r].n as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
            },
        ensures
            new_m.wf(),
            forall|r2: int, b: int| 0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len() ==>
                new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b),
            forall|b: int| 0 <= b < new_m.blocks@.len()
                && new_m.blocks@[b].state == BlockState::Private
                && (exists|cc: int, kk: int|
                    0 <= cc < new_m.decls@.len()
                    && new_m.decls@[cc].kind == Kind::Append
                    && 0 <= kk < new_m.num_indices as int
                    && kk * (new_m.block_size as int) >= new_m.reqs@[r].n as int
                    && old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize)) ==>
                !new_m.spec_holds(r, b),
    {
        Self::lemma_fault_keep_step_inv(old_m, new_m, r);
        Self::lemma_fault_keep_content_inv(old_m, new_m, r);
        Self::lemma_fault_keep_retained_inv(old_m, new_m, r);
        Self::lemma_fault_keep_priv_unique(old_m, new_m, r);
    }

    #[verifier::opaque]
    pub(super) open spec fn spec_tail_clear_prefix(
        init: Contexts,
        cur: Contexts,
        r: int,
        lo: int,
        hi: int,
        c_lim: int,
        k_lim: int,
    ) -> bool {
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        &&& cur.blocks@.len() == init.blocks@.len()
        &&& cur.used@ == init.used@
        &&& cur.free_count == init.free_count
        &&& forall|b: int| 0 <= b < init.blocks@.len() ==> {
            let ob = init.blocks@[b];
            let pb = #[trigger] cur.blocks@[b];
            &&& pb.state == ob.state
            &&& pb.group == ob.group
            &&& pb.key == ob.key
            &&& pb.val@.len() == bs
            &&& forall|j: int| 0 <= j < bs ==> {
                if exists|cc: int, kk: int|
                    ((0 <= cc < c_lim && 0 <= kk < ni) || (cc == c_lim && 0 <= kk < k_lim))
                    && init.decls@[cc].kind == Kind::Append
                    && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                    && ob.state == BlockState::Private
                    && lo <= kk * bs + j
                    && kk * bs + j < hi
                {
                    pb.val@[j].is_none()
                } else {
                    pb.val@[j] == ob.val@[j]
                }
            }
        }
    }

    pub(super) proof fn lemma_tail_clear_prefix_same_state(
        init: Contexts,
        cur: Contexts,
        r: int,
        lo: int,
        hi: int,
        c_lim: int,
        k_lim: int,
        b: int,
    )
        requires
            0 <= b < init.blocks@.len(),
            Self::spec_tail_clear_prefix(init, cur, r, lo, hi, c_lim, k_lim),
        ensures
            cur.blocks@[b].state == init.blocks@[b].state,
    {
        reveal(Contexts::spec_tail_clear_prefix);
    }

    pub(super) proof fn lemma_tail_clear_prefix_init(init: Contexts, r: int, lo: int, hi: int)
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
        ensures
            Self::spec_tail_clear_prefix(init, init, r, lo, hi, 0, 0),
    {
        reveal(Contexts::spec_tail_clear_prefix);
    }

    pub(super) proof fn lemma_tail_clear_prefix_next_row(
        init: Contexts,
        cur: Contexts,
        r: int,
        lo: int,
        hi: int,
        c: int,
    )
        requires
            0 <= r < init.reqs@.len(),
            0 <= c < init.decls@.len(),
            Self::spec_tail_clear_prefix(
                init,
                cur,
                r,
                lo,
                hi,
                c,
                if init.decls@[c].kind == Kind::Append { init.num_indices as int } else { 0 },
            ),
        ensures
            Self::spec_tail_clear_prefix(init, cur, r, lo, hi, c + 1, 0),
    {
        reveal(Contexts::spec_tail_clear_prefix);
    }

    pub(super) proof fn lemma_tail_clear_prefix_step(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        r: int,
        lo: int,
        hi: int,
        c: int,
        k: int,
    )
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
            0 <= c < init.decls@.len(),
            init.decls@[c].kind == Kind::Append,
            0 <= k < init.num_indices as int,
            pre.reqs@ == init.reqs@,
            cur.reqs@ == init.reqs@,
            cur.used@ == pre.used@,
            cur.free_count == pre.free_count,
            cur.blocks@.len() == init.blocks@.len(),
            Self::spec_tail_clear_prefix(init, pre, r, lo, hi, c, k),
            match init.reqs@[r].tab@[c]@[k] {
                Some(tb) if init.blocks@[tb as int].state == BlockState::Private => {
                    &&& forall|i: int| 0 <= i < init.blocks@.len() && i != tb as int ==>
                        cur.blocks@[i] == pre.blocks@[i]
                    &&& cur.blocks@[tb as int].state == BlockState::Private
                    &&& cur.blocks@[tb as int].group == pre.blocks@[tb as int].group
                    &&& cur.blocks@[tb as int].key == pre.blocks@[tb as int].key
                    &&& cur.blocks@[tb as int].val@.len() == init.block_size as int
                    &&& forall|j: int| 0 <= j < init.block_size as int ==>
                        cur.blocks@[tb as int].val@[j] == (
                            if lo <= k * (init.block_size as int) + j && k * (init.block_size as int) + j < hi {
                                None
                            } else {
                                pre.blocks@[tb as int].val@[j]
                            }
                        )
                }
                _ => cur.blocks@ == pre.blocks@,
            },
        ensures
            Self::spec_tail_clear_prefix(init, cur, r, lo, hi, c, k + 1),
    {
        reveal(Contexts::spec_tail_clear_prefix);
        reveal(Contexts::priv_unique);
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        assert forall|b: int| 0 <= b < init.blocks@.len() implies {
            let ob = init.blocks@[b];
            let pb = #[trigger] cur.blocks@[b];
            &&& pb.state == ob.state
            &&& pb.group == ob.group
            &&& pb.key == ob.key
            &&& pb.val@.len() == bs
            &&& forall|j: int| 0 <= j < bs ==> {
                if exists|cc: int, kk: int|
                    ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                    && init.decls@[cc].kind == Kind::Append
                    && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                    && ob.state == BlockState::Private
                    && lo <= kk * bs + j
                    && kk * bs + j < hi
                {
                    pb.val@[j].is_none()
                } else {
                    pb.val@[j] == ob.val@[j]
                }
            }
        } by {
            let ob = init.blocks@[b];
            let pb = cur.blocks@[b];
            if init.reqs@[r].tab@[c]@[k] == Some(b as usize) && ob.state == BlockState::Private {
                assert forall|j: int| 0 <= j < bs implies {
                    if exists|cc: int, kk: int|
                        ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                        && init.decls@[cc].kind == Kind::Append
                        && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && lo <= kk * bs + j
                        && kk * bs + j < hi
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                } by {
                    assert(pre.blocks@[b].val@[j] == ob.val@[j]) by {
                        if exists|cc: int, kk: int|
                            ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k))
                            && init.decls@[cc].kind == Kind::Append
                            && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                            && ob.state == BlockState::Private
                            && lo <= kk * bs + j
                            && kk * bs + j < hi
                        {
                            let (cc, kk) = choose|cc: int, kk: int|
                                ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k))
                                && init.decls@[cc].kind == Kind::Append
                                && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                                && ob.state == BlockState::Private
                                && lo <= kk * bs + j
                                && kk * bs + j < hi;
                            assert(cc == c && kk == k);
                        }
                    };
                    if lo <= k * bs + j && k * bs + j < hi {
                        assert(pb.val@[j].is_none());
                    } else {
                        assert(!(exists|cc: int, kk: int|
                            ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                            && init.decls@[cc].kind == Kind::Append
                            && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                            && ob.state == BlockState::Private
                            && lo <= kk * bs + j
                            && kk * bs + j < hi)) by {
                            if exists|cc: int, kk: int|
                                ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                                && init.decls@[cc].kind == Kind::Append
                                && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                                && ob.state == BlockState::Private
                                && lo <= kk * bs + j
                                && kk * bs + j < hi
                            {
                                let (cc, kk) = choose|cc: int, kk: int|
                                    ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                                    && init.decls@[cc].kind == Kind::Append
                                    && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                                    && ob.state == BlockState::Private
                                    && lo <= kk * bs + j
                                    && kk * bs + j < hi;
                                assert(cc == c && kk == k);
                            }
                        };
                        assert(pb.val@[j] == ob.val@[j]);
                    }
                };
            } else {
                assert(pb == pre.blocks@[b]);
                assert forall|j: int| 0 <= j < bs implies {
                    if exists|cc: int, kk: int|
                        ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                        && init.decls@[cc].kind == Kind::Append
                        && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && lo <= kk * bs + j
                        && kk * bs + j < hi
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                } by {
                    if exists|cc: int, kk: int|
                        ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                        && init.decls@[cc].kind == Kind::Append
                        && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && lo <= kk * bs + j
                        && kk * bs + j < hi
                    {
                        let (cc, kk) = choose|cc: int, kk: int|
                            ((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k + 1))
                            && init.decls@[cc].kind == Kind::Append
                            && init.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                            && ob.state == BlockState::Private
                            && lo <= kk * bs + j
                            && kk * bs + j < hi;
                        assert(!(cc == c && kk == k));
                        assert((0 <= cc < c && 0 <= kk < ni) || (cc == c && 0 <= kk < k));
                    }
                };
            }
        };
    }

    #[verifier::opaque]
    spec fn spec_fault_keep_frame(old_m: Contexts, new_m: Contexts, r: int) -> bool {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as int;
        let nb = old_m.blocks@.len() as int;
        let base = old_m.reqs@[r].n as int;
        &&& spec_same_config(old_m, new_m)
        &&& new_m.ver == old_m.ver
        &&& new_m.ever =~= old_m.ever
        &&& spec_counters_match(new_m)
        &&& new_m.reqs@.len() == old_m.reqs@.len()
        &&& forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==>
            new_m.reqs@[r2] == old_m.reqs@[r2]
        &&& new_m.reqs@[r].state == RequestState::Running
        &&& new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@
        &&& new_m.reqs@[r].n == old_m.reqs@[r].n
        &&& new_m.reqs@[r].group == old_m.reqs@[r].group
        &&& new_m.reqs@[r].live@ == old_m.reqs@[r].live@
        &&& new_m.reqs@[r].steps@.len() == 0
        &&& new_m.reqs@[r].tab@.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_m.reqs@[r].tab@[c])@.len() == ni
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
            if old_m.decls@[c].kind == Kind::Append && k * bs >= base {
                new_m.reqs@[r].tab@[c]@[k].is_none()
            } else {
                new_m.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k]
            }
        }
        &&& forall|b: int| 0 <= b < nb ==> {
            let ob = old_m.blocks@[b];
            let pb = #[trigger] new_m.blocks@[b];
            if exists|c: int, k: int|
                0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= base
                && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
            {
                spec_block_free(pb, bs as nat)
            } else {
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= base
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
        }
    }

    proof fn lemma_fault_keep_finish(
        old_m: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        post_clear: Contexts,
        r: int,
        to_free: Seq<usize>,
    )
        requires
            0 <= r < old_m.reqs@.len(),
            old_m.block_size >= 1,
            old_m.blocks@.len() <= usize::MAX as int,
            old_m.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] old_m.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            spec_same_config(old_m, post_clear),
            spec_counters_match(post_clear),
            post_clear.ver == old_m.ver,
            post_clear.ever == old_m.ever,
            post_set.blocks@ == old_m.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_clear.reqs@ == post_free.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==>
                post_set.reqs@[r2] == old_m.reqs@[r2],
            post_set.reqs@[r].state == RequestState::Running,
            post_set.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            post_set.reqs@[r].n == old_m.reqs@[r].n,
            post_set.reqs@[r].group == old_m.reqs@[r].group,
            post_set.reqs@[r].live@ == old_m.reqs@[r].live@,
            post_set.reqs@[r].steps@.len() == 0,
            post_set.reqs@[r].tab@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] post_set.reqs@[r].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int, k: int| 0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> {
                if old_m.decls@[c].kind == Kind::Append && k * (old_m.block_size as int) >= old_m.reqs@[r].n as int {
                    post_set.reqs@[r].tab@[c]@[k].is_none()
                } else {
                    post_set.reqs@[r].tab@[c]@[k] == old_m.reqs@[r].tab@[c]@[k]
                }
            },
            forall|i: int| 0 <= i < to_free.len() ==> {
                let b = (#[trigger] to_free[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& exists|cc: int, kk: int|
                    0 <= cc < old_m.decls@.len()
                    && old_m.decls@[cc].kind == Kind::Append
                    && 0 <= kk < old_m.num_indices as int
                    && kk * (old_m.block_size as int) >= old_m.reqs@[r].n as int
                    && old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
            },
            Self::spec_fault_trim_complete(old_m, r, old_m.reqs@[r].n as int, to_free, old_m.decls@.len() as int, 0),
            forall|i: int| 0 <= i < to_free.len() ==>
                spec_block_free(post_free.blocks@[to_free[i] as int], old_m.block_size as nat),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
            Self::spec_tail_clear_prefix(
                post_free,
                post_clear,
                r,
                old_m.reqs@[r].n as int,
                (old_m.num_indices as int) * (old_m.block_size as int),
                old_m.decls@.len() as int,
                0,
            ),
        ensures
            Self::spec_fault_keep_frame(old_m, post_clear, r),
    {
        reveal(Contexts::spec_fault_trim_complete);
        reveal(Contexts::spec_tail_clear_prefix);
        reveal(Contexts::spec_fault_keep_frame);
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let bs = old_m.block_size as int;
        let base = old_m.reqs@[r].n as int;
        let hi = ni * bs;
        assert forall|b: int| 0 <= b < old_m.blocks@.len() implies {
            let ob = old_m.blocks@[b];
            let pb = #[trigger] post_clear.blocks@[b];
            if exists|c: int, k: int|
                0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= base
                && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
            {
                spec_block_free(pb, bs as nat)
            } else {
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= base
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
        } by {
            let ob = old_m.blocks@[b];
            let pb = post_clear.blocks@[b];
            if exists|c: int, k: int|
                0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= base
                && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
            {
                let (c0, k0) = choose|c: int, k: int|
                    0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                    && 0 <= k < ni && k * bs >= base
                    && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize);
                assert(old_m.reqs@[r].tab@[c0]@[k0] == Some(b as usize));
                let i = choose|i: int| 0 <= i < to_free.len() && to_free[i] == b as usize;
                assert(to_free[i] as int == b);
                assert(spec_block_free(post_free.blocks@[to_free[i] as int], bs as nat));
                assert(spec_block_free(post_free.blocks@[b], bs as nat));
                assert(pb.state == BlockState::Free);
                assert(pb.group.is_none());
                assert(pb.key.is_none());
                assert(pb.val@ =~= blank_val(bs as nat));
            } else {
                assert(forall|i: int| 0 <= i < to_free.len() ==> to_free[i] as int != b);
                assert(post_free.blocks@[b] == ob);
                assert forall|j: int| 0 <= j < bs implies {
                    if exists|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= base
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                } by {
                    if exists|c: int, k: int|
                        0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= base
                    {
                        let (cc, kk) = choose|c: int, k: int|
                            0 <= c < nc && old_m.decls@[c].kind == Kind::Append
                            && 0 <= k < ni
                            && old_m.reqs@[r].tab@[c]@[k] == Some(b as usize)
                            && ob.state == BlockState::Private
                            && k * bs + j >= base;
                        assert(kk * bs < base);
                        assert(kk * bs + j < hi) by (nonlinear_arith)
                            requires 0 <= kk < ni, 0 <= j < bs, bs >= 1, hi == ni * bs;
                        assert(post_free.reqs@[r].tab@[cc]@[kk] == Some(b as usize));
                        assert(pb.val@[j].is_none());
                    } else {
                        assert(!(exists|cc: int, kk: int|
                            ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
                            && post_free.decls@[cc].kind == Kind::Append
                            && post_free.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                            && post_free.blocks@[b].state == BlockState::Private
                            && base <= kk * bs + j
                            && kk * bs + j < hi)) by {
                            if exists|cc: int, kk: int|
                                ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
                                && post_free.decls@[cc].kind == Kind::Append
                                && post_free.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                                && post_free.blocks@[b].state == BlockState::Private
                                && base <= kk * bs + j
                                && kk * bs + j < hi
                            {
                                let (cc, kk) = choose|cc: int, kk: int|
                                    ((0 <= cc < nc && 0 <= kk < ni) || (cc == nc && 0 <= kk < 0))
                                    && post_free.decls@[cc].kind == Kind::Append
                                    && post_free.reqs@[r].tab@[cc]@[kk] == Some(b as usize)
                                    && post_free.blocks@[b].state == BlockState::Private
                                    && base <= kk * bs + j
                                    && kk * bs + j < hi;
                                assert(kk * bs < base);
                                assert(old_m.reqs@[r].tab@[cc]@[kk] == Some(b as usize));
                            }
                        };
                        assert(pb.val@[j] == ob.val@[j]);
                    }
                };
            }
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    fn fault_keep_clear_tails(&mut self, r: usize)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() == 0,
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
            Self::spec_tail_clear_prefix(
                *old(self),
                *final(self),
                r as int,
                old(self).reqs@[r as int].n as int,
                (old(self).num_indices as int) * (old(self).block_size as int),
                old(self).decls@.len() as int,
                0,
            ),
    {
        let ghost post_free = *self;
        let nc = self.decls.len();
        let ni = self.num_indices;
        let bs = self.block_size;
        let lo = self.reqs[r].n;
        let hi = ni * bs;
        proof {
            Self::lemma_tail_clear_prefix_init(post_free, r as int, lo as int, hi as int);
        }
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                post_free.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                bs == self.block_size,
                lo == self.reqs@[r as int].n,
                hi as int == (ni as int) * (bs as int),
                (r as int) < self.reqs@.len(),
                self.reqs@ == post_free.reqs@,
                post_free.decls@ == self.decls@,
                post_free.caps@ == self.caps@,
                post_free.ver == self.ver,
                post_free.ever == self.ever,
                post_free.block_size == bs,
                post_free.max_len == self.max_len,
                post_free.max_bound == self.max_bound,
                post_free.max_in_flight == self.max_in_flight,
                post_free.num_indices == ni,
                self.blocks@.len() == post_free.blocks@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                self.reqs@[r as int].steps@.len() == 0,
                Self::spec_tail_clear_prefix(post_free, *self, r as int, lo as int, hi as int, c as int, 0),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.wf(),
                        post_free.wf(),
                        0 <= c < nc,
                        0 <= k <= ni,
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        bs == self.block_size,
                        lo == self.reqs@[r as int].n,
                        hi as int == (ni as int) * (bs as int),
                        (r as int) < self.reqs@.len(),
                        self.decls@[c as int].kind == Kind::Append,
                        self.reqs@ == post_free.reqs@,
                        post_free.decls@ == self.decls@,
                        post_free.caps@ == self.caps@,
                        post_free.ver == self.ver,
                        post_free.ever == self.ever,
                        post_free.block_size == bs,
                        post_free.max_len == self.max_len,
                        post_free.max_bound == self.max_bound,
                        post_free.max_in_flight == self.max_in_flight,
                        post_free.num_indices == ni,
                        self.blocks@.len() == post_free.blocks@.len(),
                        self.reqs@[r as int].state == RequestState::Running,
                        self.reqs@[r as int].steps@.len() == 0,
                        Self::spec_tail_clear_prefix(post_free, *self, r as int, lo as int, hi as int, c as int, k as int),
                    decreases ni - k,
                {
                    let ghost pre_k = *self;
                    if let Some(b) = self.reqs[r].tab[c][k] {
                        proof {
                            Self::lemma_tail_clear_prefix_same_state(post_free, pre_k, r as int, lo as int, hi as int, c as int, k as int, b as int);
                        }
                        if matches!(self.blocks[b].state, BlockState::Private) {
                            self.clear_private_block_range(r, c, k, b, lo, hi);
                        }
                    }
                    proof {
                        Self::lemma_tail_clear_prefix_step(post_free, pre_k, *self, r as int, lo as int, hi as int, c as int, k as int);
                    }
                    k = k + 1;
                }
            }
            proof {
                Self::lemma_tail_clear_prefix_next_row(post_free, *self, r as int, lo as int, hi as int, c as int);
            }
            c = c + 1;
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    fn fault_keep_install(
        &mut self,
        r: usize,
        base: usize,
        new_tab: Vec<Vec<Option<usize>>>,
        to_free: &Vec<usize>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() >= 1,
            spec_ran_count(old(self).reqs@[r as int].steps@) == 0 || !old(self).has_overwritten_spec(),
            base == old(self).reqs@[r as int].n,
            new_tab@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < old(self).decls@.len() ==> (#[trigger] new_tab@[c])@.len() == old(self).num_indices as int,
            forall|c: int, k: int| 0 <= c < old(self).decls@.len() && 0 <= k < old(self).num_indices as int ==> {
                let old_cell = old(self).reqs@[r as int].tab@[c]@[k];
                let new_cell = #[trigger] new_tab@[c]@[k];
                if old(self).decls@[c].kind == Kind::Append && k * (old(self).block_size as int) >= base as int {
                    new_cell.is_none()
                } else {
                    new_cell == old_cell
                }
            },
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state == BlockState::Private
                &&& old(self).spec_holds(r as int, b)
                &&& forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==> !old(self).spec_holds(r2, b)
                &&& (exists|cc: int, kk: int|
                    0 <= cc < old(self).decls@.len()
                    && old(self).decls@[cc].kind == Kind::Append
                    && 0 <= kk < old(self).num_indices as int
                    && kk * (old(self).block_size as int) >= base as int
                    && old(self).reqs@[r as int].tab@[cc]@[kk] == Some(b as usize))
            },
        ensures
            final(self).wf(),
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@ == old(self).blocks@,
            final(self).used@ == old(self).used@,
            final(self).free_count == old(self).free_count,
            final(self).reqs@.len() == old(self).reqs@.len(),
            forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                final(self).reqs@[r2] == old(self).reqs@[r2],
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].n == base,
            final(self).reqs@[r as int].rec@ == old(self).reqs@[r as int].rec@,
            final(self).reqs@[r as int].group == old(self).reqs@[r as int].group,
            final(self).reqs@[r as int].live@ == old(self).reqs@[r as int].live@,
            final(self).reqs@[r as int].tab@ == new_tab@,
            final(self).reqs@[r as int].steps@.len() == 0,
            forall|i: int, r2: int|
                0 <= i < to_free@.len() && 0 <= r2 < final(self).reqs@.len() ==>
                !#[trigger] final(self).spec_holds(r2, to_free@[i] as int),
    {
        let g = self.reqs[r].group;
        let rec_copy = clone_tokens(&self.reqs[r].rec);
        let live_copy = Self::clone_live(&self.reqs[r].live);
        let ghost pre_set = *self;
        self.reqs.set(r, Request {
            state: RequestState::Running,
            rec: rec_copy,
            n: base,
            group: g,
            tab: new_tab,
            live: live_copy,
            steps: Vec::new(),
        });
        proof {
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            Self::lemma_fault_keep_preserves_opaque(&pre_set, self, r as int);
            assert forall|i: int, r2: int|
                0 <= i < to_free@.len() && 0 <= r2 < self.reqs@.len()
            implies !#[trigger] self.spec_holds(r2, to_free@[i] as int) by {
                let b = to_free@[i] as int;
                if r2 == r as int {
                    assert(!self.spec_holds(r as int, b));
                } else {
                    assert(self.spec_holds(r2, b) == pre_set.spec_holds(r2, b));
                    assert(!pre_set.spec_holds(r2, b));
                }
            };
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(80)]
    fn fault_keep_request(&mut self, r: usize) -> (freed: Vec<usize>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() >= 1,
            spec_ran_count(old(self).reqs@[r as int].steps@) == 0 || !old(self).has_overwritten_spec(),
        ensures
            final(self).wf(),
            Self::spec_fault_keep_frame(*old(self), *final(self), r as int),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].n == old(self).reqs@[r as int].n,
            final(self).reqs@[r as int].steps@.len() == 0,
            forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                final(self).reqs@[r2] == old(self).reqs@[r2],
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).num_indices == old(self).num_indices,
    {
        let base = self.reqs[r].n;
        let (new_tab, to_free) = self.collect_and_trim_fault_tab(r, base);
        self.fault_keep_install(r, base, new_tab, &to_free);
        let ghost post_set = *self;
        self.free_unheld_list(&to_free);
        let ghost post_free = *self;
        self.fault_keep_clear_tails(r);
        proof {
            assert(spec_counters_match(*self));
            Self::lemma_fault_keep_finish(*old(self), post_set, post_free, *self, r as int, to_free@);
        }
        to_free
    }

    #[verifier::opaque]
    spec fn spec_fault_prefix_frame(init: Contexts, cur: Contexts, r_lim: int) -> bool {
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        let nb = init.blocks@.len() as int;
        let nr = init.reqs@.len() as int;
        &&& spec_same_config(init, cur)
        &&& cur.ver == init.ver
        &&& cur.ever =~= init.ever
        &&& spec_counters_match(cur)
        &&& cur.reqs@.len() == nr
        &&& forall|rr: int| r_lim <= rr < nr ==> cur.reqs@[rr] == init.reqs@[rr]
        &&& forall|rr: int| 0 <= rr < r_lim ==> {
            let old_r = init.reqs@[rr];
            let new_r = #[trigger] cur.reqs@[rr];
            if spec_fault_invalid(init, rr) {
                &&& new_r.state == RequestState::Waiting
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == 0
                &&& new_r.group == old_r.group
                &&& new_r.steps@.len() == 0
                &&& spec_req_empty_cells(new_r, nc, ni)
            } else if spec_fault_kept(init, rr) {
                let base = old_r.n as int;
                &&& new_r.state == RequestState::Running
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == old_r.n
                &&& new_r.group == old_r.group
                &&& new_r.live@ == old_r.live@
                &&& new_r.steps@.len() == 0
                &&& new_r.tab@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_r.tab@[c])@.len() == ni
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                    if init.decls@[c].kind == Kind::Append && k * bs >= base {
                        new_r.tab@[c]@[k].is_none()
                    } else {
                        new_r.tab@[c]@[k] == old_r.tab@[c]@[k]
                    }
                }
            } else {
                new_r == old_r
            }
        }
        &&& forall|b: int| 0 <= b < nb ==> {
            let ob = init.blocks@[b];
            let pb = #[trigger] cur.blocks@[b];
            let freed_by_invalid = ob.state == BlockState::Private
                && exists|rr: int| 0 <= rr < r_lim && spec_fault_invalid(init, rr) && init.spec_holds(rr, b);
            let freed_by_kept = exists|rr: int, c: int, k: int|
                0 <= rr < r_lim && spec_fault_kept(init, rr)
                && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= init.reqs@[rr].n as int
                && init.reqs@[rr].tab@[c]@[k] == Some(b as usize);
            if freed_by_invalid || freed_by_kept {
                spec_block_free(pb, bs as nat)
            } else {
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|rr: int, c: int, k: int|
                        0 <= rr < r_lim && spec_fault_kept(init, rr)
                        && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= init.reqs@[rr].n as int
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
        }
    }

    proof fn lemma_fault_prefix_init(init: Contexts)
        requires
            init.wf(),
        ensures
            Self::spec_fault_prefix_frame(init, init, 0),
    {
        reveal(Contexts::spec_fault_prefix_frame);
    }

    proof fn lemma_fault_init_kept_is_priv(init: Contexts, rr: int, c: int, k: int, b: int)
        requires
            init.wf(),
            0 <= rr < init.reqs@.len(),
            spec_fault_kept(init, rr),
            0 <= c < init.decls@.len(),
            init.decls@[c].kind == Kind::Append,
            0 <= k < init.num_indices as int,
            0 <= b < init.blocks@.len(),
            k * (init.block_size as int) >= init.reqs@[rr].n as int,
            init.reqs@[rr].tab@[c]@[k] == Some(b as usize),
        ensures
            init.blocks@[b].state == BlockState::Private,
            init.spec_holds(rr, b),
    {
        let bs = init.block_size as int;
        assert((k + 1) * bs > k * bs) by (nonlinear_arith) requires bs >= 1;
        assert((k + 1) * bs > init.reqs@[rr].n as int);
        assert(init.spec_holds_tab(rr, b));
    }

    proof fn lemma_fault_kept_disjoint_from_earlier(init: Contexts, r: int, b: int)
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
            0 <= b < init.blocks@.len(),
            init.blocks@[b].state == BlockState::Private,
            init.spec_holds(r, b),
        ensures
            forall|rr: int| 0 <= rr < r ==> !init.spec_holds(rr, b),
    {
        reveal(Contexts::priv_unique);
    }

    proof fn lemma_fault_kept_not_already_freed(init: Contexts, r: int, b: int)
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
            0 <= b < init.blocks@.len(),
            spec_fault_kept(init, r),
            (init.blocks@[b].state == BlockState::Private
                && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b))
            || (exists|rr: int, c: int, k: int|
                0 <= rr < r && spec_fault_kept(init, rr)
                && 0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[rr].n as int
                && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)),
        ensures
            !(exists|c: int, k: int|
                0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[r].n as int
                && init.reqs@[r].tab@[c]@[k] == Some(b as usize)),
    {
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        if exists|c: int, k: int|
            0 <= c < nc && init.decls@[c].kind == Kind::Append
            && 0 <= k < ni && k * bs >= init.reqs@[r].n as int
            && init.reqs@[r].tab@[c]@[k] == Some(b as usize)
        {
            let (c, k) = choose|c: int, k: int|
                0 <= c < nc && init.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= init.reqs@[r].n as int
                && init.reqs@[r].tab@[c]@[k] == Some(b as usize);
            Self::lemma_fault_init_kept_is_priv(init, r, c, k, b);
            Self::lemma_fault_kept_disjoint_from_earlier(init, r, b);
            if init.blocks@[b].state == BlockState::Private
                && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b)
            {
                let rr = choose|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b);
                assert(!init.spec_holds(rr, b));
            } else {
                let (rr, c2, k2) = choose|rr: int, c2: int, k2: int|
                    0 <= rr < r && spec_fault_kept(init, rr)
                    && 0 <= c2 < nc && init.decls@[c2].kind == Kind::Append
                    && 0 <= k2 < ni && k2 * bs >= init.reqs@[rr].n as int
                    && init.reqs@[rr].tab@[c2]@[k2] == Some(b as usize);
                Self::lemma_fault_init_kept_is_priv(init, rr, c2, k2, b);
                assert(!init.spec_holds(rr, b));
            }
        }
    }

    proof fn lemma_fault_prefix_step_block(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        r: int,
        b: int,
    )
        requires
            0 <= r < init.reqs@.len(),
            0 <= b < init.blocks@.len(),
            (spec_fault_kept(init, r) && (
                (init.blocks@[b].state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b))
                || (exists|rr: int, c: int, k: int|
                    0 <= rr < r && spec_fault_kept(init, rr)
                    && 0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                    && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[rr].n as int
                    && init.reqs@[rr].tab@[c]@[k] == Some(b as usize))
            )) ==> !(exists|c: int, k: int|
                0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[r].n as int
                && init.reqs@[r].tab@[c]@[k] == Some(b as usize)),
            Self::spec_fault_prefix_frame(init, pre, r),
            if spec_fault_invalid(init, r) {
                if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r, b) {
                    spec_block_free(cur.blocks@[b], init.block_size as nat)
                } else {
                    cur.blocks@[b] == pre.blocks@[b]
                }
            } else if spec_fault_kept(init, r) {
                Self::spec_fault_keep_frame(pre, cur, r)
            } else {
                cur.blocks@[b] == pre.blocks@[b]
            },
        ensures
            ({
                let nc = init.decls@.len() as int;
                let ni = init.num_indices as int;
                let bs = init.block_size as int;
                let ob = init.blocks@[b];
                let pb = cur.blocks@[b];
                let freed_by_invalid = ob.state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r + 1 && spec_fault_invalid(init, rr) && init.spec_holds(rr, b);
                let freed_by_kept = exists|rr: int, c: int, k: int|
                    0 <= rr < r + 1 && spec_fault_kept(init, rr)
                    && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                    && 0 <= k < ni && k * bs >= init.reqs@[rr].n as int
                    && init.reqs@[rr].tab@[c]@[k] == Some(b as usize);
                if freed_by_invalid || freed_by_kept {
                    spec_block_free(pb, bs as nat)
                } else {
                    &&& pb.state == ob.state
                    &&& pb.group == ob.group
                    &&& pb.key == ob.key
                    &&& pb.val@.len() == bs
                    &&& forall|j: int| 0 <= j < bs ==> {
                        if exists|rr: int, c: int, k: int|
                            0 <= rr < r + 1 && spec_fault_kept(init, rr)
                            && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                            && 0 <= k < ni
                            && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)
                            && ob.state == BlockState::Private
                            && k * bs + j >= init.reqs@[rr].n as int
                        {
                            pb.val@[j].is_none()
                        } else {
                            pb.val@[j] == ob.val@[j]
                        }
                    }
                }
            }),
    {
        reveal(Contexts::spec_fault_prefix_frame);
        reveal(Contexts::spec_fault_keep_frame);
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        let ob = init.blocks@[b];
        let mb = pre.blocks@[b];
        let pb = cur.blocks@[b];
        assert(pre.reqs@[r] == init.reqs@[r]);
        assert(pre.spec_holds(r, b) == init.spec_holds(r, b));

        let pre_inv = ob.state == BlockState::Private
            && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b);
        let pre_kept = exists|rr: int, c: int, k: int|
            0 <= rr < r && spec_fault_kept(init, rr)
            && 0 <= c < nc && init.decls@[c].kind == Kind::Append
            && 0 <= k < ni && k * bs >= init.reqs@[rr].n as int
            && init.reqs@[rr].tab@[c]@[k] == Some(b as usize);

        if pre_inv || pre_kept {
            assert(spec_block_free(mb, bs as nat));
            assert(mb.state == BlockState::Free);
            if spec_fault_kept(init, r) {
                assert(pb.state == BlockState::Free);
                assert(pb.group.is_none());
                assert(pb.key.is_none());
                assert(pb.val@ =~= blank_val(bs as nat));
            } else {
                assert(pb == mb);
            }
            assert(spec_block_free(pb, bs as nat));
        } else if spec_fault_invalid(init, r) {
            if ob.state == BlockState::Private && init.spec_holds(r, b) {
                assert(mb.state == BlockState::Private && pre.spec_holds(r, b));
                assert(spec_block_free(pb, bs as nat));
            } else {
                assert(!(mb.state == BlockState::Private && pre.spec_holds(r, b)));
                assert(pb == mb);
            }
        } else if spec_fault_kept(init, r) {
            let r_base = init.reqs@[r].n as int;
            assert(pre.reqs@[r].n as int == r_base);
            if exists|c: int, k: int|
                0 <= c < nc && init.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= r_base
                && init.reqs@[r].tab@[c]@[k] == Some(b as usize)
            {
                assert(spec_block_free(pb, bs as nat));
            } else {
                assert(pb.state == ob.state && pb.group == ob.group && pb.key == ob.key && pb.val@.len() == bs);
                assert forall|j: int| 0 <= j < bs implies {
                    if exists|rr: int, c: int, k: int|
                        0 <= rr < r + 1 && spec_fault_kept(init, rr)
                        && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= init.reqs@[rr].n as int
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                } by {
                    if exists|c: int, k: int|
                        0 <= c < nc && init.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.reqs@[r].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= r_base
                    {
                        assert(pb.val@[j].is_none());
                    } else if exists|rr: int, c: int, k: int|
                        0 <= rr < r && spec_fault_kept(init, rr)
                        && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= init.reqs@[rr].n as int
                    {
                        assert(mb.val@[j].is_none());
                        assert(pb.val@[j] == mb.val@[j]);
                    } else {
                        assert(mb.val@[j] == ob.val@[j]);
                        assert(pb.val@[j] == mb.val@[j]);
                    }
                };
            }
        } else {
            assert(pb == mb);
        }
    }

    #[verifier::opaque]
    spec fn spec_fault_prefix_reqs_part(init: Contexts, cur: Contexts, r_lim: int) -> bool {
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        let nr = init.reqs@.len() as int;
        &&& spec_same_config(init, cur)
        &&& cur.ver == init.ver
        &&& cur.ever =~= init.ever
        &&& spec_counters_match(cur)
        &&& cur.reqs@.len() == nr
        &&& forall|rr: int| r_lim <= rr < nr ==> cur.reqs@[rr] == init.reqs@[rr]
        &&& forall|rr: int| 0 <= rr < r_lim ==> {
            let old_r = init.reqs@[rr];
            let new_r = #[trigger] cur.reqs@[rr];
            if spec_fault_invalid(init, rr) {
                &&& new_r.state == RequestState::Waiting
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == 0
                &&& new_r.group == old_r.group
                &&& new_r.steps@.len() == 0
                &&& spec_req_empty_cells(new_r, nc, ni)
            } else if spec_fault_kept(init, rr) {
                let base = old_r.n as int;
                &&& new_r.state == RequestState::Running
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == old_r.n
                &&& new_r.group == old_r.group
                &&& new_r.live@ == old_r.live@
                &&& new_r.steps@.len() == 0
                &&& new_r.tab@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_r.tab@[c])@.len() == ni
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                    if init.decls@[c].kind == Kind::Append && k * bs >= base {
                        new_r.tab@[c]@[k].is_none()
                    } else {
                        new_r.tab@[c]@[k] == old_r.tab@[c]@[k]
                    }
                }
            } else {
                new_r == old_r
            }
        }
    }

    #[verifier::opaque]
    spec fn spec_fault_prefix_blocks_part(init: Contexts, cur: Contexts, r_lim: int) -> bool {
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let bs = init.block_size as int;
        let nb = init.blocks@.len() as int;
        forall|b: int| 0 <= b < nb ==> {
            let ob = init.blocks@[b];
            let pb = #[trigger] cur.blocks@[b];
            let freed_by_invalid = ob.state == BlockState::Private
                && exists|rr: int| 0 <= rr < r_lim && spec_fault_invalid(init, rr) && init.spec_holds(rr, b);
            let freed_by_kept = exists|rr: int, c: int, k: int|
                0 <= rr < r_lim && spec_fault_kept(init, rr)
                && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= init.reqs@[rr].n as int
                && init.reqs@[rr].tab@[c]@[k] == Some(b as usize);
            if freed_by_invalid || freed_by_kept {
                spec_block_free(pb, bs as nat)
            } else {
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|rr: int, c: int, k: int|
                        0 <= rr < r_lim && spec_fault_kept(init, rr)
                        && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= init.reqs@[rr].n as int
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
        }
    }

    #[verifier::opaque]
    spec fn spec_fault_kept_not_freed_all(init: Contexts, r: int) -> bool {
        forall|b: int| 0 <= b < init.blocks@.len() ==> (
            (spec_fault_kept(init, r) && (
                (init.blocks@[b].state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b))
                || (exists|rr: int, c: int, k: int|
                    0 <= rr < r && spec_fault_kept(init, rr)
                    && 0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                    && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[rr].n as int
                    && init.reqs@[rr].tab@[c]@[k] == Some(b as usize))
            )) ==> !(exists|c: int, k: int|
                0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[r].n as int
                && init.reqs@[r].tab@[c]@[k] == Some(b as usize))
        )
    }

    proof fn lemma_fault_prefix_not_freed_all(init: Contexts, r: int)
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
        ensures
            Self::spec_fault_kept_not_freed_all(init, r),
    {
        assert forall|b: int|
            0 <= b < init.blocks@.len()
            && spec_fault_kept(init, r)
            && (
                (init.blocks@[b].state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b))
                || (exists|rr: int, c: int, k: int|
                    0 <= rr < r && spec_fault_kept(init, rr)
                    && 0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                    && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[rr].n as int
                    && init.reqs@[rr].tab@[c]@[k] == Some(b as usize))
            )
        implies !(exists|c: int, k: int|
            0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
            && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[r].n as int
            && init.reqs@[r].tab@[c]@[k] == Some(b as usize))
        by {
            Self::lemma_fault_kept_not_already_freed(init, r, b);
        };
        reveal(Contexts::spec_fault_kept_not_freed_all);
    }

    proof fn lemma_fault_prefix_step_reqs(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        r: int,
    )
        requires
            0 <= r < init.reqs@.len(),
            spec_counters_match(cur),
            Self::spec_fault_prefix_frame(init, pre, r),
            if spec_fault_invalid(init, r) {
                &&& spec_same_config(pre, cur)
                &&& cur.ver == pre.ver
                &&& cur.ever == pre.ever
                &&& cur.reqs@.len() == pre.reqs@.len()
                &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==> cur.reqs@[rr] == pre.reqs@[rr]
                &&& cur.reqs@[r].state == RequestState::Waiting
                &&& cur.reqs@[r].n == 0
                &&& cur.reqs@[r].steps@.len() == 0
                &&& cur.reqs@[r].rec@ == pre.reqs@[r].rec@
                &&& cur.reqs@[r].group == pre.reqs@[r].group
                &&& spec_req_empty_cells(cur.reqs@[r], pre.decls@.len() as int, pre.num_indices as int)
            } else if spec_fault_kept(init, r) {
                Self::spec_fault_keep_frame(pre, cur, r)
            } else {
                cur == pre
            },
        ensures
            Self::spec_fault_prefix_reqs_part(init, cur, r + 1),
    {
        reveal(Contexts::spec_fault_prefix_frame);
        reveal(Contexts::spec_fault_keep_frame);
        reveal(Contexts::spec_fault_prefix_reqs_part);
        assert forall|rr: int| 0 <= rr < r + 1 implies {
            let nc = init.decls@.len() as int;
            let ni = init.num_indices as int;
            let bs = init.block_size as int;
            let old_r = init.reqs@[rr];
            let new_r = #[trigger] cur.reqs@[rr];
            if spec_fault_invalid(init, rr) {
                &&& new_r.state == RequestState::Waiting
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == 0
                &&& new_r.group == old_r.group
                &&& new_r.steps@.len() == 0
                &&& spec_req_empty_cells(new_r, nc, ni)
            } else if spec_fault_kept(init, rr) {
                let base = old_r.n as int;
                &&& new_r.state == RequestState::Running
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == old_r.n
                &&& new_r.group == old_r.group
                &&& new_r.live@ == old_r.live@
                &&& new_r.steps@.len() == 0
                &&& new_r.tab@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_r.tab@[c])@.len() == ni
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                    if init.decls@[c].kind == Kind::Append && k * bs >= base {
                        new_r.tab@[c]@[k].is_none()
                    } else {
                        new_r.tab@[c]@[k] == old_r.tab@[c]@[k]
                    }
                }
            } else {
                new_r == old_r
            }
        } by {
            if rr < r {
                assert(cur.reqs@[rr] == pre.reqs@[rr]);
            } else {
                assert(rr == r);
                assert(pre.reqs@[r] == init.reqs@[r]);
            }
        };
    }

    proof fn lemma_fault_prefix_step_blocks(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        r: int,
    )
        requires
            0 <= r < init.reqs@.len(),
            Self::spec_fault_prefix_frame(init, pre, r),
            Self::spec_fault_kept_not_freed_all(init, r),
            if spec_fault_invalid(init, r) {
                forall|b: int| 0 <= b < pre.blocks@.len() ==> {
                    if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r, b) {
                        spec_block_free(#[trigger] cur.blocks@[b], pre.block_size as nat)
                    } else {
                        cur.blocks@[b] == pre.blocks@[b]
                    }
                }
            } else if spec_fault_kept(init, r) {
                Self::spec_fault_keep_frame(pre, cur, r)
            } else {
                cur == pre
            },
        ensures
            Self::spec_fault_prefix_blocks_part(init, cur, r + 1),
    {
        assert(spec_same_config(init, pre)) by {
            reveal(Contexts::spec_fault_prefix_frame);
        };
        assert forall|b: int| 0 <= b < init.blocks@.len() implies {
            let nc = init.decls@.len() as int;
            let ni = init.num_indices as int;
            let bs = init.block_size as int;
            let ob = init.blocks@[b];
            let pb = #[trigger] cur.blocks@[b];
            let freed_by_invalid = ob.state == BlockState::Private
                && exists|rr: int| 0 <= rr < r + 1 && spec_fault_invalid(init, rr) && init.spec_holds(rr, b);
            let freed_by_kept = exists|rr: int, c: int, k: int|
                0 <= rr < r + 1 && spec_fault_kept(init, rr)
                && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= init.reqs@[rr].n as int
                && init.reqs@[rr].tab@[c]@[k] == Some(b as usize);
            if freed_by_invalid || freed_by_kept {
                spec_block_free(pb, bs as nat)
            } else {
                &&& pb.state == ob.state
                &&& pb.group == ob.group
                &&& pb.key == ob.key
                &&& pb.val@.len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|rr: int, c: int, k: int|
                        0 <= rr < r + 1 && spec_fault_kept(init, rr)
                        && 0 <= c < nc && init.decls@[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.reqs@[rr].tab@[c]@[k] == Some(b as usize)
                        && ob.state == BlockState::Private
                        && k * bs + j >= init.reqs@[rr].n as int
                    {
                        pb.val@[j].is_none()
                    } else {
                        pb.val@[j] == ob.val@[j]
                    }
                }
            }
        } by {
            assert((spec_fault_kept(init, r) && (
                (init.blocks@[b].state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r && spec_fault_invalid(init, rr) && init.spec_holds(rr, b))
                || (exists|rr: int, c: int, k: int|
                    0 <= rr < r && spec_fault_kept(init, rr)
                    && 0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                    && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[rr].n as int
                    && init.reqs@[rr].tab@[c]@[k] == Some(b as usize))
            )) ==> !(exists|c: int, k: int|
                0 <= c < init.decls@.len() && init.decls@[c].kind == Kind::Append
                && 0 <= k < init.num_indices as int && k * (init.block_size as int) >= init.reqs@[r].n as int
                && init.reqs@[r].tab@[c]@[k] == Some(b as usize))) by {
                reveal(Contexts::spec_fault_kept_not_freed_all);
            };
            Self::lemma_fault_prefix_step_block(init, pre, cur, r, b);
        };
        reveal(Contexts::spec_fault_prefix_blocks_part);
    }

    proof fn lemma_fault_prefix_pack(
        init: Contexts,
        cur: Contexts,
        r_lim: int,
    )
        requires
            Self::spec_fault_prefix_reqs_part(init, cur, r_lim),
            Self::spec_fault_prefix_blocks_part(init, cur, r_lim),
        ensures
            Self::spec_fault_prefix_frame(init, cur, r_lim),
    {
        reveal(Contexts::spec_fault_prefix_reqs_part);
        reveal(Contexts::spec_fault_prefix_blocks_part);
        reveal(Contexts::spec_fault_prefix_frame);
    }

    proof fn lemma_fault_prefix_step(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        r: int,
    )
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
            spec_counters_match(cur),
            Self::spec_fault_prefix_frame(init, pre, r),
            if spec_fault_invalid(init, r) {
                &&& spec_same_config(pre, cur)
                &&& cur.ver == pre.ver
                &&& cur.ever == pre.ever
                &&& cur.reqs@.len() == pre.reqs@.len()
                &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==> cur.reqs@[rr] == pre.reqs@[rr]
                &&& cur.reqs@[r].state == RequestState::Waiting
                &&& cur.reqs@[r].n == 0
                &&& cur.reqs@[r].steps@.len() == 0
                &&& cur.reqs@[r].rec@ == pre.reqs@[r].rec@
                &&& cur.reqs@[r].group == pre.reqs@[r].group
                &&& spec_req_empty_cells(cur.reqs@[r], pre.decls@.len() as int, pre.num_indices as int)
                &&& forall|b: int| 0 <= b < pre.blocks@.len() ==> {
                    if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r, b) {
                        spec_block_free(#[trigger] cur.blocks@[b], pre.block_size as nat)
                    } else {
                        cur.blocks@[b] == pre.blocks@[b]
                    }
                }
            } else if spec_fault_kept(init, r) {
                Self::spec_fault_keep_frame(pre, cur, r)
            } else {
                cur == pre
            },
        ensures
            Self::spec_fault_prefix_frame(init, cur, r + 1),
    {
        Self::lemma_fault_prefix_not_freed_all(init, r);
        Self::lemma_fault_prefix_step_reqs(init, pre, cur, r);
        Self::lemma_fault_prefix_step_blocks(init, pre, cur, r);
        Self::lemma_fault_prefix_pack(init, cur, r + 1);
    }

    proof fn lemma_fault_prefix_finish(init: Contexts, post: Contexts)
        requires
            exists|r: int| 0 <= r < init.reqs@.len() && spec_fault_lost(init, r),
            Self::spec_fault_prefix_frame(init, post, init.reqs@.len() as int),
        ensures
            spec_fault(init, post),
    {
        reveal(Contexts::spec_fault_prefix_frame);
        reveal(spec_fault);
        assert(init.spec_decls() == init.decls@);
        assert(init.spec_reqs() == init.reqs@);
        assert(init.spec_blocks() == init.blocks@);
        assert(post.spec_reqs() == post.reqs@);
        assert(post.spec_blocks() == post.blocks@);
        assert forall|r: int| 0 <= r < init.spec_reqs().len() implies {
            let nc = init.spec_decls().len() as int;
            let ni = init.spec_num_indices() as int;
            let bs = init.spec_block_size() as int;
            let old_r = init.spec_reqs()[r];
            let new_r = #[trigger] post.spec_reqs()[r];
            if spec_fault_invalid(init, r) {
                &&& new_r.state == RequestState::Waiting
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == 0
                &&& new_r.group == old_r.group
                &&& new_r.steps@.len() == 0
                &&& spec_req_empty_cells(new_r, nc, ni)
            } else if spec_fault_kept(init, r) {
                let base = old_r.n as int;
                &&& new_r.state == RequestState::Running
                &&& new_r.rec@ == old_r.rec@
                &&& new_r.n == old_r.n
                &&& new_r.group == old_r.group
                &&& new_r.live@ == old_r.live@
                &&& new_r.steps@.len() == 0
                &&& new_r.tab@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_r.tab@[c])@.len() == ni
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                    if init.spec_decls()[c].kind == Kind::Append && k * bs >= base {
                        new_r.tab@[c]@[k].is_none()
                    } else {
                        new_r.tab@[c]@[k] == old_r.tab@[c]@[k]
                    }
                }
            } else {
                new_r == old_r
            }
        } by {
            assert(post.spec_reqs()[r] == post.reqs@[r]);
        };
        assert forall|b: int| 0 <= b < init.spec_blocks().len() implies {
            let nc = init.spec_decls().len() as int;
            let ni = init.spec_num_indices() as int;
            let bs = init.spec_block_size() as int;
            let nr = init.spec_reqs().len() as int;
            let ob = init.spec_blocks()[b];
            let pb = #[trigger] post.spec_blocks()[b];
            let freed_by_invalid = ob.spec_state() == BlockState::Private
                && exists|r: int| 0 <= r < nr && spec_fault_invalid(init, r) && init.spec_holds(r, b);
            let freed_by_kept = exists|r: int, c: int, k: int|
                0 <= r < nr && spec_fault_kept(init, r)
                && 0 <= c < nc && init.spec_decls()[c].kind == Kind::Append
                && 0 <= k < ni && k * bs >= init.spec_reqs()[r].n as int
                && init.spec_reqs()[r].tab@[c]@[k] == Some(b as usize);
            if freed_by_invalid || freed_by_kept {
                spec_block_free(pb, bs as nat)
            } else {
                &&& pb.spec_state() == ob.spec_state()
                &&& pb.spec_group() == ob.spec_group()
                &&& pb.spec_key() == ob.spec_key()
                &&& pb.spec_val().len() == bs
                &&& forall|j: int| 0 <= j < bs ==> {
                    if exists|r: int, c: int, k: int|
                        0 <= r < nr && spec_fault_kept(init, r)
                        && 0 <= c < nc && init.spec_decls()[c].kind == Kind::Append
                        && 0 <= k < ni
                        && init.spec_reqs()[r].tab@[c]@[k] == Some(b as usize)
                        && ob.spec_state() == BlockState::Private
                        && k * bs + j >= init.spec_reqs()[r].n as int
                    {
                        pb.spec_val()[j].is_none()
                    } else {
                        pb.spec_val()[j] == ob.spec_val()[j]
                    }
                }
            }
        } by {
            assert(post.spec_blocks()[b] == post.blocks@[b]);
            assert(init.spec_blocks()[b] == init.blocks@[b]);
        };
    }

    fn has_any_fault_lost(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> exists|rr: int| 0 <= rr < self.reqs@.len() && spec_fault_lost(*self, rr),
    {
        let nr = self.reqs.len();
        let mut any_lost = false;
        let mut r: usize = 0;
        while r < nr
            invariant
                0 <= r <= nr,
                nr == self.reqs@.len(),
                any_lost <==> exists|rr: int| 0 <= rr < r as int && spec_fault_lost(*self, rr),
            decreases nr - r,
        {
            proof {
                assert(self.spec_reqs()[r as int] == self.reqs@[r as int]);
            }
            if matches!(self.reqs[r].state, RequestState::Running) && !self.reqs[r].steps.is_empty() {
                proof {
                    assert(spec_fault_lost(*self, r as int));
                }
                any_lost = true;
            } else {
                proof {
                    assert(!spec_fault_lost(*self, r as int));
                    if any_lost {
                        let rr = choose|rr: int| 0 <= rr < r as int && spec_fault_lost(*self, rr);
                        assert(0 <= rr < (r as int) + 1 && spec_fault_lost(*self, rr));
                    }
                }
            }
            r = r + 1;
        }
        any_lost
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(40)]
    pub(super) fn fault_inner(&mut self) -> (res: Option<(Vec<usize>, Vec<usize>, Vec<usize>)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            res.is_some() ==> spec_fault(*old(self), *final(self)),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            final(self).reqs@.len() == old(self).reqs@.len(),
            res.is_some() ==> {
                // C8 FaultKeeps: a lost step costs a running request nothing but its own
                // positions unless a forwarded step overwrote an overwritten context in place.
                &&& forall|r: int| 0 <= r < final(self).reqs@.len() ==>
                    final(self).reqs@[r].steps@.len() == 0
                &&& forall|r: int| 0 <= r < old(self).reqs@.len() ==> (
                    old(self).reqs@[r].state == RequestState::Running
                    && (spec_ran_count(old(self).reqs@[r].steps@) == 0
                        || !old(self).has_overwritten_spec())
                    ==> (
                        final(self).reqs@[r].state == RequestState::Running
                        && final(self).reqs@[r].n == old(self).reqs@[r].n
                    )
                )
            },
    {
        if !self.has_any_fault_lost() {
            return None;
        }
        let nr = self.reqs.len();

        let has_ow = self.count_overwritten() > 0;
        proof {
            assert(has_ow <==> self.has_overwritten_spec()) by {
                assert(forall|cc: int| 0 <= cc <= self.decls@.len() ==>
                    (count_ow_from(self.decls@, cc) > 0
                        <==> exists|c: int| cc <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite)) by {
                    Self::lemma_count_ow_pos_iff_exists(self.decls@, 0);
                };
            };
            Self::lemma_fault_prefix_init(*old(self));
        }

        let mut reset: Vec<usize> = Vec::new();
        let mut kept: Vec<usize> = Vec::new();
        let mut freed: Vec<usize> = Vec::new();
        let mut r: usize = 0;
        while r < nr
            invariant
                self.wf(),
                old(self).wf(),
                0 <= r <= nr,
                nr == self.reqs@.len(),
                self.reqs@.len() == old(self).reqs@.len(),
                self.decls@ == old(self).decls@,
                has_ow <==> old(self).has_overwritten_spec(),
                exists|rr: int| 0 <= rr < nr as int && spec_fault_lost(*old(self), rr),
                Self::spec_fault_prefix_frame(*old(self), *self, r as int),
                forall|rr: int| r as int <= rr < nr as int ==> self.reqs@[rr] == old(self).reqs@[rr],
                forall|rr: int| 0 <= rr < r as int ==> self.reqs@[rr].steps@.len() == 0,
                forall|rr: int| 0 <= rr < r as int ==> (
                    old(self).reqs@[rr].state == RequestState::Running
                    && (spec_ran_count(old(self).reqs@[rr].steps@) == 0
                        || !old(self).has_overwritten_spec())
                    ==> (
                        self.reqs@[rr].state == RequestState::Running
                        && self.reqs@[rr].n == old(self).reqs@[rr].n
                    )
                ),
            decreases nr - r,
        {
            let ghost pre_r = *self;
            proof {
                assert(old(self).spec_reqs()[r as int] == pre_r.reqs@[r as int]);
            }
            if matches!(self.reqs[r].state, RequestState::Running) && !self.reqs[r].steps.is_empty() {
                let is_fwd = self.reqs[r].steps[0].forwarded;
                proof {
                    reveal(Contexts::step_inv);
                    lemma_ran_count_props(self.reqs@[r as int].steps@);
                    assert(is_fwd <==> spec_ran_count(old(self).reqs@[r as int].steps@) > 0);
                }
                if is_fwd && has_ow {
                    let req_freed = self.release_request(r, RequestState::Waiting);
                    append_usizes(&mut freed, &req_freed);
                    reset.push(r);
                } else {
                    let req_freed = self.fault_keep_request(r);
                    append_usizes(&mut freed, &req_freed);
                    kept.push(r);
                }
            }
            proof {
                assert(spec_counters_match(*self));
                Self::lemma_fault_prefix_step(*old(self), pre_r, *self, r as int);
            }
            r = r + 1;
        }
        proof {
            Self::lemma_fault_prefix_finish(*old(self), *self);
        }
        Some((reset, kept, freed))
    }

    proof fn lemma_count_ow_pos_iff_exists(decls: Seq<ContextDecl>, c: int)
        requires
            0 <= c <= decls.len(),
        ensures
            forall|cc: int| c <= cc <= decls.len() ==>
                (count_ow_from(decls, cc) > 0
                    <==> exists|i: int| cc <= i < decls.len() && decls[i].kind == Kind::Overwrite),
        decreases decls.len() - c,
    {
        if c < decls.len() {
            Self::lemma_count_ow_pos_iff_exists(decls, c + 1);
            if decls[c].kind == Kind::Overwrite {
                assert(count_ow_from(decls, c) > 0);
                assert(c <= c < decls.len() && decls[c].kind == Kind::Overwrite);
            } else {
                if count_ow_from(decls, c) > 0 {
                    assert(count_ow_from(decls, c + 1) > 0);
                    let i = choose|i: int| c + 1 <= i < decls.len() && decls[i].kind == Kind::Overwrite;
                    assert(c <= i < decls.len() && decls[i].kind == Kind::Overwrite);
                }
                if exists|i: int| c <= i < decls.len() && decls[i].kind == Kind::Overwrite {
                    let i = choose|i: int| c <= i < decls.len() && decls[i].kind == Kind::Overwrite;
                    assert(i >= c + 1);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6. Move (`Move`, C7 HandoffKeeps)
    // -----------------------------------------------------------------------

    pub(super) proof fn lemma_tab_entry_valid(&self, r: int, c: int, k: int)
        requires
            self.wf(),
            0 <= r < self.reqs@.len(),
            0 <= c < self.decls@.len(),
            0 <= k < self.num_indices as int,
        ensures
            match self.reqs@[r].tab@[c]@[k] {
                Some(b) => (b as int) < self.blocks@.len() && self.blocks@[b as int].state != BlockState::Free,
                None => true,
            },
    {
        if self.reqs@[r].state == RequestState::Running {
            match self.decls@[c].kind {
                Kind::Append => {}
                Kind::Overwrite => {}
            }
        }
    }

    proof fn lemma_tab_all_entries_valid(&self, r: int)
        requires
            self.wf(),
            0 <= r < self.reqs@.len(),
        ensures
            forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                match #[trigger] self.reqs@[r].tab@[c]@[k] {
                    Some(b) => (b as int) < self.blocks@.len() && self.blocks@[b as int].state != BlockState::Free,
                    None => true,
                },
    {
        assert forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int implies
            match #[trigger] self.reqs@[r].tab@[c]@[k] {
                Some(b) => (b as int) < self.blocks@.len() && self.blocks@[b as int].state != BlockState::Free,
                None => true,
            }
        by {
            self.lemma_tab_entry_valid(r, c, k);
        };
    }

    spec fn count_move_priv_row(row: Seq<Option<usize>>, blocks: Seq<Block>, k: int) -> nat
        decreases row.len() - k,
    {
        if k < 0 || k >= row.len() {
            0
        } else {
            let add: nat = match row[k] {
                Some(b) if (b as int) < blocks.len() && blocks[b as int].state == BlockState::Private => 1,
                _ => 0,
            };
            add + Self::count_move_priv_row(row, blocks, k + 1)
        }
    }

    spec fn count_move_priv_tab(tab: Seq<Vec<Option<usize>>>, blocks: Seq<Block>, c: int) -> nat
        decreases tab.len() - c,
    {
        if c < 0 || c >= tab.len() {
            0
        } else {
            Self::count_move_priv_row(tab[c]@, blocks, 0) + Self::count_move_priv_tab(tab, blocks, c + 1)
        }
    }

    proof fn lemma_count_move_priv_same_nonfree(
        row: Seq<Option<usize>>,
        b1: Seq<Block>,
        b2: Seq<Block>,
        k: int,
    )
        requires
            0 <= k <= row.len(),
            b1.len() == b2.len(),
            forall|i: int| 0 <= i < row.len() ==> match #[trigger] row[i] {
                Some(b) => (b as int) < b1.len() && b1[b as int].state != BlockState::Free,
                None => true,
            },
            forall|b: int| 0 <= b < b1.len() && b1[b].state != BlockState::Free ==> b2[b] == b1[b],
        ensures
            Self::count_move_priv_row(row, b2, k) == Self::count_move_priv_row(row, b1, k),
        decreases row.len() - k,
    {
        if k < row.len() {
            Self::lemma_count_move_priv_same_nonfree(row, b1, b2, k + 1);
        }
    }

    proof fn lemma_count_move_priv_tab_same_nonfree(
        tab: Seq<Vec<Option<usize>>>,
        b1: Seq<Block>,
        b2: Seq<Block>,
        c: int,
    )
        requires
            0 <= c <= tab.len(),
            b1.len() == b2.len(),
            forall|cc: int, kk: int| 0 <= cc < tab.len() && 0 <= kk < tab[cc]@.len() ==> match #[trigger] tab[cc]@[kk] {
                Some(b) => (b as int) < b1.len() && b1[b as int].state != BlockState::Free,
                None => true,
            },
            forall|b: int| 0 <= b < b1.len() && b1[b].state != BlockState::Free ==> b2[b] == b1[b],
        ensures
            Self::count_move_priv_tab(tab, b2, c) == Self::count_move_priv_tab(tab, b1, c),
        decreases tab.len() - c,
    {
        if c < tab.len() {
            Self::lemma_count_move_priv_same_nonfree(tab[c]@, b1, b2, 0);
            Self::lemma_count_move_priv_tab_same_nonfree(tab, b1, b2, c + 1);
        }
    }

    fn key_in_vec(keys: &Vec<BlockKey>, key: &BlockKey) -> (found: bool)
        ensures
            found <==> exists|i: int| 0 <= i < keys@.len() && (#[trigger] keys@[i]).spec_view() == key.spec_view(),
    {
        let n = keys.len();
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == keys@.len(),
                forall|j: int| 0 <= j < i as int ==> (#[trigger] keys@[j]).spec_view() != key.spec_view(),
            decreases n - i,
        {
            if key_eq(&keys[i], key) {
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn count_move_priv_tab_capped(&self, r: usize, limit: usize) -> (res: Option<usize>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
        ensures
            match res {
                Some(cnt) => cnt as nat == Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, 0)
                    && cnt <= limit,
                None => Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, 0) > limit as nat,
            },
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let ghost total = Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, 0);
        let mut cnt: usize = 0;
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                cnt <= limit,
                total == Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, 0),
                (cnt as nat) + Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, c as int) == total,
            decreases nc - c,
        {
            let ghost rem_after = Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, (c as int) + 1);
            let mut k: usize = 0;
            while k < ni
                invariant
                    self.wf(),
                    0 <= c < nc,
                    0 <= k <= ni,
                    nc == self.decls@.len(),
                    ni == self.num_indices,
                    (r as int) < self.reqs@.len(),
                    self.reqs@[r as int].state == RequestState::Running,
                    cnt <= limit,
                    total == Self::count_move_priv_tab(self.reqs@[r as int].tab@, self.blocks@, 0),
                    (cnt as nat)
                        + Self::count_move_priv_row(self.reqs@[r as int].tab@[c as int]@, self.blocks@, k as int)
                        + rem_after == total,
                decreases ni - k,
            {
                if let Some(b) = self.reqs[r].tab[c][k] {
                    proof {
                        self.lemma_tab_entry_valid(r as int, c as int, k as int);
                    }
                    if matches!(self.blocks[b].state, BlockState::Private) {
                        if cnt >= limit {
                            proof {
                                assert(self.reqs@[r as int].tab@[c as int]@.len() == ni as int);
                                assert(self.reqs@[r as int].tab@[c as int]@[k as int] == Some(b));
                                assert((b as int) < self.blocks@.len() && self.blocks@[b as int].state == BlockState::Private);
                                assert(Self::count_move_priv_row(
                                    self.reqs@[r as int].tab@[c as int]@,
                                    self.blocks@,
                                    k as int,
                                ) == 1 + Self::count_move_priv_row(
                                    self.reqs@[r as int].tab@[c as int]@,
                                    self.blocks@,
                                    (k as int) + 1,
                                ));
                                assert(total > limit as nat);
                            }
                            return None;
                        }
                        cnt = cnt + 1;
                    }
                }
                k = k + 1;
            }
            c = c + 1;
        }
        Some(cnt)
    }

    #[verifier::opaque]
    spec fn spec_move_keys_origin(m: Contexts, r: int, g2: usize, keys: Seq<BlockKey>) -> bool {
        forall|i: int| 0 <= i < keys.len() ==> {
            let kv = (#[trigger] keys[i]).spec_view();
            &&& !m.has_shared_key(g2, kv)
            &&& exists|c: int, k: int, src: usize|
                0 <= c < m.decls@.len() && 0 <= k < m.num_indices as int
                && m.reqs@[r].tab@[c]@[k] == Some(src)
                && (src as int) < m.blocks@.len()
                && m.blocks@[src as int].state == BlockState::Shared
                && m.blocks@[src as int].key.is_some()
                && m.blocks@[src as int].key.unwrap().spec_view() == kv
        }
    }

    proof fn lemma_move_keys_origin_push(
        m: Contexts,
        r: int,
        g2: usize,
        old_keys: Seq<BlockKey>,
        kc: BlockKey,
        c: int,
        k: int,
        src: usize,
    )
        requires
            0 <= r < m.reqs@.len(),
            0 <= c < m.decls@.len(),
            0 <= k < m.num_indices as int,
            m.reqs@[r].tab@[c]@[k] == Some(src),
            (src as int) < m.blocks@.len(),
            m.blocks@[src as int].state == BlockState::Shared,
            m.blocks@[src as int].key.is_some(),
            m.blocks@[src as int].key.unwrap().spec_view() == kc.spec_view(),
            !m.has_shared_key(g2, kc.spec_view()),
            Self::spec_move_keys_origin(m, r, g2, old_keys),
        ensures
            Self::spec_move_keys_origin(m, r, g2, old_keys.push(kc)),
    {
        reveal(Contexts::spec_move_keys_origin);
        let new_keys = old_keys.push(kc);
        assert forall|i: int| 0 <= i < new_keys.len() implies {
            let kv = (#[trigger] new_keys[i]).spec_view();
            &&& !m.has_shared_key(g2, kv)
            &&& exists|cc: int, kk: int, ss: usize|
                0 <= cc < m.decls@.len() && 0 <= kk < m.num_indices as int
                && m.reqs@[r].tab@[cc]@[kk] == Some(ss)
                && (ss as int) < m.blocks@.len()
                && m.blocks@[ss as int].state == BlockState::Shared
                && m.blocks@[ss as int].key.is_some()
                && m.blocks@[ss as int].key.unwrap().spec_view() == kv
        } by {
            if i == old_keys.len() {
                assert(new_keys[i] == kc);
                assert(0 <= c < m.decls@.len() && 0 <= k < m.num_indices as int
                    && m.reqs@[r].tab@[c]@[k] == Some(src));
            } else {
                assert(new_keys[i] == old_keys[i]);
            }
        };
    }

    fn collect_move_missing_keys(&self, r: usize, g2: usize, limit: usize) -> (res: Option<Vec<BlockKey>>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Running,
            (g2 as int) < self.caps@.len(),
        ensures
            match res {
                Some(keys) => {
                    &&& keys@.len() <= limit as int
                    &&& forall|i: int| 0 <= i < keys@.len() ==> self.valid_key((#[trigger] keys@[i]).spec_view())
                    &&& Self::spec_move_keys_origin(*self, r as int, g2, keys@)
                    &&& forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                        match #[trigger] self.reqs@[r as int].tab@[c]@[k] {
                            Some(b) => self.blocks@[b as int].state == BlockState::Shared ==> {
                                let kv = self.blocks@[b as int].key.unwrap().spec_view();
                                ||| self.has_shared_key(g2, kv)
                                ||| exists|i: int| 0 <= i < keys@.len() && (#[trigger] keys@[i]).spec_view() == kv
                            },
                            None => true,
                        }
                }
                None => true,
            },
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let mut keys: Vec<BlockKey> = Vec::new();
        let mut c: usize = 0;
        proof {
            assert(Self::spec_move_keys_origin(*self, r as int, g2, keys@)) by {
                reveal(Contexts::spec_move_keys_origin);
            };
        }
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                (g2 as int) < self.caps@.len(),
                keys@.len() <= limit as int,
                forall|i: int| 0 <= i < keys@.len() ==> self.valid_key((#[trigger] keys@[i]).spec_view()),
                Self::spec_move_keys_origin(*self, r as int, g2, keys@),
                forall|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int ==>
                    match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                        Some(b) => self.blocks@[b as int].state == BlockState::Shared ==> {
                            let kv = self.blocks@[b as int].key.unwrap().spec_view();
                            ||| self.has_shared_key(g2, kv)
                            ||| exists|i: int| 0 <= i < keys@.len() && (#[trigger] keys@[i]).spec_view() == kv
                        },
                        None => true,
                    },
            decreases nc - c,
        {
            let mut k: usize = 0;
            while k < ni
                invariant
                    self.wf(),
                    0 <= c < nc,
                    0 <= k <= ni,
                    nc == self.decls@.len(),
                    ni == self.num_indices,
                    (r as int) < self.reqs@.len(),
                    self.reqs@[r as int].state == RequestState::Running,
                    (g2 as int) < self.caps@.len(),
                    keys@.len() <= limit as int,
                    forall|i: int| 0 <= i < keys@.len() ==> self.valid_key((#[trigger] keys@[i]).spec_view()),
                    Self::spec_move_keys_origin(*self, r as int, g2, keys@),
                    forall|cc: int, kk: int|
                        ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int)) ==>
                        match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                            Some(b) => self.blocks@[b as int].state == BlockState::Shared ==> {
                                let kv = self.blocks@[b as int].key.unwrap().spec_view();
                                ||| self.has_shared_key(g2, kv)
                                ||| exists|i: int| 0 <= i < keys@.len() && (#[trigger] keys@[i]).spec_view() == kv
                            },
                            None => true,
                        },
                decreases ni - k,
            {
                if let Some(b) = self.reqs[r].tab[c][k] {
                    proof {
                        self.lemma_tab_entry_valid(r as int, c as int, k as int);
                    }
                    if matches!(self.blocks[b].state, BlockState::Shared) {
                        let key_ref = match &self.blocks[b].key {
                            Some(kr) => kr,
                            None => {
                                proof { assert(false); }
                                return None;
                            }
                        };
                        let found_g2 = self.lookup_shared(g2, key_ref);
                        if found_g2.is_none() && !Self::key_in_vec(&keys, key_ref) {
                            if keys.len() >= limit {
                                return None;
                            }
                            let ghost old_keys = keys@;
                            let kc = key_ref.clone_key();
                            proof {
                                Self::lemma_move_keys_origin_push(*self, r as int, g2, old_keys, kc, c as int, k as int, b);
                            }
                            keys.push(kc);
                            proof {
                                let idx = keys@.len() - 1;
                                assert(keys@[idx].spec_view() == key_ref.spec_view());
                                assert forall|cc: int, kk: int|
                                    ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                                    implies match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                                        Some(bb) => self.blocks@[bb as int].state == BlockState::Shared ==> {
                                            let kv = self.blocks@[bb as int].key.unwrap().spec_view();
                                            ||| self.has_shared_key(g2, kv)
                                            ||| exists|i: int| 0 <= i < keys@.len() && (#[trigger] keys@[i]).spec_view() == kv
                                        },
                                        None => true,
                                    }
                                by {
                                    if let Some(bb) = self.reqs@[r as int].tab@[cc]@[kk] {
                                        if self.blocks@[bb as int].state == BlockState::Shared {
                                            let kv = self.blocks@[bb as int].key.unwrap().spec_view();
                                            if !self.has_shared_key(g2, kv) {
                                                let i = choose|i: int| 0 <= i < old_keys.len()
                                                    && (#[trigger] old_keys[i]).spec_view() == kv;
                                                assert(keys@[i] == old_keys[i]);
                                            }
                                        }
                                    }
                                };
                            }
                        } else {
                            proof {
                                if let Some(sb) = found_g2 {
                                    assert(self.blocks@[sb as int].state == BlockState::Shared);
                                    assert(self.blocks@[sb as int].group == Some(g2));
                                    assert(self.blocks@[sb as int].key.is_some());
                                    assert(self.blocks@[sb as int].key.unwrap().spec_view() == key_ref.spec_view());
                                    assert(self.has_shared_key(g2, key_ref.spec_view()));
                                }
                            }
                        }
                    }
                }
                k = k + 1;
            }
            c = c + 1;
        }
        Some(keys)
    }

    spec fn key_in_vec_spec_helper(keys: Seq<BlockKey>, kv: SpecKey) -> bool {
        exists|i: int| 0 <= i < keys.len() && (#[trigger] keys[i]).spec_view() == kv
    }

    #[verifier::opaque]
    spec fn spec_move_missing_shared_frame(old_m: Contexts, new_m: Contexts, r: int, g2: usize) -> bool {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let nb = old_m.blocks@.len() as int;
        &&& new_m.blocks@.len() == nb
        &&& forall|b: int| 0 <= b < nb && old_m.blocks@[b].state != BlockState::Free ==>
            new_m.blocks@[b] == old_m.blocks@[b]
        &&& forall|b: int| 0 <= b < nb && (#[trigger] new_m.blocks@[b]) != old_m.blocks@[b] ==> {
            &&& old_m.blocks@[b].state == BlockState::Free
            &&& exists|c: int, k: int, src: usize|
                0 <= c < nc && 0 <= k < ni
                && old_m.reqs@[r].tab@[c]@[k] == Some(src)
                && (src as int) < nb
                && old_m.blocks@[src as int].state == BlockState::Shared
                && old_m.blocks@[src as int].key.is_some()
                && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                && new_m.blocks@[b].state == BlockState::Shared
                && new_m.blocks@[b].group == Some(g2)
                && new_m.blocks@[b].key.is_some()
                && new_m.blocks@[b].key.unwrap().spec_view() == old_m.blocks@[src as int].key.unwrap().spec_view()
                && new_m.blocks@[b].val@ == old_m.blocks@[src as int].val@
        }
    }

    proof fn lemma_move_missing_shared_step(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        r: int,
        g2: usize,
        keys: Seq<BlockKey>,
        idx: int,
        b_alloc: usize,
    )
        requires
            init.wf(),
            0 <= r < init.reqs@.len(),
            0 <= idx < keys.len(),
            (b_alloc as int) < init.blocks@.len(),
            pre.blocks@.len() == init.blocks@.len(),
            cur.blocks@.len() == init.blocks@.len(),
            Self::spec_move_keys_origin(init, r, g2, keys),
            Self::spec_move_missing_shared_frame(init, pre, r, g2),
            pre.blocks@[b_alloc as int].state == BlockState::Free,
            forall|j: int| 0 <= j < init.blocks@.len() && j != b_alloc as int ==>
                cur.blocks@[j] == pre.blocks@[j],
            cur.blocks@[b_alloc as int].state == BlockState::Shared,
            cur.blocks@[b_alloc as int].group == Some(g2),
            cur.blocks@[b_alloc as int].key.is_some(),
            cur.blocks@[b_alloc as int].key.unwrap().spec_view() == keys[idx].spec_view(),
            cur.blocks@[b_alloc as int].val@ =~= key_content(keys[idx].spec_view(), init.block_size as nat),
        ensures
            Self::spec_move_missing_shared_frame(init, cur, r, g2),
    {
        reveal(Contexts::spec_move_keys_origin);
        reveal(Contexts::spec_move_missing_shared_frame);
        let nc = init.decls@.len() as int;
        let ni = init.num_indices as int;
        let nb = init.blocks@.len() as int;
        assert(init.blocks@[b_alloc as int].state == BlockState::Free) by {
            if init.blocks@[b_alloc as int].state != BlockState::Free {
                assert(pre.blocks@[b_alloc as int] == init.blocks@[b_alloc as int]);
            }
        };
        assert forall|b: int| 0 <= b < nb && (#[trigger] cur.blocks@[b]) != init.blocks@[b] implies {
            &&& init.blocks@[b].state == BlockState::Free
            &&& exists|c: int, k: int, src: usize|
                0 <= c < nc && 0 <= k < ni
                && init.reqs@[r].tab@[c]@[k] == Some(src)
                && (src as int) < nb
                && init.blocks@[src as int].state == BlockState::Shared
                && init.blocks@[src as int].key.is_some()
                && !init.has_shared_key(g2, init.blocks@[src as int].key.unwrap().spec_view())
                && cur.blocks@[b].state == BlockState::Shared
                && cur.blocks@[b].group == Some(g2)
                && cur.blocks@[b].key.is_some()
                && cur.blocks@[b].key.unwrap().spec_view() == init.blocks@[src as int].key.unwrap().spec_view()
                && cur.blocks@[b].val@ == init.blocks@[src as int].val@
        } by {
            if b == b_alloc as int {
                let kv = keys[idx].spec_view();
                let (c, k, src) = choose|c: int, k: int, src: usize|
                    0 <= c < nc && 0 <= k < ni
                    && init.reqs@[r].tab@[c]@[k] == Some(src)
                    && (src as int) < nb
                    && init.blocks@[src as int].state == BlockState::Shared
                    && init.blocks@[src as int].key.is_some()
                    && init.blocks@[src as int].key.unwrap().spec_view() == kv;
                assert(init.blocks@[src as int].val@ =~= key_content(kv, init.block_size as nat));
                assert(cur.blocks@[b].val@ =~= init.blocks@[src as int].val@);
                assert(cur.blocks@[b].val@ == init.blocks@[src as int].val@);
                assert(0 <= c < nc && 0 <= k < ni && init.reqs@[r].tab@[c]@[k] == Some(src));
            } else {
                assert(cur.blocks@[b] == pre.blocks@[b]);
            }
        };
    }

    fn alloc_move_missing_shared(&mut self, r: usize, g2: usize, keys: &Vec<BlockKey>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (g2 as int) < old(self).caps@.len(),
            (old(self).used@[g2 as int] as nat) + (keys@.len() as nat) <= old(self).caps@[g2 as int] as nat,
            (old(self).free_count as nat) >= keys@.len() as nat,
            forall|i: int| 0 <= i < keys@.len() ==> old(self).valid_key((#[trigger] keys@[i]).spec_view()),
            Self::spec_move_keys_origin(*old(self), r as int, g2, keys@),
            forall|c: int, k: int| 0 <= c < old(self).decls@.len() && 0 <= k < old(self).num_indices as int ==>
                match #[trigger] old(self).reqs@[r as int].tab@[c]@[k] {
                    Some(b) => old(self).blocks@[b as int].state == BlockState::Shared ==> {
                        let kv = old(self).blocks@[b as int].key.unwrap().spec_view();
                        ||| old(self).has_shared_key(g2, kv)
                        ||| exists|i: int| 0 <= i < keys@.len() && (#[trigger] keys@[i]).spec_view() == kv
                    },
                    None => true,
                },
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
            (final(self).used@[g2 as int] as nat) <= (old(self).used@[g2 as int] as nat) + (keys@.len() as nat),
            (final(self).free_count as nat) + (keys@.len() as nat) >= old(self).free_count as nat,
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            Self::spec_move_missing_shared_frame(*old(self), *final(self), r as int, g2),
            forall|c: int, k: int| 0 <= c < final(self).decls@.len() && 0 <= k < final(self).num_indices as int ==>
                match #[trigger] final(self).reqs@[r as int].tab@[c]@[k] {
                    Some(b) => final(self).blocks@[b as int].state == BlockState::Shared ==>
                        final(self).has_shared_key(g2, final(self).blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
    {
        let n = keys.len();
        let mut i: usize = 0;
        proof {
            assert(Self::spec_move_missing_shared_frame(*old(self), *self, r as int, g2)) by {
                reveal(Contexts::spec_move_missing_shared_frame);
            };
        }
        while i < n
            invariant
                self.wf(),
                old(self).wf(),
                0 <= i <= n,
                n == keys@.len(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                (g2 as int) < self.caps@.len(),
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
                (self.used@[g2 as int] as nat) <= (old(self).used@[g2 as int] as nat) + (i as nat),
                (self.free_count as nat) + (i as nat) >= old(self).free_count as nat,
                (old(self).used@[g2 as int] as nat) + (n as nat) <= self.caps@[g2 as int] as nat,
                (old(self).free_count as nat) >= n as nat,
                forall|j: int| 0 <= j < n as int ==> self.valid_key((#[trigger] keys@[j]).spec_view()),
                Self::spec_move_keys_origin(*old(self), r as int, g2, keys@),
                Self::spec_move_missing_shared_frame(*old(self), *self, r as int, g2),
                forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                    self.blocks@[b] == old(self).blocks@[b],
                forall|j: int| 0 <= j < i as int ==> self.has_shared_key(g2, (#[trigger] keys@[j]).spec_view()),
            decreases n - i,
        {
            if self.lookup_shared(g2, &keys[i]).is_none() {
                let ghost pre_alloc = *self;
                let b = self.alloc_shared_block(g2, keys[i].clone_key());
                proof {
                    Self::lemma_move_missing_shared_step(*old(self), pre_alloc, *self, r as int, g2, keys@, i as int, b);
                    assert(self.blocks@[b as int].state == BlockState::Shared);
                    assert(self.blocks@[b as int].group == Some(g2));
                    assert(self.blocks@[b as int].key.unwrap().spec_view() == keys@[i as int].spec_view());
                    assert(self.has_shared_key(g2, keys@[i as int].spec_view()));
                }
            }
            proof {
                assert forall|j: int| 0 <= j < i as int implies self.has_shared_key(g2, (#[trigger] keys@[j]).spec_view()) by {
                    // Any previously existing shared block in g2 is preserved because non-free blocks don't change.
                };
            }
            i = i + 1;
        }
        proof {
            assert forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
            implies match #[trigger] self.reqs@[r as int].tab@[c]@[k] {
                Some(b) => self.blocks@[b as int].state == BlockState::Shared ==>
                    self.has_shared_key(g2, self.blocks@[b as int].key.unwrap().spec_view()),
                None => true,
            } by {
                if let Some(b) = self.reqs@[r as int].tab@[c]@[k] {
                    old(self).lemma_tab_entry_valid(r as int, c, k);
                    if self.blocks@[b as int].state == BlockState::Shared {
                        assert(old(self).blocks@[b as int].state != BlockState::Free);
                        assert(old(self).blocks@[b as int] == self.blocks@[b as int]);
                        let kv = self.blocks@[b as int].key.unwrap().spec_view();
                        if old(self).has_shared_key(g2, kv) {
                            let sb = choose|sb: int| 0 <= sb < old(self).blocks@.len()
                                && old(self).blocks@[sb].state == BlockState::Shared
                                && old(self).blocks@[sb].group == Some(g2)
                                && old(self).blocks@[sb].key.is_some()
                                && old(self).blocks@[sb].key.unwrap().spec_view() == kv;
                            assert(self.blocks@[sb] == old(self).blocks@[sb]);
                            assert(self.has_shared_key(g2, kv));
                        } else {
                            let idx = choose|idx: int| 0 <= idx < keys@.len() && keys@[idx].spec_view() == kv;
                            assert(self.has_shared_key(g2, keys@[idx].spec_view()));
                        }
                    }
                }
            };
        }
    }

    #[verifier::opaque]
    spec fn spec_move_live_frame(old_m: Contexts, new_m: Contexts, new_live: Seq<Option<usize>>) -> bool {
        &&& new_m.blocks@.len() == old_m.blocks@.len()
        &&& forall|b: int| 0 <= b < old_m.blocks@.len() && (#[trigger] new_m.blocks@[b]) != old_m.blocks@[b] ==> {
            &&& old_m.blocks@[b].state == BlockState::Free
            &&& exists|c: int| 0 <= c < new_live.len() && new_live[c] == Some(b as usize)
        }
    }

    proof fn lemma_move_live_frame_push(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        prev_live: Seq<Option<usize>>,
        entry: Option<usize>,
    )
        requires
            pre.blocks@.len() == init.blocks@.len(),
            cur.blocks@.len() == init.blocks@.len(),
            Self::spec_move_live_frame(init, pre, prev_live),
            match entry {
                Some(b) => {
                    &&& (b as int) < init.blocks@.len()
                    &&& init.blocks@[b as int].state == BlockState::Free
                    &&& forall|j: int| 0 <= j < init.blocks@.len() && j != b as int ==> cur.blocks@[j] == pre.blocks@[j]
                }
                None => cur.blocks@ == pre.blocks@,
            },
        ensures
            Self::spec_move_live_frame(init, cur, prev_live.push(entry)),
    {
        reveal(Contexts::spec_move_live_frame);
        let next_live = prev_live.push(entry);
        assert forall|b: int| 0 <= b < init.blocks@.len() && (#[trigger] cur.blocks@[b]) != init.blocks@[b] implies {
            &&& init.blocks@[b].state == BlockState::Free
            &&& exists|c: int| 0 <= c < next_live.len() && next_live[c] == Some(b as usize)
        } by {
            if cur.blocks@[b] != pre.blocks@[b] {
                assert(entry == Some(b as usize));
                assert(next_live[prev_live.len() as int] == Some(b as usize));
            } else {
                let c = choose|c: int| 0 <= c < prev_live.len() && prev_live[c] == Some(b as usize);
                assert(next_live[c] == prev_live[c]);
            }
        };
    }

    #[verifier::rlimit(30)]
    fn alloc_move_live(&mut self, r: usize, g2: usize) -> (new_live: Vec<Option<usize>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (g2 as int) < old(self).caps@.len(),
            (old(self).used@[g2 as int] as nat) + count_ow_from(old(self).decls@, 0) <= old(self).caps@[g2 as int] as nat,
            (old(self).free_count as nat) >= count_ow_from(old(self).decls@, 0),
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
            (final(self).used@[g2 as int] as nat) == (old(self).used@[g2 as int] as nat) + count_ow_from(old(self).decls@, 0),
            (final(self).free_count as nat) + count_ow_from(old(self).decls@, 0) == old(self).free_count as nat,
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            Self::spec_move_live_frame(*old(self), *final(self), new_live@),
            new_live@.len() == final(self).decls@.len(),
            forall|c: int| 0 <= c < final(self).decls@.len() ==> {
                if final(self).decls@[c].kind == Kind::Overwrite {
                    match #[trigger] new_live@[c] {
                        Some(b) => {
                            &&& (b as int) < final(self).blocks@.len()
                            &&& old(self).blocks@[b as int].state == BlockState::Free
                            &&& final(self).blocks@[b as int].state == BlockState::Private
                            &&& final(self).blocks@[b as int].group == Some(g2)
                            &&& final(self).blocks@[b as int].key.is_none()
                            &&& final(self).blocks@[b as int].val@ == old(self).blocks@[old(self).reqs@[r as int].live@[c].unwrap() as int].val@
                            &&& forall|r2: int| 0 <= r2 < final(self).reqs@.len() ==> !final(self).spec_holds(r2, b as int)
                        }
                        None => false,
                    }
                } else {
                    new_live@[c].is_none()
                }
            },
            forall|c1: int, c2: int|
                0 <= c1 < final(self).decls@.len() && 0 <= c2 < final(self).decls@.len() && c1 != c2 ==>
                (new_live@[c1].is_some() ==> new_live@[c1] != new_live@[c2]),
    {
        let nc = self.decls.len();
        let ghost pre_blocks = self.blocks@;
        let ghost total_ow = count_ow_from(self.decls@, 0);
        let mut new_live: Vec<Option<usize>> = Vec::new();
        let mut c: usize = 0;
        proof {
            assert(Self::spec_move_live_frame(*old(self), *self, new_live@)) by {
                reveal(Contexts::spec_move_live_frame);
            };
        }
        while c < nc
            invariant
                self.wf(),
                old(self).wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                (g2 as int) < self.caps@.len(),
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
                total_ow == count_ow_from(self.decls@, 0),
                (self.used@[g2 as int] as nat) + count_ow_from(self.decls@, c as int)
                    == (old(self).used@[g2 as int] as nat) + total_ow,
                (self.free_count as nat) + total_ow
                    == (old(self).free_count as nat) + count_ow_from(self.decls@, c as int),
                (old(self).used@[g2 as int] as nat) + total_ow <= self.caps@[g2 as int] as nat,
                (old(self).free_count as nat) >= total_ow,
                forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].state != BlockState::Free ==>
                    self.blocks@[b] == pre_blocks[b],
                Self::spec_move_live_frame(*old(self), *self, new_live@),
                new_live@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> {
                    if self.decls@[cc].kind == Kind::Overwrite {
                        match #[trigger] new_live@[cc] {
                            Some(b) => {
                                &&& (b as int) < self.blocks@.len()
                                &&& pre_blocks[b as int].state == BlockState::Free
                                &&& self.blocks@[b as int].state == BlockState::Private
                                &&& self.blocks@[b as int].group == Some(g2)
                                &&& self.blocks@[b as int].key.is_none()
                                &&& self.blocks@[b as int].val@ == pre_blocks[self.reqs@[r as int].live@[cc].unwrap() as int].val@
                                &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, b as int)
                            }
                            None => false,
                        }
                    } else {
                        new_live@[cc].is_none()
                    }
                },
                forall|c1: int, c2: int|
                    0 <= c1 < c as int && 0 <= c2 < c as int && c1 != c2 ==>
                    (new_live@[c1].is_some() ==> new_live@[c1] != new_live@[c2]),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Overwrite) {
                let old_lb = match self.reqs[r].live[c] {
                    Some(lb) => lb,
                    None => {
                        proof { assert(false); }
                        0
                    }
                };
                let ghost pre = *self;
                let ghost lval = self.blocks@[old_lb as int].val@;
                let b = self.alloc_private_block(g2, Ghost(lval));
                proof {
                    assert(pre_blocks[b as int].state == BlockState::Free) by {
                        if pre_blocks[b as int].state != BlockState::Free {
                            assert(pre.blocks@[b as int] == pre_blocks[b as int]);
                        }
                    };
                    assert(pre_blocks[old_lb as int].state != BlockState::Free);
                    assert(pre.blocks@[old_lb as int] == pre_blocks[old_lb as int]);
                    assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, b as int) by {
                        assert(!pre.spec_holds(r2, b as int));
                        assert(self.spec_holds(r2, b as int) == pre.spec_holds(r2, b as int));
                    };
                    assert forall|cc: int| 0 <= cc < c as int implies {
                        if self.decls@[cc].kind == Kind::Overwrite {
                            match #[trigger] new_live@[cc] {
                                Some(b2) => {
                                    &&& b2 != b
                                    &&& (b2 as int) < self.blocks@.len()
                                    &&& pre_blocks[b2 as int].state == BlockState::Free
                                    &&& self.blocks@[b2 as int].state == BlockState::Private
                                    &&& self.blocks@[b2 as int].group == Some(g2)
                                    &&& self.blocks@[b2 as int].key.is_none()
                                    &&& self.blocks@[b2 as int].val@ == pre_blocks[self.reqs@[r as int].live@[cc].unwrap() as int].val@
                                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, b2 as int)
                                }
                                None => false,
                            }
                        } else {
                            new_live@[cc].is_none()
                        }
                    } by {
                        if self.decls@[cc].kind == Kind::Overwrite {
                            let b2 = new_live@[cc].unwrap();
                            assert(pre.blocks@[b2 as int].state == BlockState::Private);
                            assert(b2 != b);
                            assert(self.blocks@[b2 as int] == pre.blocks@[b2 as int]);
                            assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, b2 as int) by {
                                assert(!pre.spec_holds(r2, b2 as int));
                                assert(self.spec_holds(r2, b2 as int) == pre.spec_holds(r2, b2 as int));
                            };
                        }
                    };
                    Self::lemma_move_live_frame_push(*old(self), pre, *self, new_live@, Some(b));
                }
                new_live.push(Some(b));
            } else {
                proof {
                    Self::lemma_move_live_frame_push(*old(self), *self, *self, new_live@, None);
                }
                new_live.push(None);
            }
            c = c + 1;
        }
        new_live
    }

    #[verifier::opaque]
    spec fn spec_move_tab_row_frame(old_m: Contexts, new_m: Contexts, row: Seq<Option<usize>>) -> bool {
        &&& new_m.blocks@.len() == old_m.blocks@.len()
        &&& forall|b: int| 0 <= b < old_m.blocks@.len() && (#[trigger] new_m.blocks@[b]) != old_m.blocks@[b] ==> {
            &&& old_m.blocks@[b].state == BlockState::Free
            &&& new_m.blocks@[b].state == BlockState::Private
            &&& exists|k: int| 0 <= k < row.len() && row[k] == Some(b as usize)
        }
    }

    proof fn lemma_move_tab_row_frame_push(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        prev_row: Seq<Option<usize>>,
        entry: Option<usize>,
        allocated: bool,
    )
        requires
            pre.blocks@.len() == init.blocks@.len(),
            cur.blocks@.len() == init.blocks@.len(),
            Self::spec_move_tab_row_frame(init, pre, prev_row),
            if allocated {
                match entry {
                    Some(b) => {
                        &&& (b as int) < init.blocks@.len()
                        &&& init.blocks@[b as int].state == BlockState::Free
                        &&& cur.blocks@[b as int].state == BlockState::Private
                        &&& forall|j: int| 0 <= j < init.blocks@.len() && j != b as int ==> cur.blocks@[j] == pre.blocks@[j]
                    }
                    None => false,
                }
            } else {
                cur.blocks@ == pre.blocks@
            },
        ensures
            Self::spec_move_tab_row_frame(init, cur, prev_row.push(entry)),
    {
        reveal(Contexts::spec_move_tab_row_frame);
        let next_row = prev_row.push(entry);
        assert forall|b: int| 0 <= b < init.blocks@.len() && (#[trigger] cur.blocks@[b]) != init.blocks@[b] implies {
            &&& init.blocks@[b].state == BlockState::Free
            &&& cur.blocks@[b].state == BlockState::Private
            &&& exists|k: int| 0 <= k < next_row.len() && next_row[k] == Some(b as usize)
        } by {
            if cur.blocks@[b] != pre.blocks@[b] {
                assert(allocated);
                assert(entry == Some(b as usize));
                assert(next_row[prev_row.len() as int] == Some(b as usize));
            } else {
                let k = choose|k: int| 0 <= k < prev_row.len() && prev_row[k] == Some(b as usize);
                assert(next_row[k] == prev_row[k]);
            }
        };
    }

    #[verifier::rlimit(40)]
    fn alloc_move_tab_row(&mut self, r: usize, c: usize, g2: usize) -> (row: Vec<Option<usize>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (c as int) < old(self).decls@.len(),
            (g2 as int) < old(self).caps@.len(),
            (old(self).used@[g2 as int] as nat)
                + Self::count_move_priv_row(old(self).reqs@[r as int].tab@[c as int]@, old(self).blocks@, 0)
                <= old(self).caps@[g2 as int] as nat,
            (old(self).free_count as nat)
                >= Self::count_move_priv_row(old(self).reqs@[r as int].tab@[c as int]@, old(self).blocks@, 0),
            forall|k: int| 0 <= k < old(self).num_indices as int ==>
                match #[trigger] old(self).reqs@[r as int].tab@[c as int]@[k] {
                    Some(b) => old(self).blocks@[b as int].state == BlockState::Shared ==>
                        old(self).has_shared_key(g2, old(self).blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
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
            (final(self).used@[g2 as int] as nat)
                == (old(self).used@[g2 as int] as nat)
                    + Self::count_move_priv_row(old(self).reqs@[r as int].tab@[c as int]@, old(self).blocks@, 0),
            (final(self).free_count as nat)
                + Self::count_move_priv_row(old(self).reqs@[r as int].tab@[c as int]@, old(self).blocks@, 0)
                == old(self).free_count as nat,
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].state != BlockState::Free ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            Self::spec_move_tab_row_frame(*old(self), *final(self), row@),
            row@.len() == final(self).num_indices as int,
            forall|k: int| 0 <= k < final(self).num_indices as int ==>
                match (old(self).reqs@[r as int].tab@[c as int]@[k], #[trigger] row@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < final(self).blocks@.len()
                        &&& final(self).blocks@[nb as int].state == old(self).blocks@[ob as int].state
                        &&& final(self).blocks@[nb as int].group == Some(g2)
                        &&& final(self).blocks@[nb as int].val@ == old(self).blocks@[ob as int].val@
                        &&& (old(self).blocks@[ob as int].state == BlockState::Private ==> (
                            old(self).blocks@[nb as int].state == BlockState::Free
                            && final(self).blocks@[nb as int].key.is_none()
                            && forall|r2: int| 0 <= r2 < final(self).reqs@.len() ==> !final(self).spec_holds(r2, nb as int)
                        ))
                        &&& (old(self).blocks@[ob as int].state == BlockState::Shared ==> (
                            old(self).blocks@[ob as int].key.is_some()
                            && final(self).blocks@[nb as int].key.is_some()
                            && final(self).blocks@[nb as int].key.unwrap().spec_view()
                                == old(self).blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
            forall|k1: int, k2: int|
                0 <= k1 < final(self).num_indices as int && 0 <= k2 < final(self).num_indices as int && k1 != k2 ==>
                match (#[trigger] row@[k1], #[trigger] row@[k2]) {
                    (Some(b1), Some(b2)) =>
                        (final(self).blocks@[b1 as int].state == BlockState::Private ==> b1 != b2),
                    _ => true,
                },
    {
        let ni = self.num_indices;
        let ghost pre_blocks = self.blocks@;
        let ghost total_row = Self::count_move_priv_row(self.reqs@[r as int].tab@[c as int]@, pre_blocks, 0);
        let mut row: Vec<Option<usize>> = Vec::new();
        let mut k: usize = 0;
        proof {
            assert(Self::spec_move_tab_row_frame(*old(self), *self, row@)) by {
                reveal(Contexts::spec_move_tab_row_frame);
            };
        }
        while k < ni
            invariant
                self.wf(),
                old(self).wf(),
                0 <= k <= ni,
                ni == self.num_indices,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                (c as int) < self.decls@.len(),
                (g2 as int) < self.caps@.len(),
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
                total_row == Self::count_move_priv_row(self.reqs@[r as int].tab@[c as int]@, pre_blocks, 0),
                (self.used@[g2 as int] as nat)
                    + Self::count_move_priv_row(self.reqs@[r as int].tab@[c as int]@, pre_blocks, k as int)
                    == (old(self).used@[g2 as int] as nat) + total_row,
                (self.free_count as nat) + total_row
                    == (old(self).free_count as nat)
                        + Self::count_move_priv_row(self.reqs@[r as int].tab@[c as int]@, pre_blocks, k as int),
                (old(self).used@[g2 as int] as nat) + total_row <= self.caps@[g2 as int] as nat,
                (old(self).free_count as nat) >= total_row,
                forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].state != BlockState::Free ==>
                    self.blocks@[b] == pre_blocks[b],
                Self::spec_move_tab_row_frame(*old(self), *self, row@),
                forall|kk: int| 0 <= kk < ni as int ==>
                    match #[trigger] old(self).reqs@[r as int].tab@[c as int]@[kk] {
                        Some(b) => pre_blocks[b as int].state == BlockState::Shared ==>
                            self.has_shared_key(g2, pre_blocks[b as int].key.unwrap().spec_view()),
                        None => true,
                    },
                row@.len() == k as int,
                forall|kk: int| 0 <= kk < k as int ==>
                    match (old(self).reqs@[r as int].tab@[c as int]@[kk], #[trigger] row@[kk]) {
                        (None, None) => true,
                        (Some(ob), Some(nb)) => {
                            &&& (nb as int) < self.blocks@.len()
                            &&& self.blocks@[nb as int].state == pre_blocks[ob as int].state
                            &&& self.blocks@[nb as int].group == Some(g2)
                            &&& self.blocks@[nb as int].val@ == pre_blocks[ob as int].val@
                            &&& (pre_blocks[ob as int].state == BlockState::Private ==> (
                                pre_blocks[nb as int].state == BlockState::Free
                                && self.blocks@[nb as int].key.is_none()
                                && forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, nb as int)
                            ))
                            &&& (pre_blocks[ob as int].state == BlockState::Shared ==> (
                                pre_blocks[ob as int].key.is_some()
                                && self.blocks@[nb as int].key.is_some()
                                && self.blocks@[nb as int].key.unwrap().spec_view()
                                    == pre_blocks[ob as int].key.unwrap().spec_view()
                            ))
                        }
                        _ => false,
                    },
                forall|k1: int, k2: int|
                    0 <= k1 < k as int && 0 <= k2 < k as int && k1 != k2 ==>
                    match (#[trigger] row@[k1], #[trigger] row@[k2]) {
                        (Some(b1), Some(b2)) =>
                            (self.blocks@[b1 as int].state == BlockState::Private ==> b1 != b2),
                        _ => true,
                    },
            decreases ni - k,
        {
            if let Some(ob) = self.reqs[r].tab[c][k] {
                proof {
                    old(self).lemma_tab_entry_valid(r as int, c as int, k as int);
                    assert(pre_blocks[ob as int].state != BlockState::Free);
                    assert(self.blocks@[ob as int] == pre_blocks[ob as int]);
                }
                if matches!(self.blocks[ob].state, BlockState::Shared) {
                    let key_ref = match &self.blocks[ob].key {
                        Some(kr) => kr,
                        None => {
                            proof { assert(false); }
                            return row;
                        }
                    };
                    let nb = match self.lookup_shared(g2, key_ref) {
                        Some(b2) => b2,
                        None => {
                            proof { assert(false); }
                            0
                        }
                    };
                    proof {
                        assert(self.blocks@[nb as int].val@ =~= key_content(key_ref.spec_view(), self.block_size as nat));
                        assert(pre_blocks[ob as int].val@ =~= key_content(key_ref.spec_view(), self.block_size as nat));
                        assert(self.blocks@[nb as int].val@ == pre_blocks[ob as int].val@);
                        Self::lemma_move_tab_row_frame_push(*old(self), *self, *self, row@, Some(nb), false);
                    }
                    row.push(Some(nb));
                } else {
                    let ghost pre = *self;
                    let ghost oval = self.blocks@[ob as int].val@;
                    let nb = self.alloc_private_block(g2, Ghost(oval));
                    proof {
                        assert(pre_blocks[nb as int].state == BlockState::Free) by {
                            if pre_blocks[nb as int].state != BlockState::Free {
                                assert(pre.blocks@[nb as int] == pre_blocks[nb as int]);
                            }
                        };
                        assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, nb as int) by {
                            assert(!pre.spec_holds(r2, nb as int));
                            assert(self.spec_holds(r2, nb as int) == pre.spec_holds(r2, nb as int));
                        };
                        assert forall|kk: int| 0 <= kk < ni as int implies
                            match #[trigger] old(self).reqs@[r as int].tab@[c as int]@[kk] {
                                Some(b) => pre_blocks[b as int].state == BlockState::Shared ==>
                                    self.has_shared_key(g2, pre_blocks[b as int].key.unwrap().spec_view()),
                                None => true,
                            }
                        by {
                            if let Some(b) = old(self).reqs@[r as int].tab@[c as int]@[kk] {
                                if pre_blocks[b as int].state == BlockState::Shared {
                                    let kv = pre_blocks[b as int].key.unwrap().spec_view();
                                    let sb = choose|sb: int| 0 <= sb < pre.blocks@.len()
                                        && pre.blocks@[sb].state == BlockState::Shared
                                        && pre.blocks@[sb].group == Some(g2)
                                        && pre.blocks@[sb].key.is_some()
                                        && pre.blocks@[sb].key.unwrap().spec_view() == kv;
                                    assert(sb != nb as int);
                                    assert(self.blocks@[sb] == pre.blocks@[sb]);
                                    assert(self.has_shared_key(g2, kv));
                                }
                            }
                        };
                        assert forall|kk: int| 0 <= kk < k as int implies
                            match (old(self).reqs@[r as int].tab@[c as int]@[kk], #[trigger] row@[kk]) {
                                (None, None) => true,
                                (Some(ob2), Some(nb2)) => {
                                    &&& nb2 != nb
                                    &&& (nb2 as int) < self.blocks@.len()
                                    &&& self.blocks@[nb2 as int].state == pre_blocks[ob2 as int].state
                                    &&& self.blocks@[nb2 as int].group == Some(g2)
                                    &&& self.blocks@[nb2 as int].val@ == pre_blocks[ob2 as int].val@
                                    &&& (pre_blocks[ob2 as int].state == BlockState::Private ==> (
                                        pre_blocks[nb2 as int].state == BlockState::Free
                                        && self.blocks@[nb2 as int].key.is_none()
                                        && forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, nb2 as int)
                                    ))
                                    &&& (pre_blocks[ob2 as int].state == BlockState::Shared ==> (
                                        pre_blocks[ob2 as int].key.is_some()
                                        && self.blocks@[nb2 as int].key.is_some()
                                        && self.blocks@[nb2 as int].key.unwrap().spec_view()
                                            == pre_blocks[ob2 as int].key.unwrap().spec_view()
                                    ))
                                }
                                _ => false,
                            }
                        by {
                            if let (Some(ob2), Some(nb2)) = (old(self).reqs@[r as int].tab@[c as int]@[kk], row@[kk]) {
                                assert(pre.blocks@[nb2 as int].state != BlockState::Free);
                                assert(nb2 != nb);
                                assert(self.blocks@[nb2 as int] == pre.blocks@[nb2 as int]);
                                if pre_blocks[ob2 as int].state == BlockState::Private {
                                    assert forall|r2: int| 0 <= r2 < self.reqs@.len() implies !self.spec_holds(r2, nb2 as int) by {
                                        assert(!pre.spec_holds(r2, nb2 as int));
                                        assert(self.spec_holds(r2, nb2 as int) == pre.spec_holds(r2, nb2 as int));
                                    };
                                }
                            }
                        };
                        Self::lemma_move_tab_row_frame_push(*old(self), pre, *self, row@, Some(nb), true);
                    }
                    row.push(Some(nb));
                }
            } else {
                proof {
                    Self::lemma_move_tab_row_frame_push(*old(self), *self, *self, row@, None, false);
                }
                row.push(None);
            }
            k = k + 1;
        }
        row
    }

    proof fn lemma_alloc_move_tab_step(
        init_m: &Self,
        pre_m: &Self,
        post_m: &Self,
        r: int,
        c: int,
        g2: usize,
        new_tab: Seq<Vec<Option<usize>>>,
        row: Seq<Option<usize>>,
    )
        requires
            init_m.wf(),
            pre_m.wf(),
            post_m.wf(),
            0 <= r < init_m.reqs@.len(),
            init_m.reqs@[r].state == RequestState::Running,
            0 <= c < init_m.decls@.len(),
            pre_m.reqs@ == init_m.reqs@,
            post_m.reqs@ == init_m.reqs@,
            pre_m.decls@ == init_m.decls@,
            post_m.decls@ == init_m.decls@,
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
            forall|cc: int, kk: int| 0 <= cc < c && 0 <= kk < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[cc]@[kk], #[trigger] new_tab[cc]@[kk]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < pre_m.blocks@.len()
                        &&& pre_m.blocks@[nb as int].state == init_m.blocks@[ob as int].state
                        &&& pre_m.blocks@[nb as int].group == Some(g2)
                        &&& pre_m.blocks@[nb as int].val@ == init_m.blocks@[ob as int].val@
                        &&& (init_m.blocks@[ob as int].state == BlockState::Private ==> (
                            init_m.blocks@[nb as int].state == BlockState::Free
                            && pre_m.blocks@[nb as int].key.is_none()
                            && forall|r2: int| 0 <= r2 < pre_m.reqs@.len() ==> !pre_m.spec_holds(r2, nb as int)
                        ))
                        &&& (init_m.blocks@[ob as int].state == BlockState::Shared ==> (
                            init_m.blocks@[ob as int].key.is_some()
                            && pre_m.blocks@[nb as int].key.is_some()
                            && pre_m.blocks@[nb as int].key.unwrap().spec_view()
                                == init_m.blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
            forall|kk: int| 0 <= kk < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[c]@[kk], #[trigger] row[kk]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == pre_m.blocks@[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& post_m.blocks@[nb as int].val@ == pre_m.blocks@[ob as int].val@
                        &&& (pre_m.blocks@[ob as int].state == BlockState::Private ==> (
                            pre_m.blocks@[nb as int].state == BlockState::Free
                            && post_m.blocks@[nb as int].key.is_none()
                            && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                        ))
                        &&& (pre_m.blocks@[ob as int].state == BlockState::Shared ==> (
                            pre_m.blocks@[ob as int].key.is_some()
                            && post_m.blocks@[nb as int].key.is_some()
                            && post_m.blocks@[nb as int].key.unwrap().spec_view()
                                == pre_m.blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
        ensures
            forall|cc: int, kk: int| 0 <= cc < c && 0 <= kk < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[cc]@[kk], #[trigger] new_tab[cc]@[kk]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == init_m.blocks@[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& post_m.blocks@[nb as int].val@ == init_m.blocks@[ob as int].val@
                        &&& (init_m.blocks@[ob as int].state == BlockState::Private ==> (
                            init_m.blocks@[nb as int].state == BlockState::Free
                            && post_m.blocks@[nb as int].key.is_none()
                            && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                        ))
                        &&& (init_m.blocks@[ob as int].state == BlockState::Shared ==> (
                            init_m.blocks@[ob as int].key.is_some()
                            && post_m.blocks@[nb as int].key.is_some()
                            && post_m.blocks@[nb as int].key.unwrap().spec_view()
                                == init_m.blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
            forall|kk: int| 0 <= kk < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[c]@[kk], #[trigger] row[kk]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == init_m.blocks@[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& post_m.blocks@[nb as int].val@ == init_m.blocks@[ob as int].val@
                        &&& (init_m.blocks@[ob as int].state == BlockState::Private ==> (
                            init_m.blocks@[nb as int].state == BlockState::Free
                            && post_m.blocks@[nb as int].key.is_none()
                            && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                        ))
                        &&& (init_m.blocks@[ob as int].state == BlockState::Shared ==> (
                            init_m.blocks@[ob as int].key.is_some()
                            && post_m.blocks@[nb as int].key.is_some()
                            && post_m.blocks@[nb as int].key.unwrap().spec_view()
                                == init_m.blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
            forall|cc: int, k1: int, k2: int|
                0 <= cc < c && 0 <= k1 < init_m.num_indices as int && 0 <= k2 < init_m.num_indices as int ==>
                match (#[trigger] new_tab[cc]@[k1], #[trigger] row[k2]) {
                    (Some(b1), Some(b2)) =>
                        ((post_m.blocks@[b1 as int].state == BlockState::Private
                            || post_m.blocks@[b2 as int].state == BlockState::Private) ==> b1 != b2),
                    _ => true,
                },
    {
        let ni = init_m.num_indices as int;
        assert forall|cc: int, kk: int| 0 <= cc < c && 0 <= kk < ni implies
            match (init_m.reqs@[r].tab@[cc]@[kk], #[trigger] new_tab[cc]@[kk]) {
                (None, None) => true,
                (Some(ob), Some(nb)) => {
                    &&& (nb as int) < post_m.blocks@.len()
                    &&& post_m.blocks@[nb as int].state == init_m.blocks@[ob as int].state
                    &&& post_m.blocks@[nb as int].group == Some(g2)
                    &&& post_m.blocks@[nb as int].val@ == init_m.blocks@[ob as int].val@
                    &&& (init_m.blocks@[ob as int].state == BlockState::Private ==> (
                        init_m.blocks@[nb as int].state == BlockState::Free
                        && post_m.blocks@[nb as int].key.is_none()
                        && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                    ))
                    &&& (init_m.blocks@[ob as int].state == BlockState::Shared ==> (
                        init_m.blocks@[ob as int].key.is_some()
                        && post_m.blocks@[nb as int].key.is_some()
                        && post_m.blocks@[nb as int].key.unwrap().spec_view()
                            == init_m.blocks@[ob as int].key.unwrap().spec_view()
                    ))
                }
                _ => false,
            }
        by {
            if let (Some(ob), Some(nb)) = (init_m.reqs@[r].tab@[cc]@[kk], new_tab[cc]@[kk]) {
                init_m.lemma_tab_entry_valid(r, cc, kk);
                assert(init_m.blocks@[ob as int].state != BlockState::Free);
                assert(pre_m.blocks@[nb as int].state != BlockState::Free);
                assert(post_m.blocks@[nb as int] == pre_m.blocks@[nb as int]);
                if init_m.blocks@[ob as int].state == BlockState::Private {
                    assert forall|r2: int| 0 <= r2 < post_m.reqs@.len() implies !post_m.spec_holds(r2, nb as int) by {
                        assert(!pre_m.spec_holds(r2, nb as int));
                        assert(post_m.spec_holds(r2, nb as int) == pre_m.spec_holds(r2, nb as int));
                    };
                }
            }
        };
        assert forall|kk: int| 0 <= kk < ni implies
            match (init_m.reqs@[r].tab@[c]@[kk], #[trigger] row[kk]) {
                (None, None) => true,
                (Some(ob), Some(nb)) => {
                    &&& (nb as int) < post_m.blocks@.len()
                    &&& post_m.blocks@[nb as int].state == init_m.blocks@[ob as int].state
                    &&& post_m.blocks@[nb as int].group == Some(g2)
                    &&& post_m.blocks@[nb as int].val@ == init_m.blocks@[ob as int].val@
                    &&& (init_m.blocks@[ob as int].state == BlockState::Private ==> (
                        init_m.blocks@[nb as int].state == BlockState::Free
                        && post_m.blocks@[nb as int].key.is_none()
                        && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                    ))
                    &&& (init_m.blocks@[ob as int].state == BlockState::Shared ==> (
                        init_m.blocks@[ob as int].key.is_some()
                        && post_m.blocks@[nb as int].key.is_some()
                        && post_m.blocks@[nb as int].key.unwrap().spec_view()
                            == init_m.blocks@[ob as int].key.unwrap().spec_view()
                    ))
                }
                _ => false,
            }
        by {
            if let (Some(ob), Some(nb)) = (init_m.reqs@[r].tab@[c]@[kk], row[kk]) {
                init_m.lemma_tab_entry_valid(r, c, kk);
                assert(init_m.blocks@[ob as int].state != BlockState::Free);
                assert(pre_m.blocks@[ob as int] == init_m.blocks@[ob as int]);
                if init_m.blocks@[ob as int].state == BlockState::Private {
                    if init_m.blocks@[nb as int].state != BlockState::Free {
                        assert(pre_m.blocks@[nb as int] == init_m.blocks@[nb as int]);
                    }
                }
            }
        };
        assert forall|cc: int, k1: int, k2: int|
            0 <= cc < c && 0 <= k1 < ni && 0 <= k2 < ni
        implies match (#[trigger] new_tab[cc]@[k1], #[trigger] row[k2]) {
            (Some(b1), Some(b2)) =>
                ((post_m.blocks@[b1 as int].state == BlockState::Private
                    || post_m.blocks@[b2 as int].state == BlockState::Private) ==> b1 != b2),
            _ => true,
        } by {
            if let (Some(b1), Some(b2)) = (new_tab[cc]@[k1], row[k2]) {
                if post_m.blocks@[b2 as int].state == BlockState::Private {
                    assert(pre_m.blocks@[b2 as int].state == BlockState::Free);
                    assert(pre_m.blocks@[b1 as int].state != BlockState::Free);
                } else if post_m.blocks@[b1 as int].state == BlockState::Private {
                    assert(post_m.blocks@[b2 as int].state != BlockState::Private);
                }
            }
        };
    }

    proof fn lemma_move_tab_shared_preserved(
        old_m: &Self,
        pre: &Self,
        post: &Self,
        r: int,
        g2: usize,
    )
        requires
            old_m.wf(),
            pre.wf(),
            post.wf(),
            0 <= r < old_m.reqs@.len(),
            old_m.reqs@[r].state == RequestState::Running,
            (g2 as int) < old_m.caps@.len(),
            pre.decls@ == old_m.decls@,
            post.decls@ == old_m.decls@,
            pre.num_indices == old_m.num_indices,
            post.num_indices == old_m.num_indices,
            pre.blocks@.len() == old_m.blocks@.len(),
            post.blocks@.len() == old_m.blocks@.len(),
            forall|b: int| 0 <= b < pre.blocks@.len() && pre.blocks@[b].state != BlockState::Free ==>
                post.blocks@[b] == pre.blocks@[b],
            forall|cc: int, kk: int| 0 <= cc < old_m.decls@.len() && 0 <= kk < old_m.num_indices as int ==>
                match #[trigger] old_m.reqs@[r].tab@[cc]@[kk] {
                    Some(b) => old_m.blocks@[b as int].state == BlockState::Shared ==>
                        pre.has_shared_key(g2, old_m.blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
        ensures
            forall|cc: int, kk: int| 0 <= cc < old_m.decls@.len() && 0 <= kk < old_m.num_indices as int ==>
                match #[trigger] old_m.reqs@[r].tab@[cc]@[kk] {
                    Some(b) => old_m.blocks@[b as int].state == BlockState::Shared ==>
                        post.has_shared_key(g2, old_m.blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
    {
        assert forall|cc: int, kk: int| 0 <= cc < old_m.decls@.len() && 0 <= kk < old_m.num_indices as int implies
            match #[trigger] old_m.reqs@[r].tab@[cc]@[kk] {
                Some(b) => old_m.blocks@[b as int].state == BlockState::Shared ==>
                    post.has_shared_key(g2, old_m.blocks@[b as int].key.unwrap().spec_view()),
                None => true,
            }
        by {
            if let Some(b) = old_m.reqs@[r].tab@[cc]@[kk] {
                old_m.lemma_tab_entry_valid(r, cc, kk);
                if old_m.blocks@[b as int].state == BlockState::Shared {
                    let kv = old_m.blocks@[b as int].key.unwrap().spec_view();
                    let sb = choose|sb: int| 0 <= sb < pre.blocks@.len()
                        && pre.blocks@[sb].state == BlockState::Shared
                        && pre.blocks@[sb].group == Some(g2)
                        && pre.blocks@[sb].key.is_some()
                        && pre.blocks@[sb].key.unwrap().spec_view() == kv;
                    assert(post.blocks@[sb] == pre.blocks@[sb]);
                    assert(post.has_shared_key(g2, kv));
                }
            }
        };
    }

    proof fn lemma_move_tab_row_shared_ready(
        old_m: &Self,
        cur: &Self,
        r: int,
        c: int,
        g2: usize,
    )
        requires
            old_m.wf(),
            cur.wf(),
            0 <= r < old_m.reqs@.len(),
            old_m.reqs@[r].state == RequestState::Running,
            0 <= c < old_m.decls@.len(),
            (g2 as int) < old_m.caps@.len(),
            cur.reqs@ == old_m.reqs@,
            cur.decls@ == old_m.decls@,
            cur.num_indices == old_m.num_indices,
            cur.blocks@.len() == old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.blocks@[b].state != BlockState::Free ==>
                cur.blocks@[b] == old_m.blocks@[b],
            forall|cc: int, kk: int| 0 <= cc < old_m.decls@.len() && 0 <= kk < old_m.num_indices as int ==>
                match #[trigger] old_m.reqs@[r].tab@[cc]@[kk] {
                    Some(b) => old_m.blocks@[b as int].state == BlockState::Shared ==>
                        cur.has_shared_key(g2, old_m.blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
        ensures
            forall|kk: int| 0 <= kk < cur.num_indices as int ==>
                match #[trigger] cur.reqs@[r].tab@[c]@[kk] {
                    Some(b) => cur.blocks@[b as int].state == BlockState::Shared ==>
                        cur.has_shared_key(g2, cur.blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
    {
        assert forall|kk: int| 0 <= kk < cur.num_indices as int implies
            match #[trigger] cur.reqs@[r].tab@[c]@[kk] {
                Some(b) => cur.blocks@[b as int].state == BlockState::Shared ==>
                    cur.has_shared_key(g2, cur.blocks@[b as int].key.unwrap().spec_view()),
                None => true,
            }
        by {
            if let Some(b) = cur.reqs@[r].tab@[c]@[kk] {
                old_m.lemma_tab_entry_valid(r, c, kk);
                assert(cur.blocks@[b as int] == old_m.blocks@[b as int]);
            }
        };
    }

    #[verifier::opaque]
    spec fn spec_move_tab_frame(
        old_m: Contexts,
        new_m: Contexts,
        new_tab: Seq<Vec<Option<usize>>>,
    ) -> bool {
        &&& new_m.blocks@.len() == old_m.blocks@.len()
        &&& forall|b: int| 0 <= b < old_m.blocks@.len() && (#[trigger] new_m.blocks@[b]) != old_m.blocks@[b] ==> {
            &&& old_m.blocks@[b].state == BlockState::Free
            &&& new_m.blocks@[b].state == BlockState::Private
            &&& exists|c: int, k: int|
                0 <= c < new_tab.len() && 0 <= k < old_m.num_indices as int
                && new_tab[c]@[k] == Some(b as usize)
        }
    }

    proof fn lemma_move_tab_frame_push(
        init: Contexts,
        pre: Contexts,
        cur: Contexts,
        prev_tab: Seq<Vec<Option<usize>>>,
        row: Vec<Option<usize>>,
    )
        requires
            pre.blocks@.len() == init.blocks@.len(),
            cur.blocks@.len() == init.blocks@.len(),
            row@.len() == init.num_indices as int,
            forall|b: int| 0 <= b < init.blocks@.len() && init.blocks@[b].state != BlockState::Free ==>
                pre.blocks@[b] == init.blocks@[b],
            forall|b: int| 0 <= b < pre.blocks@.len() && pre.blocks@[b].state != BlockState::Free ==>
                cur.blocks@[b] == pre.blocks@[b],
            Self::spec_move_tab_frame(init, pre, prev_tab),
            Self::spec_move_tab_row_frame(pre, cur, row@),
        ensures
            Self::spec_move_tab_frame(init, cur, prev_tab.push(row)),
    {
        reveal(Contexts::spec_move_tab_frame);
        reveal(Contexts::spec_move_tab_row_frame);
        let next_tab = prev_tab.push(row);
        assert forall|b: int| 0 <= b < init.blocks@.len() && (#[trigger] cur.blocks@[b]) != init.blocks@[b] implies {
            &&& init.blocks@[b].state == BlockState::Free
            &&& cur.blocks@[b].state == BlockState::Private
            &&& exists|c: int, k: int|
                0 <= c < next_tab.len() && 0 <= k < init.num_indices as int
                && next_tab[c]@[k] == Some(b as usize)
        } by {
            if cur.blocks@[b] != pre.blocks@[b] {
                assert(pre.blocks@[b].state == BlockState::Free);
                if init.blocks@[b].state != BlockState::Free {
                    assert(pre.blocks@[b] == init.blocks@[b]);
                }
                let k = choose|k: int| 0 <= k < row@.len() && row@[k] == Some(b as usize);
                assert(next_tab[prev_tab.len() as int] == row);
                assert(next_tab[prev_tab.len() as int]@[k] == Some(b as usize));
            } else {
                assert(pre.blocks@[b] != init.blocks@[b]);
                let (c, k) = choose|c: int, k: int|
                    0 <= c < prev_tab.len() && 0 <= k < init.num_indices as int
                    && prev_tab[c]@[k] == Some(b as usize);
                assert(next_tab[c] == prev_tab[c]);
                assert(next_tab[c]@[k] == Some(b as usize));
            }
        };
    }

    #[verifier::rlimit(30)]
    fn alloc_move_tab(&mut self, r: usize, g2: usize) -> (new_tab: Vec<Vec<Option<usize>>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            (g2 as int) < old(self).caps@.len(),
            (old(self).used@[g2 as int] as nat)
                + Self::count_move_priv_tab(old(self).reqs@[r as int].tab@, old(self).blocks@, 0)
                <= old(self).caps@[g2 as int] as nat,
            (old(self).free_count as nat)
                >= Self::count_move_priv_tab(old(self).reqs@[r as int].tab@, old(self).blocks@, 0),
            forall|c: int, k: int| 0 <= c < old(self).decls@.len() && 0 <= k < old(self).num_indices as int ==>
                match #[trigger] old(self).reqs@[r as int].tab@[c]@[k] {
                    Some(b) => old(self).blocks@[b as int].state == BlockState::Shared ==>
                        old(self).has_shared_key(g2, old(self).blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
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
            Self::spec_move_tab_frame(*old(self), *final(self), new_tab@),
            new_tab@.len() == final(self).decls@.len(),
            forall|c: int| 0 <= c < final(self).decls@.len() ==> (#[trigger] new_tab@[c])@.len() == final(self).num_indices as int,
            forall|c: int, k: int| 0 <= c < final(self).decls@.len() && 0 <= k < final(self).num_indices as int ==>
                match (old(self).reqs@[r as int].tab@[c]@[k], #[trigger] new_tab@[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < final(self).blocks@.len()
                        &&& final(self).blocks@[nb as int].state == old(self).blocks@[ob as int].state
                        &&& final(self).blocks@[nb as int].group == Some(g2)
                        &&& final(self).blocks@[nb as int].val@ == old(self).blocks@[ob as int].val@
                        &&& (old(self).blocks@[ob as int].state == BlockState::Private ==> (
                            old(self).blocks@[nb as int].state == BlockState::Free
                            && final(self).blocks@[nb as int].key.is_none()
                            && forall|r2: int| 0 <= r2 < final(self).reqs@.len() ==> !final(self).spec_holds(r2, nb as int)
                        ))
                        &&& (old(self).blocks@[ob as int].state == BlockState::Shared ==> (
                            old(self).blocks@[ob as int].key.is_some()
                            && final(self).blocks@[nb as int].key.is_some()
                            && final(self).blocks@[nb as int].key.unwrap().spec_view()
                                == old(self).blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
            forall|c1: int, c2: int, k1: int, k2: int|
                0 <= c1 < final(self).decls@.len() && 0 <= c2 < final(self).decls@.len()
                && 0 <= k1 < final(self).num_indices as int && 0 <= k2 < final(self).num_indices as int
                && (c1 != c2 || k1 != k2) ==>
                match (#[trigger] new_tab@[c1]@[k1], #[trigger] new_tab@[c2]@[k2]) {
                    (Some(b1), Some(b2)) =>
                        (final(self).blocks@[b1 as int].state == BlockState::Private ==> b1 != b2),
                    _ => true,
                },
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let ghost pre_blocks = self.blocks@;
        let mut new_tab: Vec<Vec<Option<usize>>> = Vec::new();
        let mut c: usize = 0;
        proof {
            assert(Self::spec_move_tab_frame(*old(self), *self, new_tab@)) by {
                reveal(Contexts::spec_move_tab_frame);
            };
        }
        while c < nc
            invariant
                self.wf(),
                old(self).wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Running,
                (g2 as int) < self.caps@.len(),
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
                (self.used@[g2 as int] as nat)
                    + Self::count_move_priv_tab(self.reqs@[r as int].tab@, pre_blocks, c as int)
                    <= self.caps@[g2 as int] as nat,
                (self.free_count as nat)
                    >= Self::count_move_priv_tab(self.reqs@[r as int].tab@, pre_blocks, c as int),
                forall|b: int| 0 <= b < pre_blocks.len() && pre_blocks[b].state != BlockState::Free ==>
                    self.blocks@[b] == pre_blocks[b],
                Self::spec_move_tab_frame(*old(self), *self, new_tab@),
                forall|cc: int, kk: int| 0 <= cc < nc as int && 0 <= kk < ni as int ==>
                    match #[trigger] old(self).reqs@[r as int].tab@[cc]@[kk] {
                        Some(b) => pre_blocks[b as int].state == BlockState::Shared ==>
                            self.has_shared_key(g2, pre_blocks[b as int].key.unwrap().spec_view()),
                        None => true,
                    },
                new_tab@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> (#[trigger] new_tab@[cc])@.len() == ni as int,
                forall|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int ==>
                    match (old(self).reqs@[r as int].tab@[cc]@[kk], #[trigger] new_tab@[cc]@[kk]) {
                        (None, None) => true,
                        (Some(ob), Some(nb)) => {
                            &&& (nb as int) < self.blocks@.len()
                            &&& self.blocks@[nb as int].state == pre_blocks[ob as int].state
                            &&& self.blocks@[nb as int].group == Some(g2)
                            &&& self.blocks@[nb as int].val@ == pre_blocks[ob as int].val@
                            &&& (pre_blocks[ob as int].state == BlockState::Private ==> (
                                pre_blocks[nb as int].state == BlockState::Free
                                && self.blocks@[nb as int].key.is_none()
                                && forall|r2: int| 0 <= r2 < self.reqs@.len() ==> !self.spec_holds(r2, nb as int)
                            ))
                            &&& (pre_blocks[ob as int].state == BlockState::Shared ==> (
                                pre_blocks[ob as int].key.is_some()
                                && self.blocks@[nb as int].key.is_some()
                                && self.blocks@[nb as int].key.unwrap().spec_view()
                                    == pre_blocks[ob as int].key.unwrap().spec_view()
                            ))
                        }
                        _ => false,
                    },
                forall|c1: int, c2: int, k1: int, k2: int|
                    0 <= c1 < c as int && 0 <= c2 < c as int
                    && 0 <= k1 < ni as int && 0 <= k2 < ni as int
                    && (c1 != c2 || k1 != k2) ==>
                    match (#[trigger] new_tab@[c1]@[k1], #[trigger] new_tab@[c2]@[k2]) {
                        (Some(b1), Some(b2)) =>
                            (self.blocks@[b1 as int].state == BlockState::Private ==> b1 != b2),
                        _ => true,
                    },
            decreases nc - c,
        {
            let ghost pre = *self;
            proof {
                old(self).lemma_tab_all_entries_valid(r as int);
                Self::lemma_count_move_priv_same_nonfree(
                    self.reqs@[r as int].tab@[c as int]@,
                    pre_blocks,
                    self.blocks@,
                    0,
                );
                Self::lemma_move_tab_row_shared_ready(old(self), self, r as int, c as int, g2);
            }
            let row = self.alloc_move_tab_row(r, c, g2);
            proof {
                Self::lemma_alloc_move_tab_step(old(self), &pre, self, r as int, c as int, g2, new_tab@, row@);
                Self::lemma_move_tab_shared_preserved(old(self), &pre, self, r as int, g2);
                Self::lemma_move_tab_frame_push(*old(self), pre, *self, new_tab@, row);
            }
            new_tab.push(row);
            c = c + 1;
        }
        new_tab
    }

    proof fn lemma_move_running_req_inv(old_m: &Self, new_m: &Self, r: int, g2: usize)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            (g2 as int) < new_m.caps@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.caps@ == old_m.caps@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.max_bound == old_m.max_bound,
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            old_m.reqs@[r].steps@.len() == 0,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].group == g2,
            new_m.reqs@[r].steps@.len() == 0,
            new_m.reqs@[r].tab@.len() == new_m.decls@.len(),
            forall|c: int| 0 <= c < new_m.decls@.len() ==> (#[trigger] new_m.reqs@[r].tab@[c])@.len() == new_m.num_indices as int,
            new_m.reqs@[r].live@.len() == new_m.decls@.len(),
            forall|c: int| 0 <= c < new_m.decls@.len() ==> {
                if new_m.decls@[c].kind == Kind::Overwrite {
                    match #[trigger] new_m.reqs@[r].live@[c] {
                        Some(b) => (b as int) < new_m.blocks@.len()
                            && new_m.blocks@[b as int].state == BlockState::Private
                            && new_m.blocks@[b as int].group == Some(g2),
                        None => false,
                    }
                } else {
                    new_m.reqs@[r].live@[c].is_none()
                }
            },
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                match (old_m.reqs@[r].tab@[c]@[k], #[trigger] new_m.reqs@[r].tab@[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => (nb as int) < new_m.blocks@.len()
                        && new_m.blocks@[nb as int].state == old_m.blocks@[ob as int].state
                        && new_m.blocks@[nb as int].group == Some(g2),
                    _ => false,
                },
        ensures
            new_m.req_inv(),
    {
        assert(spec_upper(new_m.reqs@[r]) == spec_upper(old_m.reqs@[r]));
    }

    proof fn lemma_move_running_step_inv(old_m: &Self, new_m: &Self, r: int)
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
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            old_m.reqs@[r].steps@.len() == 0,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].steps@.len() == 0,
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                match (old_m.reqs@[r].tab@[c]@[k], #[trigger] new_m.reqs@[r].tab@[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => (nb as int) < new_m.blocks@.len()
                        && new_m.blocks@[nb as int].state == old_m.blocks@[ob as int].state,
                    _ => false,
                },
        ensures
            new_m.step_inv(),
    {
        reveal(Contexts::step_inv);
        assert(spec_upper(new_m.reqs@[r]) == spec_upper(old_m.reqs@[r]));
    }

    proof fn lemma_move_running_content_inv(old_m: &Self, new_m: &Self, r: int)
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
            new_m.max_in_flight == old_m.max_in_flight,
            new_m.num_indices == old_m.num_indices,
            old_m.reqs@[r].state == RequestState::Running,
            old_m.reqs@[r].steps@.len() == 0,
            new_m.reqs@[r].state == RequestState::Running,
            new_m.reqs@[r].n == old_m.reqs@[r].n,
            new_m.reqs@[r].rec@ == old_m.reqs@[r].rec@,
            new_m.reqs@[r].steps@.len() == 0,
            forall|c: int| 0 <= c < new_m.decls@.len() && new_m.decls@[c].kind == Kind::Overwrite ==>
                match #[trigger] new_m.reqs@[r].live@[c] {
                    Some(b) => (b as int) < new_m.blocks@.len()
                        && new_m.blocks@[b as int].val@ == old_m.blocks@[old_m.reqs@[r].live@[c].unwrap() as int].val@,
                    None => false,
                },
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                match (old_m.reqs@[r].tab@[c]@[k], #[trigger] new_m.reqs@[r].tab@[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => (nb as int) < new_m.blocks@.len()
                        && new_m.blocks@[nb as int].val@ == old_m.blocks@[ob as int].val@,
                    _ => false,
                },
        ensures
            new_m.content_inv(),
    {
        reveal(Contexts::content_inv);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        assert(spec_dev_n(new_m.reqs@[r]) == new_m.reqs@[r].n as int);
        assert(spec_dev_n(old_m.reqs@[r]) == old_m.reqs@[r].n as int);
        assert(spec_dev_rec(new_m.reqs@[r]) == new_m.reqs@[r].rec@);
        assert(spec_dev_rec(old_m.reqs@[r]) == old_m.reqs@[r].rec@);
        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < new_m.reqs@[r].n as int
        implies match #[trigger] new_m.reqs@[r].tab@[c]@[block_of(i, bs)] {
            Some(nb) => new_m.blocks@[nb as int].val@[slot_of(i, bs)]
                == Some(pos_content(new_m.ver as nat, c as nat, new_m.decls@[c].by_content, new_m.reqs@[r].rec@, i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            if let Some(nb) = new_m.reqs@[r].tab@[c]@[k] {
                let ob = old_m.reqs@[r].tab@[c]@[k].unwrap();
                assert(new_m.blocks@[nb as int].val@ == old_m.blocks@[ob as int].val@);
            }
        };
    }

    proof fn lemma_move_running_retained_inv(old_m: &Self, new_m: &Self, r: int)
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
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                (#[trigger] new_m.reqs@[r].tab@[c]@[k]).is_some() == old_m.reqs@[r].tab@[c]@[k].is_some(),
        ensures
            new_m.retained_inv(),
    {
        reveal(Contexts::retained_inv);
        let bs = new_m.block_size as int;
        let ni = new_m.num_indices as int;
        assert forall|c: int, i: int|
            0 <= c < new_m.decls@.len()
            && new_m.decls@[c].kind == Kind::Append
            && 0 <= i < new_m.reqs@[r].n as int
            && reads_pos(new_m.decls@[c].window as nat, new_m.reqs@[r].n as nat, i as nat)
        implies (#[trigger] new_m.reqs@[r].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, new_m.max_len as int, ni);
            let k = block_of(i, bs);
            assert(old_m.reqs@[r].tab@[c]@[k].is_some());
        };
    }

    proof fn lemma_move_running_priv_unique(
        old_m: &Self,
        new_m: &Self,
        r: int,
        pre_live_blocks: Seq<Block>,
        pre_tab_blocks: Seq<Block>,
    )
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= r < old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r ==> new_m.reqs@[r2] == old_m.reqs@[r2],
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            pre_live_blocks.len() == old_m.blocks@.len(),
            pre_tab_blocks.len() == old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.reqs@[r].state == RequestState::Running && old_m.spec_holds(r, b) ==>
                pre_live_blocks[b].state != BlockState::Free,
            forall|b: int| 0 <= b < pre_live_blocks.len() && pre_live_blocks[b].state != BlockState::Free ==>
                pre_tab_blocks[b] == pre_live_blocks[b],
            forall|b: int| 0 <= b < pre_tab_blocks.len() && pre_tab_blocks[b].state != BlockState::Free ==>
                old_m.blocks@[b] == pre_tab_blocks[b],
            forall|c: int| 0 <= c < new_m.decls@.len() ==> match #[trigger] new_m.reqs@[r].live@[c] {
                Some(b) => (b as int) < new_m.blocks@.len()
                    && pre_live_blocks[b as int].state == BlockState::Free
                    && pre_tab_blocks[b as int].state == BlockState::Private
                    && new_m.blocks@[b as int].state == BlockState::Private
                    && forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, b as int),
                None => true,
            },
            forall|c1: int, c2: int|
                0 <= c1 < new_m.decls@.len() && 0 <= c2 < new_m.decls@.len() && c1 != c2 ==>
                (new_m.reqs@[r].live@[c1].is_some() ==> new_m.reqs@[r].live@[c1] != new_m.reqs@[r].live@[c2]),
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                match #[trigger] new_m.reqs@[r].tab@[c]@[k] {
                    Some(b) => (b as int) < new_m.blocks@.len()
                        && (new_m.blocks@[b as int].state == BlockState::Private ==> (
                            pre_tab_blocks[b as int].state == BlockState::Free
                            && forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, b as int)
                        )),
                    None => true,
                },
            forall|c1: int, c2: int, k1: int, k2: int|
                0 <= c1 < new_m.decls@.len() && 0 <= c2 < new_m.decls@.len()
                && 0 <= k1 < new_m.num_indices as int && 0 <= k2 < new_m.num_indices as int
                && (c1 != c2 || k1 != k2) ==>
                match (#[trigger] new_m.reqs@[r].tab@[c1]@[k1], #[trigger] new_m.reqs@[r].tab@[c2]@[k2]) {
                    (Some(b1), Some(b2)) =>
                        (new_m.blocks@[b1 as int].state == BlockState::Private ==> b1 != b2),
                    _ => true,
                },
            old_m.reqs@[r].state == RequestState::Running,
        ensures
            new_m.priv_unique(),
            forall|r2: int, b: int| 0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len() ==>
                new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b),
            forall|b: int| 0 <= b < new_m.blocks@.len()
                && new_m.blocks@[b].state == BlockState::Private
                && old_m.spec_holds(r, b) ==> !new_m.spec_holds(r, b),
    {
        reveal(Contexts::priv_unique);
        let nc = new_m.decls@.len();
        let ni = new_m.num_indices as int;
        assert forall|r2: int, b: int| 0 <= r2 < new_m.reqs@.len() && r2 != r && 0 <= b < new_m.blocks@.len()
            implies new_m.spec_holds(r2, b) == old_m.spec_holds(r2, b)
        by {};
        assert forall|b: int| 0 <= b < new_m.blocks@.len()
            && new_m.blocks@[b].state == BlockState::Private
            && new_m.spec_holds(r, b)
        implies forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, b) by {
            if new_m.spec_holds_live(r, b) {
                let c = choose|c: int| 0 <= c < nc && new_m.reqs@[r].live@[c] == Some(b as usize);
                assert(forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, b));
            } else {
                let (c, k) = choose|c: int, k: int| 0 <= c < nc && 0 <= k < ni && new_m.reqs@[r].tab@[c]@[k] == Some(b as usize);
                assert(forall|r2: int| 0 <= r2 < old_m.reqs@.len() ==> !old_m.spec_holds(r2, b));
            }
        };
        assert forall|c1: int, c2: int, k: int|
            0 <= c1 < nc && new_m.decls@[c1].kind == Kind::Overwrite
            && 0 <= c2 < nc && 0 <= k < ni
            && new_m.reqs@[r].live@[c1].is_some()
        implies new_m.reqs@[r].live@[c1] != new_m.reqs@[r].tab@[c2]@[k] by {
            let lb = new_m.reqs@[r].live@[c1].unwrap();
            if let Some(tb) = new_m.reqs@[r].tab@[c2]@[k] {
                if lb == tb {
                    assert(new_m.blocks@[tb as int].state == BlockState::Private);
                    assert(pre_tab_blocks[tb as int].state == BlockState::Free);
                    assert(pre_tab_blocks[lb as int].state == BlockState::Private);
                }
            }
        };
    }

    proof fn lemma_move_waiting_proves_spec(pre: Contexts, post: Contexts, r: usize, g2: usize)
        requires
            spec_same_config(pre, post),
            post.ver == pre.ver,
            post.ever == pre.ever,
            spec_counters_match(post),
            (r as int) < pre.reqs@.len(),
            post.reqs@.len() == pre.reqs@.len(),
            (g2 as int) < pre.caps@.len(),
            g2 != pre.reqs@[r as int].group,
            pre.reqs@[r as int].state == RequestState::Waiting,
            pre.reqs@[r as int].steps@.len() == 0,
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==> post.reqs@[rr] == pre.reqs@[rr],
            post.reqs@[r as int].group == g2,
            post.reqs@[r as int].state == RequestState::Waiting,
            post.reqs@[r as int].rec@ == pre.reqs@[r as int].rec@,
            post.reqs@[r as int].n == pre.reqs@[r as int].n,
            post.reqs@[r as int].steps@.len() == 0,
            spec_req_empty_cells(post.reqs@[r as int], pre.decls@.len() as int, pre.num_indices as int),
            post.blocks@ == pre.blocks@,
        ensures
            spec_move(pre, post, r, g2),
    {
        reveal(spec_move);
        assert(pre.spec_reqs() == pre.reqs@);
        assert(post.spec_reqs() == post.reqs@);
        assert(pre.spec_blocks() == pre.blocks@);
        assert(post.spec_blocks() == post.blocks@);
    }

    fn move_group_waiting(&mut self, r: usize, g2: usize)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            (g2 as int) < old(self).caps@.len(),
            g2 != old(self).reqs@[r as int].group,
            old(self).reqs@[r as int].state == RequestState::Waiting,
            old(self).reqs@[r as int].steps@.len() == 0,
        ensures
            final(self).wf(),
            spec_move(*old(self), *final(self), r, g2),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].group == g2,
            final(self).reqs@[r as int].state == RequestState::Waiting,
            final(self).reqs@[r as int].n == old(self).reqs@[r as int].n,
            forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                final(self).reqs@[r2] == old(self).reqs@[r2],
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let rec_copy = clone_tokens(&self.reqs[r].rec);
        let tab = Self::empty_tab(nc, ni);
        let live = Self::empty_live(nc);
        let ghost pre = *self;
        self.reqs.set(r, Request {
            state: RequestState::Waiting,
            rec: rec_copy,
            n: 0,
            group: g2,
            tab,
            live,
            steps: Vec::new(),
        });
        proof {
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            assert(self.step_inv()) by { reveal(Contexts::step_inv); };
            assert(self.content_inv()) by { reveal(Contexts::content_inv); };
            assert(self.reqs@[r as int].live@ =~= pre.reqs@[r as int].live@);
            Self::lemma_same_holds_preserves_retained_priv(&pre, self);
            assert(spec_counters_match(*self));
            Self::lemma_move_waiting_proves_spec(pre, *self, r, g2);
        }
    }

    #[verifier::opaque]
    spec fn spec_move_prepare_frame(
        old_m: Contexts,
        new_m: Contexts,
        r: int,
        g2: usize,
        new_live: Seq<Option<usize>>,
        new_tab: Seq<Vec<Option<usize>>>,
    ) -> bool {
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let nb = old_m.blocks@.len() as int;
        let bs = old_m.block_size as int;
        &&& new_m.blocks@.len() == nb
        &&& new_live.len() == nc
        &&& new_tab.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] new_tab[c])@.len() == ni
        &&& forall|b: int| 0 <= b < nb && old_m.blocks@[b].state != BlockState::Free ==>
            new_m.blocks@[b] == old_m.blocks@[b]
        &&& forall|c: int| 0 <= c < nc ==> {
            let nl = #[trigger] new_live[c];
            if old_m.decls@[c].kind == Kind::Overwrite {
                match (old_m.reqs@[r].live@[c], nl) {
                    (Some(olb), Some(nlb)) => {
                        &&& (nlb as int) < nb
                        &&& old_m.blocks@[nlb as int].state == BlockState::Free
                        &&& new_m.blocks@[nlb as int].state == BlockState::Private
                        &&& new_m.blocks@[nlb as int].group == Some(g2)
                        &&& new_m.blocks@[nlb as int].key.is_none()
                        &&& new_m.blocks@[nlb as int].val@ == old_m.blocks@[olb as int].val@
                    }
                    _ => false,
                }
            } else {
                nl.is_none()
            }
        }
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
            match (old_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb_id)) => {
                    let old_blk = old_m.blocks@[ob as int];
                    let new_blk = new_m.blocks@[nb_id as int];
                    &&& (nb_id as int) < nb
                    &&& new_blk.state == old_blk.state
                    &&& new_blk.group == Some(g2)
                    &&& new_blk.val@ == old_blk.val@
                    &&& if old_blk.state == BlockState::Private {
                        &&& old_m.blocks@[nb_id as int].state == BlockState::Free
                        &&& new_blk.key.is_none()
                    } else {
                        &&& old_blk.state == BlockState::Shared
                        &&& old_blk.key.is_some()
                        &&& new_blk.key.is_some()
                        &&& new_blk.key.unwrap().spec_view() == old_blk.key.unwrap().spec_view()
                    }
                }
                _ => false,
            }
        }
        &&& forall|b: int| 0 <= b < nb && old_m.blocks@[b].state == BlockState::Free ==> {
            let ob = old_m.blocks@[b];
            let pb = #[trigger] new_m.blocks@[b];
            if pb.state == BlockState::Free {
                pb == ob
            } else if pb.state == BlockState::Private {
                &&& pb.group == Some(g2)
                &&& pb.key.is_none()
                &&& pb.val@.len() == bs
                &&& ((exists|c: int| 0 <= c < nc && new_live[c] == Some(b as usize))
                    || (exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && new_tab[c]@[k] == Some(b as usize)))
            } else {
                exists|c: int, k: int, src: usize|
                    0 <= c < nc && 0 <= k < ni
                    && old_m.reqs@[r].tab@[c]@[k] == Some(src)
                    && (src as int) < nb
                    && old_m.blocks@[src as int].state == BlockState::Shared
                    && old_m.blocks@[src as int].key.is_some()
                    && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                    && pb.state == BlockState::Shared
                    && pb.group == Some(g2)
                    && pb.key.is_some()
                    && pb.key.unwrap().spec_view() == old_m.blocks@[src as int].key.unwrap().spec_view()
                    && pb.val@ == old_m.blocks@[src as int].val@
            }
        }
    }

    proof fn lemma_move_prepare_frame_pack_blocks(
        init_m: &Self,
        pre_live_m: &Self,
        pre_tab_m: &Self,
        post_m: &Self,
        r: int,
        g2: usize,
        new_live: Seq<Option<usize>>,
        new_tab: Seq<Vec<Option<usize>>>,
    )
        requires
            0 <= r < init_m.reqs@.len(),
            init_m.blocks@.len() <= usize::MAX,
            init_m.reqs@[r].tab@.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==>
                (#[trigger] init_m.reqs@[r].tab@[c])@.len() == init_m.num_indices as int,
            forall|c: int, k: int| 0 <= c < init_m.decls@.len() && 0 <= k < init_m.num_indices as int ==>
                match #[trigger] init_m.reqs@[r].tab@[c]@[k] {
                    Some(ob) => (ob as int) < init_m.blocks@.len(),
                    None => true,
                },
            pre_live_m.reqs@ == init_m.reqs@,
            pre_tab_m.reqs@ == init_m.reqs@,
            post_m.reqs@ == init_m.reqs@,
            pre_live_m.decls@ == init_m.decls@,
            pre_tab_m.decls@ == init_m.decls@,
            post_m.decls@ == init_m.decls@,
            pre_live_m.num_indices == init_m.num_indices,
            pre_tab_m.num_indices == init_m.num_indices,
            post_m.num_indices == init_m.num_indices,
            pre_live_m.block_size == init_m.block_size,
            pre_tab_m.block_size == init_m.block_size,
            post_m.block_size == init_m.block_size,
            pre_live_m.blocks@.len() == init_m.blocks@.len(),
            pre_tab_m.blocks@.len() == init_m.blocks@.len(),
            post_m.blocks@.len() == init_m.blocks@.len(),
            forall|b: int| 0 <= b < post_m.blocks@.len() ==>
                (#[trigger] post_m.blocks@[b]).val@.len() == init_m.block_size as int,
            forall|b: int| 0 <= b < init_m.blocks@.len() && init_m.blocks@[b].state != BlockState::Free ==>
                pre_live_m.blocks@[b] == init_m.blocks@[b],
            forall|b: int| 0 <= b < pre_live_m.blocks@.len() && pre_live_m.blocks@[b].state != BlockState::Free ==>
                pre_tab_m.blocks@[b] == pre_live_m.blocks@[b],
            forall|b: int| 0 <= b < pre_tab_m.blocks@.len() && pre_tab_m.blocks@[b].state != BlockState::Free ==>
                post_m.blocks@[b] == pre_tab_m.blocks@[b],
            Self::spec_move_missing_shared_frame(*init_m, *pre_live_m, r, g2),
            Self::spec_move_live_frame(*pre_live_m, *pre_tab_m, new_live),
            Self::spec_move_tab_frame(*pre_tab_m, *post_m, new_tab),
            new_live.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==> match #[trigger] new_live[c] {
                Some(b) => (b as int) < post_m.blocks@.len()
                    && pre_tab_m.blocks@[b as int].state == BlockState::Private
                    && post_m.blocks@[b as int].state == BlockState::Private
                    && post_m.blocks@[b as int].group == Some(g2)
                    && pre_tab_m.blocks@[b as int].key.is_none(),
                None => true,
            },
            new_tab.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == init_m.num_indices as int,
            forall|c: int, k: int| 0 <= c < init_m.decls@.len() && 0 <= k < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == pre_tab_m.blocks@[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& (pre_tab_m.blocks@[ob as int].state == BlockState::Private ==> (
                            pre_tab_m.blocks@[nb as int].state == BlockState::Free
                            && post_m.blocks@[nb as int].key.is_none()
                        ))
                    }
                    _ => false,
                },
        ensures
            forall|b: int| 0 <= b < init_m.blocks@.len() && init_m.blocks@[b].state == BlockState::Free ==> {
                let nc = init_m.decls@.len() as int;
                let ni = init_m.num_indices as int;
                let nb = init_m.blocks@.len() as int;
                let ob = init_m.blocks@[b];
                let pb = #[trigger] post_m.blocks@[b];
                if pb.state == BlockState::Free {
                    pb == ob
                } else if pb.state == BlockState::Private {
                    &&& pb.group == Some(g2)
                    &&& pb.key.is_none()
                    &&& pb.val@.len() == init_m.block_size as int
                    &&& ((exists|c: int| 0 <= c < nc && new_live[c] == Some(b as usize))
                        || (exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && new_tab[c]@[k] == Some(b as usize)))
                } else {
                    exists|c: int, k: int, src: usize|
                        0 <= c < nc && 0 <= k < ni
                        && init_m.reqs@[r].tab@[c]@[k] == Some(src)
                        && (src as int) < nb
                        && init_m.blocks@[src as int].state == BlockState::Shared
                        && init_m.blocks@[src as int].key.is_some()
                        && !init_m.has_shared_key(g2, init_m.blocks@[src as int].key.unwrap().spec_view())
                        && pb.state == BlockState::Shared
                        && pb.group == Some(g2)
                        && pb.key.is_some()
                        && pb.key.unwrap().spec_view() == init_m.blocks@[src as int].key.unwrap().spec_view()
                        && pb.val@ == init_m.blocks@[src as int].val@
                }
            },
    {
        reveal(Contexts::spec_move_missing_shared_frame);
        reveal(Contexts::spec_move_live_frame);
        reveal(Contexts::spec_move_tab_frame);
        let nc = init_m.decls@.len() as int;
        let ni = init_m.num_indices as int;
        let nb = init_m.blocks@.len() as int;
        assert forall|b: int| 0 <= b < nb && init_m.blocks@[b].state == BlockState::Free implies {
            let ob = init_m.blocks@[b];
            let pb = #[trigger] post_m.blocks@[b];
            if pb.state == BlockState::Free {
                pb == ob
            } else if pb.state == BlockState::Private {
                &&& pb.group == Some(g2)
                &&& pb.key.is_none()
                &&& pb.val@.len() == init_m.block_size as int
                &&& ((exists|c: int| 0 <= c < nc && new_live[c] == Some(b as usize))
                    || (exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && new_tab[c]@[k] == Some(b as usize)))
            } else {
                exists|c: int, k: int, src: usize|
                    0 <= c < nc && 0 <= k < ni
                    && init_m.reqs@[r].tab@[c]@[k] == Some(src)
                    && (src as int) < nb
                    && init_m.blocks@[src as int].state == BlockState::Shared
                    && init_m.blocks@[src as int].key.is_some()
                    && !init_m.has_shared_key(g2, init_m.blocks@[src as int].key.unwrap().spec_view())
                    && pb.state == BlockState::Shared
                    && pb.group == Some(g2)
                    && pb.key.is_some()
                    && pb.key.unwrap().spec_view() == init_m.blocks@[src as int].key.unwrap().spec_view()
                    && pb.val@ == init_m.blocks@[src as int].val@
            }
        } by {
            assert((b as usize) as int == b);
            let ob = init_m.blocks@[b];
            let pb = post_m.blocks@[b];
            if pb.state == BlockState::Free {
                if pb != ob {
                    assert(pre_tab_m.blocks@[b].state == BlockState::Free);
                    assert(pre_live_m.blocks@[b].state == BlockState::Free);
                    assert(pb == pre_tab_m.blocks@[b]);
                    if pre_tab_m.blocks@[b] != pre_live_m.blocks@[b] {
                        let c = choose|c: int| 0 <= c < nc && new_live[c] == Some(b as usize);
                        assert(new_live[c] == Some(b as usize));
                        assert(pre_tab_m.blocks@[b].state == BlockState::Private);
                    }
                    assert(pre_tab_m.blocks@[b] == pre_live_m.blocks@[b]);
                    assert(pre_live_m.blocks@[b] == ob);
                }
            } else if pb.state == BlockState::Private {
                if post_m.blocks@[b] != pre_tab_m.blocks@[b] {
                    let (c, k) = choose|c: int, k: int|
                        0 <= c < nc && 0 <= k < ni && new_tab[c]@[k] == Some(b as usize);
                    assert(new_tab[c]@[k] == Some(b as usize));
                    let ob2 = init_m.reqs@[r].tab@[c]@[k].unwrap();
                    assert(pb.group == Some(g2));
                    assert(pb.key.is_none());
                } else if pre_tab_m.blocks@[b] != pre_live_m.blocks@[b] {
                    let c = choose|c: int| 0 <= c < nc && new_live[c] == Some(b as usize);
                    assert(new_live[c] == Some(b as usize));
                    assert(pb.group == Some(g2));
                    assert(pb.key.is_none());
                } else {
                    assert(pre_live_m.blocks@[b] != init_m.blocks@[b]);
                    assert(pre_live_m.blocks@[b].state == BlockState::Shared);
                }
            } else {
                assert(pb.state == BlockState::Shared);
                if post_m.blocks@[b] != pre_tab_m.blocks@[b] {
                    assert(post_m.blocks@[b].state == BlockState::Private);
                }
                if pre_tab_m.blocks@[b] != pre_live_m.blocks@[b] {
                    let c = choose|c: int| 0 <= c < nc && new_live[c] == Some(b as usize);
                    assert(new_live[c] == Some(b as usize));
                    assert(pre_tab_m.blocks@[b].state == BlockState::Private);
                }
                assert(pb == pre_live_m.blocks@[b]);
                assert(pre_live_m.blocks@[b] != ob);
            }
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    proof fn lemma_move_prepare_frame_pack(
        init_m: &Self,
        pre_live_m: &Self,
        pre_tab_m: &Self,
        post_m: &Self,
        r: int,
        g2: usize,
        new_live: Seq<Option<usize>>,
        new_tab: Seq<Vec<Option<usize>>>,
    )
        requires
            init_m.wf(),
            pre_live_m.wf(),
            pre_tab_m.wf(),
            post_m.wf(),
            0 <= r < init_m.reqs@.len(),
            init_m.reqs@[r].state == RequestState::Running,
            (g2 as int) < init_m.caps@.len(),
            pre_live_m.reqs@ == init_m.reqs@,
            pre_tab_m.reqs@ == init_m.reqs@,
            post_m.reqs@ == init_m.reqs@,
            pre_live_m.decls@ == init_m.decls@,
            pre_tab_m.decls@ == init_m.decls@,
            post_m.decls@ == init_m.decls@,
            pre_live_m.num_indices == init_m.num_indices,
            pre_tab_m.num_indices == init_m.num_indices,
            post_m.num_indices == init_m.num_indices,
            pre_live_m.block_size == init_m.block_size,
            pre_tab_m.block_size == init_m.block_size,
            post_m.block_size == init_m.block_size,
            pre_live_m.blocks@.len() == init_m.blocks@.len(),
            pre_tab_m.blocks@.len() == init_m.blocks@.len(),
            post_m.blocks@.len() == init_m.blocks@.len(),
            forall|b: int| 0 <= b < init_m.blocks@.len() && init_m.blocks@[b].state != BlockState::Free ==>
                pre_live_m.blocks@[b] == init_m.blocks@[b],
            forall|b: int| 0 <= b < pre_live_m.blocks@.len() && pre_live_m.blocks@[b].state != BlockState::Free ==>
                pre_tab_m.blocks@[b] == pre_live_m.blocks@[b],
            forall|b: int| 0 <= b < pre_tab_m.blocks@.len() && pre_tab_m.blocks@[b].state != BlockState::Free ==>
                post_m.blocks@[b] == pre_tab_m.blocks@[b],
            Self::spec_move_missing_shared_frame(*init_m, *pre_live_m, r, g2),
            Self::spec_move_live_frame(*pre_live_m, *pre_tab_m, new_live),
            Self::spec_move_tab_frame(*pre_tab_m, *post_m, new_tab),
            new_live.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==> match #[trigger] new_live[c] {
                Some(b) => (b as int) < post_m.blocks@.len()
                    && init_m.decls@[c].kind == Kind::Overwrite
                    && pre_live_m.blocks@[b as int].state == BlockState::Free
                    && pre_tab_m.blocks@[b as int].state == BlockState::Private
                    && post_m.blocks@[b as int].state == BlockState::Private
                    && post_m.blocks@[b as int].group == Some(g2)
                    && pre_tab_m.blocks@[b as int].key.is_none()
                    && post_m.blocks@[b as int].val@ == post_m.blocks@[post_m.reqs@[r].live@[c].unwrap() as int].val@,
                None => init_m.decls@[c].kind != Kind::Overwrite,
            },
            new_tab.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == init_m.num_indices as int,
            forall|c: int, k: int| 0 <= c < init_m.decls@.len() && 0 <= k < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == pre_tab_m.blocks@[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& post_m.blocks@[nb as int].val@ == pre_tab_m.blocks@[ob as int].val@
                        &&& (pre_tab_m.blocks@[ob as int].state == BlockState::Private ==> (
                            pre_tab_m.blocks@[nb as int].state == BlockState::Free
                            && post_m.blocks@[nb as int].key.is_none()
                        ))
                        &&& (pre_tab_m.blocks@[ob as int].state == BlockState::Shared ==> (
                            pre_tab_m.blocks@[ob as int].key.is_some()
                            && post_m.blocks@[nb as int].key.is_some()
                            && post_m.blocks@[nb as int].key.unwrap().spec_view()
                                == pre_tab_m.blocks@[ob as int].key.unwrap().spec_view()
                        ))
                    }
                    _ => false,
                },
        ensures
            Self::spec_move_prepare_frame(*init_m, *post_m, r, g2, new_live, new_tab),
    {
        let nc = init_m.decls@.len() as int;
        let ni = init_m.num_indices as int;
        let nb = init_m.blocks@.len() as int;
        assert forall|c: int| 0 <= c < nc implies {
            let nl = #[trigger] new_live[c];
            if init_m.decls@[c].kind == Kind::Overwrite {
                match (init_m.reqs@[r].live@[c], nl) {
                    (Some(olb), Some(nlb)) => {
                        &&& (nlb as int) < nb
                        &&& init_m.blocks@[nlb as int].state == BlockState::Free
                        &&& post_m.blocks@[nlb as int].state == BlockState::Private
                        &&& post_m.blocks@[nlb as int].group == Some(g2)
                        &&& post_m.blocks@[nlb as int].key.is_none()
                        &&& post_m.blocks@[nlb as int].val@ == init_m.blocks@[olb as int].val@
                    }
                    _ => false,
                }
            } else {
                nl.is_none()
            }
        } by {
            if init_m.decls@[c].kind == Kind::Overwrite {
                let olb = init_m.reqs@[r].live@[c].unwrap();
                let nlb = new_live[c].unwrap();
                assert(init_m.blocks@[olb as int].state != BlockState::Free);
                assert(post_m.blocks@[olb as int] == init_m.blocks@[olb as int]);
                if init_m.blocks@[nlb as int].state != BlockState::Free {
                    assert(pre_live_m.blocks@[nlb as int] == init_m.blocks@[nlb as int]);
                }
                assert(post_m.blocks@[nlb as int] == pre_tab_m.blocks@[nlb as int]);
            }
        };
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies {
            match (init_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb_id)) => {
                    let old_blk = init_m.blocks@[ob as int];
                    let new_blk = post_m.blocks@[nb_id as int];
                    &&& (nb_id as int) < nb
                    &&& new_blk.state == old_blk.state
                    &&& new_blk.group == Some(g2)
                    &&& new_blk.val@ == old_blk.val@
                    &&& if old_blk.state == BlockState::Private {
                        &&& init_m.blocks@[nb_id as int].state == BlockState::Free
                        &&& new_blk.key.is_none()
                    } else {
                        &&& old_blk.state == BlockState::Shared
                        &&& old_blk.key.is_some()
                        &&& new_blk.key.is_some()
                        &&& new_blk.key.unwrap().spec_view() == old_blk.key.unwrap().spec_view()
                    }
                }
                _ => false,
            }
        } by {
            if let (Some(ob), Some(nb_id)) = (init_m.reqs@[r].tab@[c]@[k], new_tab[c]@[k]) {
                init_m.lemma_tab_entry_valid(r, c, k);
                assert(pre_tab_m.blocks@[ob as int] == init_m.blocks@[ob as int]);
                if init_m.blocks@[ob as int].state == BlockState::Private {
                    if init_m.blocks@[nb_id as int].state != BlockState::Free {
                        assert(pre_tab_m.blocks@[nb_id as int] == init_m.blocks@[nb_id as int]);
                    }
                }
            }
        };
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
            match #[trigger] init_m.reqs@[r].tab@[c]@[k] {
                Some(ob) => (ob as int) < nb,
                None => true,
            }
        by {
            init_m.lemma_tab_entry_valid(r, c, k);
        };
        Self::lemma_move_prepare_frame_pack_blocks(
            init_m,
            pre_live_m,
            pre_tab_m,
            post_m,
            r,
            g2,
            new_live,
            new_tab,
        );
        assert(Self::spec_move_prepare_frame(*init_m, *post_m, r, g2, new_live, new_tab)) by {
            reveal(Contexts::spec_move_prepare_frame);
        };
    }

    #[verifier::opaque]
    spec fn spec_move_prepare_ready(
        m: Contexts,
        r: int,
        g2: usize,
        new_live: Seq<Option<usize>>,
        new_tab: Seq<Vec<Option<usize>>>,
        pre_live_blocks: Seq<Block>,
        pre_tab_blocks: Seq<Block>,
    ) -> bool {
        &&& pre_live_blocks.len() == m.blocks@.len()
        &&& pre_tab_blocks.len() == m.blocks@.len()
        &&& forall|b: int| 0 <= b < m.blocks@.len() && m.spec_holds(r, b) ==>
            pre_live_blocks[b].state != BlockState::Free
        &&& forall|b: int| 0 <= b < pre_live_blocks.len() && pre_live_blocks[b].state != BlockState::Free ==>
            pre_tab_blocks[b] == pre_live_blocks[b]
        &&& forall|b: int| 0 <= b < pre_tab_blocks.len() && pre_tab_blocks[b].state != BlockState::Free ==>
            m.blocks@[b] == pre_tab_blocks[b]
        &&& new_live.len() == m.decls@.len()
        &&& forall|c: int| 0 <= c < m.decls@.len() ==> match #[trigger] new_live[c] {
            Some(b) => (b as int) < m.blocks@.len()
                && m.decls@[c].kind == Kind::Overwrite
                && pre_live_blocks[b as int].state == BlockState::Free
                && pre_tab_blocks[b as int].state == BlockState::Private
                && m.blocks@[b as int].state == BlockState::Private
                && m.blocks@[b as int].group == Some(g2)
                && m.blocks@[b as int].val@ == m.blocks@[m.reqs@[r].live@[c].unwrap() as int].val@
                && forall|r2: int| 0 <= r2 < m.reqs@.len() ==> !m.spec_holds(r2, b as int),
            None => m.decls@[c].kind != Kind::Overwrite,
        }
        &&& forall|c1: int, c2: int|
            0 <= c1 < m.decls@.len() && 0 <= c2 < m.decls@.len() && c1 != c2 ==>
            (new_live[c1].is_some() ==> new_live[c1] != new_live[c2])
        &&& new_tab.len() == m.decls@.len()
        &&& forall|c: int| 0 <= c < m.decls@.len() ==>
            (#[trigger] new_tab[c])@.len() == m.num_indices as int
        &&& forall|c: int, k: int| 0 <= c < m.decls@.len() && 0 <= k < m.num_indices as int ==>
            match (m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb)) => {
                    &&& (nb as int) < m.blocks@.len()
                    &&& m.blocks@[nb as int].state == m.blocks@[ob as int].state
                    &&& m.blocks@[nb as int].group == Some(g2)
                    &&& m.blocks@[nb as int].val@ == m.blocks@[ob as int].val@
                    &&& (m.blocks@[ob as int].state == BlockState::Private ==> (
                        pre_tab_blocks[nb as int].state == BlockState::Free
                        && forall|r2: int| 0 <= r2 < m.reqs@.len() ==> !m.spec_holds(r2, nb as int)
                    ))
                }
                _ => false,
            }
        &&& forall|c1: int, c2: int, k1: int, k2: int|
            0 <= c1 < m.decls@.len() && 0 <= c2 < m.decls@.len()
            && 0 <= k1 < m.num_indices as int && 0 <= k2 < m.num_indices as int
            && (c1 != c2 || k1 != k2) ==>
            match (#[trigger] new_tab[c1]@[k1], #[trigger] new_tab[c2]@[k2]) {
                (Some(b1), Some(b2)) =>
                    (m.blocks@[b1 as int].state == BlockState::Private ==> b1 != b2),
                _ => true,
            }
    }

    #[verifier::rlimit(100)]
    fn move_group_prepare(
        &mut self,
        r: usize,
        g2: usize,
    ) -> (res: Option<(Vec<Option<usize>>, Vec<Vec<Option<usize>>>, Ghost<Seq<Block>>, Ghost<Seq<Block>>)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            (g2 as int) < old(self).caps@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() == 0,
            g2 != old(self).reqs@[r as int].group,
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
            res.is_none() ==> *final(self) == *old(self),
            match res {
                Some((new_live, new_tab, pre_live_blocks, pre_tab_blocks)) => {
                    &&& Self::spec_move_prepare_frame(*old(self), *final(self), r as int, g2, new_live@, new_tab@)
                    &&& Self::spec_move_prepare_ready(
                        *final(self),
                        r as int,
                        g2,
                        new_live@,
                        new_tab@,
                        pre_live_blocks@,
                        pre_tab_blocks@,
                    )
                    &&& new_live@.len() == final(self).decls@.len()
                    &&& new_tab@.len() == final(self).decls@.len()
                    &&& forall|c: int| 0 <= c < final(self).decls@.len() ==>
                        (#[trigger] new_tab@[c])@.len() == final(self).num_indices as int
                }
                None => true,
            },
    {
        if self.caps[g2] < self.used[g2] {
            return None;
        }
        let grp_avail = self.caps[g2] - self.used[g2];
        let limit = if grp_avail < self.free_count { grp_avail } else { self.free_count };

        let ow_cnt = self.count_overwritten();
        if ow_cnt > limit {
            return None;
        }
        let rem1 = limit - ow_cnt;
        let priv_tab_cnt = match self.count_move_priv_tab_capped(r, rem1) {
            Some(c) => c,
            None => return None,
        };
        let rem2 = rem1 - priv_tab_cnt;
        let missing_keys = match self.collect_move_missing_keys(r, g2, rem2) {
            Some(ks) => ks,
            None => return None,
        };

        let ghost pre_shared_m = *self;
        let ghost pre_shared_blocks = self.blocks@;
        self.alloc_move_missing_shared(r, g2, &missing_keys);
        proof {
            pre_shared_m.lemma_tab_all_entries_valid(r as int);
            Self::lemma_count_move_priv_tab_same_nonfree(
                self.reqs@[r as int].tab@,
                pre_shared_blocks,
                self.blocks@,
                0,
            );
        }

        let ghost pre_live_m = *self;
        let ghost pre_live_blocks = self.blocks@;
        let new_live = self.alloc_move_live(r, g2);
        proof {
            pre_live_m.lemma_tab_all_entries_valid(r as int);
            Self::lemma_count_move_priv_tab_same_nonfree(
                self.reqs@[r as int].tab@,
                pre_live_blocks,
                self.blocks@,
                0,
            );
            Self::lemma_move_tab_shared_preserved(&pre_shared_m, &pre_live_m, self, r as int, g2);
            Self::lemma_move_tab_shared_ready_all(&pre_shared_m, self, r as int, g2);
        }

        let ghost pre_tab_m = *self;
        let ghost pre_tab_blocks = self.blocks@;
        let new_tab = self.alloc_move_tab(r, g2);
        proof {
            Self::lemma_move_prepare_post(
                old(self),
                &pre_live_m,
                self,
                r as int,
                g2,
                new_live@,
                new_tab@,
                pre_tab_blocks,
            );
            Self::lemma_move_prepare_frame_pack(
                old(self),
                &pre_live_m,
                &pre_tab_m,
                self,
                r as int,
                g2,
                new_live@,
                new_tab@,
            );
            reveal(Contexts::spec_move_prepare_ready);
        }
        Some((new_live, new_tab, Ghost(pre_live_blocks), Ghost(pre_tab_blocks)))
    }

    proof fn lemma_move_prepare_post(
        init_m: &Self,
        pre_live_m: &Self,
        post_m: &Self,
        r: int,
        g2: usize,
        new_live: Seq<Option<usize>>,
        new_tab: Seq<Vec<Option<usize>>>,
        pre_tab_blocks: Seq<Block>,
    )
        requires
            init_m.wf(),
            pre_live_m.wf(),
            post_m.wf(),
            0 <= r < init_m.reqs@.len(),
            init_m.reqs@[r].state == RequestState::Running,
            (g2 as int) < init_m.caps@.len(),
            pre_live_m.reqs@ == init_m.reqs@,
            post_m.reqs@ == init_m.reqs@,
            pre_live_m.decls@ == init_m.decls@,
            post_m.decls@ == init_m.decls@,
            pre_live_m.num_indices == init_m.num_indices,
            post_m.num_indices == init_m.num_indices,
            pre_live_m.blocks@.len() == init_m.blocks@.len(),
            pre_tab_blocks.len() == init_m.blocks@.len(),
            post_m.blocks@.len() == init_m.blocks@.len(),
            forall|b: int| 0 <= b < init_m.blocks@.len() && init_m.blocks@[b].state != BlockState::Free ==>
                pre_live_m.blocks@[b] == init_m.blocks@[b],
            forall|b: int| 0 <= b < pre_live_m.blocks@.len() && pre_live_m.blocks@[b].state != BlockState::Free ==>
                pre_tab_blocks[b] == pre_live_m.blocks@[b],
            forall|b: int| 0 <= b < pre_tab_blocks.len() && pre_tab_blocks[b].state != BlockState::Free ==>
                post_m.blocks@[b] == pre_tab_blocks[b],
            new_live.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==> match #[trigger] new_live[c] {
                Some(b) => (b as int) < pre_tab_blocks.len()
                    && init_m.decls@[c].kind == Kind::Overwrite
                    && pre_live_m.blocks@[b as int].state == BlockState::Free
                    && pre_tab_blocks[b as int].state == BlockState::Private
                    && pre_tab_blocks[b as int].group == Some(g2)
                    && pre_tab_blocks[b as int].val@ == pre_live_m.blocks@[pre_live_m.reqs@[r].live@[c].unwrap() as int].val@,
                None => init_m.decls@[c].kind != Kind::Overwrite,
            },
            new_tab.len() == init_m.decls@.len(),
            forall|c: int| 0 <= c < init_m.decls@.len() ==> (#[trigger] new_tab[c])@.len() == init_m.num_indices as int,
            forall|c: int, k: int| 0 <= c < init_m.decls@.len() && 0 <= k < init_m.num_indices as int ==>
                match (init_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == pre_tab_blocks[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& post_m.blocks@[nb as int].val@ == pre_tab_blocks[ob as int].val@
                        &&& (pre_tab_blocks[ob as int].state == BlockState::Private ==> (
                            pre_tab_blocks[nb as int].state == BlockState::Free
                            && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                        ))
                    }
                    _ => false,
                },
        ensures
            forall|b: int| 0 <= b < post_m.blocks@.len() && post_m.spec_holds(r, b) ==>
                pre_live_m.blocks@[b].state != BlockState::Free,
            forall|c: int| 0 <= c < post_m.decls@.len() ==> match #[trigger] new_live[c] {
                Some(b) => (b as int) < post_m.blocks@.len()
                    && post_m.decls@[c].kind == Kind::Overwrite
                    && pre_live_m.blocks@[b as int].state == BlockState::Free
                    && pre_tab_blocks[b as int].state == BlockState::Private
                    && post_m.blocks@[b as int].state == BlockState::Private
                    && post_m.blocks@[b as int].group == Some(g2)
                    && post_m.blocks@[b as int].val@ == post_m.blocks@[post_m.reqs@[r].live@[c].unwrap() as int].val@
                    && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, b as int),
                None => post_m.decls@[c].kind != Kind::Overwrite,
            },
            forall|c: int, k: int| 0 <= c < post_m.decls@.len() && 0 <= k < post_m.num_indices as int ==>
                match (post_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb)) => {
                        &&& (nb as int) < post_m.blocks@.len()
                        &&& post_m.blocks@[nb as int].state == post_m.blocks@[ob as int].state
                        &&& post_m.blocks@[nb as int].group == Some(g2)
                        &&& post_m.blocks@[nb as int].val@ == post_m.blocks@[ob as int].val@
                        &&& (post_m.blocks@[ob as int].state == BlockState::Private ==> (
                            pre_tab_blocks[nb as int].state == BlockState::Free
                            && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                        ))
                    }
                    _ => false,
                },
    {
        pre_live_m.lemma_wf_implies_isolated();
        assert forall|b: int| 0 <= b < post_m.blocks@.len() && post_m.spec_holds(r, b)
            implies pre_live_m.blocks@[b].state != BlockState::Free
        by {
            assert(pre_live_m.spec_holds(r, b));
        };
        assert forall|c: int| 0 <= c < post_m.decls@.len() implies match #[trigger] new_live[c] {
            Some(b) => (b as int) < post_m.blocks@.len()
                && post_m.decls@[c].kind == Kind::Overwrite
                && pre_live_m.blocks@[b as int].state == BlockState::Free
                && pre_tab_blocks[b as int].state == BlockState::Private
                && post_m.blocks@[b as int].state == BlockState::Private
                && post_m.blocks@[b as int].group == Some(g2)
                && post_m.blocks@[b as int].val@ == post_m.blocks@[post_m.reqs@[r].live@[c].unwrap() as int].val@
                && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, b as int),
            None => post_m.decls@[c].kind != Kind::Overwrite,
        } by {
            if let Some(b) = new_live[c] {
                assert(post_m.blocks@[b as int] == pre_tab_blocks[b as int]);
                let old_lb = post_m.reqs@[r].live@[c].unwrap();
                assert(pre_live_m.blocks@[old_lb as int].state != BlockState::Free);
                assert(pre_tab_blocks[old_lb as int] == pre_live_m.blocks@[old_lb as int]);
                assert(post_m.blocks@[old_lb as int] == pre_live_m.blocks@[old_lb as int]);
                assert forall|r2: int| 0 <= r2 < post_m.reqs@.len() implies !post_m.spec_holds(r2, b as int) by {
                    assert(!pre_live_m.spec_holds(r2, b as int));
                    assert(post_m.spec_holds(r2, b as int) == pre_live_m.spec_holds(r2, b as int));
                };
            }
        };
        assert forall|c: int, k: int| 0 <= c < post_m.decls@.len() && 0 <= k < post_m.num_indices as int implies
            match (post_m.reqs@[r].tab@[c]@[k], #[trigger] new_tab[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb)) => {
                    &&& (nb as int) < post_m.blocks@.len()
                    &&& post_m.blocks@[nb as int].state == post_m.blocks@[ob as int].state
                    &&& post_m.blocks@[nb as int].group == Some(g2)
                    &&& post_m.blocks@[nb as int].val@ == post_m.blocks@[ob as int].val@
                    &&& (post_m.blocks@[ob as int].state == BlockState::Private ==> (
                        pre_tab_blocks[nb as int].state == BlockState::Free
                        && forall|r2: int| 0 <= r2 < post_m.reqs@.len() ==> !post_m.spec_holds(r2, nb as int)
                    ))
                }
                _ => false,
            }
        by {
            if let Some(ob) = post_m.reqs@[r].tab@[c]@[k] {
                init_m.lemma_tab_entry_valid(r, c, k);
                assert(pre_tab_blocks[ob as int].state != BlockState::Free);
                assert(post_m.blocks@[ob as int] == pre_tab_blocks[ob as int]);
            }
        };
    }

    proof fn lemma_move_tab_shared_ready_all(
        old_m: &Self,
        cur: &Self,
        r: int,
        g2: usize,
    )
        requires
            old_m.wf(),
            cur.wf(),
            0 <= r < old_m.reqs@.len(),
            old_m.reqs@[r].state == RequestState::Running,
            (g2 as int) < old_m.caps@.len(),
            cur.reqs@ == old_m.reqs@,
            cur.decls@ == old_m.decls@,
            cur.num_indices == old_m.num_indices,
            cur.blocks@.len() == old_m.blocks@.len(),
            forall|b: int| 0 <= b < old_m.blocks@.len() && old_m.blocks@[b].state != BlockState::Free ==>
                cur.blocks@[b] == old_m.blocks@[b],
            forall|cc: int, kk: int| 0 <= cc < old_m.decls@.len() && 0 <= kk < old_m.num_indices as int ==>
                match #[trigger] old_m.reqs@[r].tab@[cc]@[kk] {
                    Some(b) => old_m.blocks@[b as int].state == BlockState::Shared ==>
                        cur.has_shared_key(g2, old_m.blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
        ensures
            forall|cc: int, kk: int| 0 <= cc < cur.decls@.len() && 0 <= kk < cur.num_indices as int ==>
                match #[trigger] cur.reqs@[r].tab@[cc]@[kk] {
                    Some(b) => cur.blocks@[b as int].state == BlockState::Shared ==>
                        cur.has_shared_key(g2, cur.blocks@[b as int].key.unwrap().spec_view()),
                    None => true,
                },
    {
        assert forall|cc: int, kk: int| 0 <= cc < cur.decls@.len() && 0 <= kk < cur.num_indices as int implies
            match #[trigger] cur.reqs@[r].tab@[cc]@[kk] {
                Some(b) => cur.blocks@[b as int].state == BlockState::Shared ==>
                    cur.has_shared_key(g2, cur.blocks@[b as int].key.unwrap().spec_view()),
                None => true,
            }
        by {
            if let Some(b) = cur.reqs@[r].tab@[cc]@[kk] {
                old_m.lemma_tab_entry_valid(r, cc, kk);
                assert(cur.blocks@[b as int] == old_m.blocks@[b as int]);
            }
        };
    }

    proof fn lemma_move_running_distinct(post_free: Contexts, r: usize)
        requires
            post_free.wf(),
            (r as int) < post_free.reqs@.len(),
        ensures
            spec_move_priv_distinct(post_free, r),
    {
        reveal(spec_move_priv_distinct);
        reveal(Contexts::priv_unique);
        let nc = post_free.decls@.len() as int;
        let ni = post_free.num_indices as int;
        assert(post_free.spec_reqs()[r as int] == post_free.reqs@[r as int]);
        assert(post_free.spec_blocks() == post_free.blocks@);
        assert forall|c1: int, c2: int|
            0 <= c1 < nc && 0 <= c2 < nc && c1 != c2
            && (#[trigger] post_free.spec_reqs()[r as int].live@[c1]).is_some()
        implies post_free.spec_reqs()[r as int].live@[c1] != #[trigger] post_free.spec_reqs()[r as int].live@[c2] by {
            assert(post_free.reqs@[r as int].live@[c1].is_some());
        };
        assert forall|c1: int, c2: int, k1: int, k2: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
            && (c1 != c2 || k1 != k2)
        implies match (#[trigger] post_free.spec_reqs()[r as int].tab@[c1]@[k1], #[trigger] post_free.spec_reqs()[r as int].tab@[c2]@[k2]) {
            (Some(b1), Some(b2)) =>
                (post_free.spec_blocks()[b1 as int].spec_state() == BlockState::Private ==> b1 != b2),
            _ => true,
        } by {
            if let (Some(b1), Some(b2)) = (post_free.reqs@[r as int].tab@[c1]@[k1], post_free.reqs@[r as int].tab@[c2]@[k2]) {
                post_free.lemma_tab_entry_valid(r as int, c1, k1);
                assert(post_free.spec_blocks()[b1 as int] == post_free.blocks@[b1 as int]);
                if post_free.blocks@[b1 as int].state == BlockState::Private && b1 == b2 {
                    assert(post_free.reqs@[r as int].tab@[c2]@[k2] == Some(b1));
                    assert(c1 == c2 && k1 == k2);
                }
            }
        };
        assert forall|c1: int, c2: int, k: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
        implies match #[trigger] post_free.spec_reqs()[r as int].live@[c1] {
            Some(lb) => #[trigger] post_free.spec_reqs()[r as int].tab@[c2]@[k] != Some(lb),
            None => true,
        } by {
            if let Some(lb) = post_free.reqs@[r as int].live@[c1] {
                assert(post_free.reqs@[r as int].tab@[c2]@[k] != Some(lb));
            }
        };
    }

    proof fn lemma_move_running_room_and_distinct(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
    )
        requires
            old_m.wf(),
            pre_set.wf(),
            post_free.wf(),
            (r as int) < old_m.reqs@.len(),
            (g2 as int) < old_m.caps@.len(),
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            post_set.reqs@.len() == old_m.reqs@.len(),
            post_set.reqs@[r as int].state == RequestState::Running,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& old_m.blocks@[b].state == BlockState::Private
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            spec_room(old_m, g2 as int, spec_alloc_set(old_m, post_free).len()),
            spec_move_priv_distinct(post_free, r),
            spec_counters_match(post_free),
    {
        let nb = old_m.blocks@.len() as int;
        assert forall|b: int| 0 <= b < nb && old_m.blocks@[b].state != BlockState::Free implies (
            pre_set.blocks@[b].state != BlockState::Free
            && pre_set.blocks@[b].group == old_m.blocks@[b].group
        ) by {
            reveal(Contexts::spec_move_prepare_frame);
        };
        assert forall|b: int| 0 <= b < nb && old_m.blocks@[b].state == BlockState::Free
            && post_free.blocks@[b].state != BlockState::Free
        implies pre_set.blocks@[b].state != BlockState::Free && pre_set.blocks@[b].group == Some(g2) by {
            reveal(Contexts::spec_move_prepare_frame);
            assert(forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b);
            assert(post_free.blocks@[b] == pre_set.blocks@[b]);
        };
        lemma_alloc_phase_implies_room(old_m, pre_set, post_free, g2 as int);
        Self::lemma_move_running_distinct(post_free, r);
    }

    proof fn lemma_move_running_block_at(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
        b: int,
    )
        requires
            (r as int) < old_m.reqs@.len(),
            0 <= b < old_m.blocks@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            pre_set.reqs@ == old_m.reqs@,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b2 = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b2 < old_m.blocks@.len()
                &&& old_m.blocks@[b2].state == BlockState::Private
                &&& old_m.spec_holds(r as int, b2)
            },
            old_m.blocks@[b].state == BlockState::Private && old_m.spec_holds(r as int, b) ==>
                exists|i: int| 0 <= i < old_priv.len() && old_priv[i] as int == b,
            forall|i: int| 0 <= i < old_priv.len() ==>
                spec_block_free(post_free.blocks@[old_priv[i] as int], old_m.block_size as nat),
            (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            ({
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let nb = old_m.blocks@.len() as int;
                let bs = old_m.block_size as nat;
                let ob = old_m.blocks@[b];
                let pb = post_free.blocks@[b];
                if ob.state == BlockState::Free {
                    if pb.state == BlockState::Free {
                        pb == ob
                    } else if pb.state == BlockState::Private {
                        &&& pb.group == Some(g2)
                        &&& pb.key.is_none()
                        &&& pb.val@.len() == bs as int
                        &&& post_free.spec_holds(r as int, b)
                    } else {
                        exists|c: int, k: int, src: usize|
                            0 <= c < nc && 0 <= k < ni
                            && old_m.reqs@[r as int].tab@[c]@[k] == Some(src)
                            && (src as int) < nb
                            && old_m.blocks@[src as int].state == BlockState::Shared
                            && old_m.blocks@[src as int].key.is_some()
                            && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                            && spec_shared_matches(
                                post_free,
                                g2,
                                b as usize,
                                old_m.blocks@[src as int].key.unwrap().spec_view(),
                            )
                            && pb.val@ == old_m.blocks@[src as int].val@
                    }
                } else if ob.state == BlockState::Private && old_m.spec_holds(r as int, b) {
                    spec_block_free(pb, bs)
                } else {
                    pb == ob
                }
            }),
    {
        reveal(Contexts::spec_move_prepare_frame);
        let nc = old_m.decls@.len() as int;
        let ni = old_m.num_indices as int;
        let nb = old_m.blocks@.len() as int;
        let bs = old_m.block_size as nat;
        let ob = old_m.blocks@[b];
        let pb = post_free.blocks@[b];
        if ob.state == BlockState::Free {
            assert(forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b);
            assert(pb == pre_set.blocks@[b]);
            if pb.state == BlockState::Private {
                if exists|c: int| 0 <= c < nc && post_free.reqs@[r as int].live@[c] == Some(b as usize) {
                    assert(post_free.spec_holds_live(r as int, b));
                } else {
                    assert(post_free.spec_holds_tab(r as int, b));
                }
                assert(post_free.spec_holds(r as int, b));
            } else if pb.state == BlockState::Shared {
                let (c, k, src) = choose|c: int, k: int, src: usize|
                    0 <= c < nc && 0 <= k < ni
                    && old_m.reqs@[r as int].tab@[c]@[k] == Some(src)
                    && (src as int) < nb
                    && old_m.blocks@[src as int].state == BlockState::Shared
                    && old_m.blocks@[src as int].key.is_some()
                    && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                    && pb.state == BlockState::Shared
                    && pb.group == Some(g2)
                    && pb.key.is_some()
                    && pb.key.unwrap().spec_view() == old_m.blocks@[src as int].key.unwrap().spec_view()
                    && pb.val@ == old_m.blocks@[src as int].val@;
                assert((b as usize) as int == b);
                assert(post_free.spec_blocks()[b] == pb);
                assert(spec_shared_matches(
                    post_free,
                    g2,
                    b as usize,
                    old_m.blocks@[src as int].key.unwrap().spec_view(),
                ));
                assert(0 <= c < nc && 0 <= k < ni && old_m.reqs@[r as int].tab@[c]@[k] == Some(src));
            }
        } else if ob.state == BlockState::Private && old_m.spec_holds(r as int, b) {
            let i = choose|i: int| 0 <= i < old_priv.len() && old_priv[i] as int == b;
            assert(spec_block_free(post_free.blocks@[old_priv[i] as int], bs));
            assert(spec_block_free(pb, bs));
        } else {
            assert(forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b);
            assert(pb == pre_set.blocks@[b]);
            assert(pre_set.blocks@[b] == ob);
        }
    }

    proof fn lemma_move_running_blocks(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
    )
        requires
            (r as int) < old_m.reqs@.len(),
            old_m.blocks@.len() <= usize::MAX as int,
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            pre_set.reqs@ == old_m.reqs@,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& old_m.blocks@[b].state == BlockState::Private
                &&& old_m.spec_holds(r as int, b)
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && old_m.blocks@[b].state == BlockState::Private
                && old_m.spec_holds(r as int, b) ==>
                exists|i: int| 0 <= i < old_priv.len() && old_priv[i] as int == b,
            forall|i: int| 0 <= i < old_priv.len() ==>
                spec_block_free(post_free.blocks@[old_priv[i] as int], old_m.block_size as nat),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            forall|b: int| 0 <= b < old_m.blocks@.len() ==> {
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let nb = old_m.blocks@.len() as int;
                let bs = old_m.block_size as nat;
                let ob = old_m.blocks@[b];
                let pb = #[trigger] post_free.blocks@[b];
                if ob.state == BlockState::Free {
                    if pb.state == BlockState::Free {
                        pb == ob
                    } else if pb.state == BlockState::Private {
                        &&& pb.group == Some(g2)
                        &&& pb.key.is_none()
                        &&& pb.val@.len() == bs as int
                        &&& post_free.spec_holds(r as int, b)
                    } else {
                        exists|c: int, k: int, src: usize|
                            0 <= c < nc && 0 <= k < ni
                            && old_m.reqs@[r as int].tab@[c]@[k] == Some(src)
                            && (src as int) < nb
                            && old_m.blocks@[src as int].state == BlockState::Shared
                            && old_m.blocks@[src as int].key.is_some()
                            && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                            && spec_shared_matches(
                                post_free,
                                g2,
                                b as usize,
                                old_m.blocks@[src as int].key.unwrap().spec_view(),
                            )
                            && pb.val@ == old_m.blocks@[src as int].val@
                    }
                } else if ob.state == BlockState::Private && old_m.spec_holds(r as int, b) {
                    spec_block_free(pb, bs)
                } else {
                    pb == ob
                }
            },
    {
        assert forall|b: int| 0 <= b < old_m.blocks@.len() implies {
            let nc = old_m.decls@.len() as int;
            let ni = old_m.num_indices as int;
            let nb = old_m.blocks@.len() as int;
            let bs = old_m.block_size as nat;
            let ob = old_m.blocks@[b];
            let pb = #[trigger] post_free.blocks@[b];
            if ob.state == BlockState::Free {
                if pb.state == BlockState::Free {
                    pb == ob
                } else if pb.state == BlockState::Private {
                    &&& pb.group == Some(g2)
                    &&& pb.key.is_none()
                    &&& pb.val@.len() == bs as int
                    &&& post_free.spec_holds(r as int, b)
                } else {
                    exists|c: int, k: int, src: usize|
                        0 <= c < nc && 0 <= k < ni
                        && old_m.reqs@[r as int].tab@[c]@[k] == Some(src)
                        && (src as int) < nb
                        && old_m.blocks@[src as int].state == BlockState::Shared
                        && old_m.blocks@[src as int].key.is_some()
                        && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                        && spec_shared_matches(
                            post_free,
                            g2,
                            b as usize,
                            old_m.blocks@[src as int].key.unwrap().spec_view(),
                        )
                        && pb.val@ == old_m.blocks@[src as int].val@
                }
            } else if ob.state == BlockState::Private && old_m.spec_holds(r as int, b) {
                spec_block_free(pb, bs)
            } else {
                pb == ob
            }
        } by {
            Self::lemma_move_running_block_at(old_m, pre_set, post_set, post_free, r, g2, old_priv, b);
        };
    }

    proof fn lemma_move_running_live_at(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
        c: int,
    )
        requires
            (r as int) < old_m.reqs@.len(),
            0 <= c < old_m.decls@.len(),
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            pre_set.reqs@ == old_m.reqs@,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& old_m.blocks@[b].state == BlockState::Private
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            ({
                let nl = post_free.reqs@[r as int].live@[c];
                if old_m.decls@[c].kind == Kind::Overwrite {
                    match (old_m.reqs@[r as int].live@[c], nl) {
                        (Some(olb), Some(nlb)) => {
                            &&& (nlb as int) < old_m.blocks@.len()
                            &&& old_m.blocks@[nlb as int].state == BlockState::Free
                            &&& post_free.blocks@[nlb as int].state == BlockState::Private
                            &&& post_free.blocks@[nlb as int].group == Some(g2)
                            &&& post_free.blocks@[nlb as int].key.is_none()
                            &&& post_free.blocks@[nlb as int].val@ == old_m.blocks@[olb as int].val@
                        }
                        _ => false,
                    }
                } else {
                    nl.is_none()
                }
            }),
    {
        reveal(Contexts::spec_move_prepare_frame);
        if old_m.decls@[c].kind == Kind::Overwrite {
            let nlb = post_free.reqs@[r as int].live@[c].unwrap();
            assert(forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] != nlb);
            assert(post_free.blocks@[nlb as int] == pre_set.blocks@[nlb as int]);
        }
    }

    proof fn lemma_move_running_tab_at(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
        c: int,
        k: int,
    )
        requires
            (r as int) < old_m.reqs@.len(),
            0 <= c < old_m.decls@.len(),
            0 <= k < old_m.num_indices as int,
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            pre_set.reqs@ == old_m.reqs@,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& old_m.blocks@[b].state == BlockState::Private
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            match (old_m.reqs@[r as int].tab@[c]@[k], post_free.reqs@[r as int].tab@[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb_id)) => {
                    let old_blk = old_m.blocks@[ob as int];
                    let new_blk = post_free.blocks@[nb_id as int];
                    &&& (nb_id as int) < old_m.blocks@.len()
                    &&& new_blk.state == old_blk.state
                    &&& new_blk.group == Some(g2)
                    &&& new_blk.val@ == old_blk.val@
                    &&& if old_blk.state == BlockState::Private {
                        &&& old_m.blocks@[nb_id as int].state == BlockState::Free
                        &&& new_blk.key.is_none()
                    } else {
                        &&& old_blk.key.is_some()
                        &&& spec_shared_matches(post_free, g2, nb_id, old_blk.key.unwrap().spec_view())
                    }
                }
                _ => false,
            },
    {
        reveal(Contexts::spec_move_prepare_frame);
        if let (Some(ob), Some(nb_id)) = (old_m.reqs@[r as int].tab@[c]@[k], post_free.reqs@[r as int].tab@[c]@[k]) {
            assert(forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] != nb_id) by {
                if old_m.blocks@[ob as int].state == BlockState::Private {
                    assert(old_m.blocks@[nb_id as int].state == BlockState::Free);
                } else {
                    assert(pre_set.blocks@[nb_id as int].state == BlockState::Shared);
                    assert forall|i: int| 0 <= i < old_priv.len() implies old_priv[i] != nb_id by {
                        assert(old_m.blocks@[old_priv[i] as int].state == BlockState::Private);
                        assert(pre_set.blocks@[old_priv[i] as int] == old_m.blocks@[old_priv[i] as int]);
                    };
                }
            };
            assert(post_free.blocks@[nb_id as int] == pre_set.blocks@[nb_id as int]);
            assert(post_free.spec_blocks()[nb_id as int] == post_free.blocks@[nb_id as int]);
        }
    }

    proof fn lemma_move_running_cells(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
    )
        requires
            (r as int) < old_m.reqs@.len(),
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            pre_set.reqs@ == old_m.reqs@,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& old_m.blocks@[b].state == BlockState::Private
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            post_free.reqs@[r as int].tab@.len() == old_m.decls@.len(),
            post_free.reqs@[r as int].live@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] post_free.reqs@[r as int].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int| 0 <= c < old_m.decls@.len() ==> {
                let nl = #[trigger] post_free.reqs@[r as int].live@[c];
                if old_m.decls@[c].kind == Kind::Overwrite {
                    match (old_m.reqs@[r as int].live@[c], nl) {
                        (Some(olb), Some(nlb)) => {
                            &&& (nlb as int) < old_m.blocks@.len()
                            &&& old_m.blocks@[nlb as int].state == BlockState::Free
                            &&& post_free.blocks@[nlb as int].state == BlockState::Private
                            &&& post_free.blocks@[nlb as int].group == Some(g2)
                            &&& post_free.blocks@[nlb as int].key.is_none()
                            &&& post_free.blocks@[nlb as int].val@ == old_m.blocks@[olb as int].val@
                        }
                        _ => false,
                    }
                } else {
                    nl.is_none()
                }
            },
            forall|c: int, k: int| 0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> {
                match (old_m.reqs@[r as int].tab@[c]@[k], #[trigger] post_free.reqs@[r as int].tab@[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb_id)) => {
                        let old_blk = old_m.blocks@[ob as int];
                        let new_blk = post_free.blocks@[nb_id as int];
                        &&& (nb_id as int) < old_m.blocks@.len()
                        &&& new_blk.state == old_blk.state
                        &&& new_blk.group == Some(g2)
                        &&& new_blk.val@ == old_blk.val@
                        &&& if old_blk.state == BlockState::Private {
                            &&& old_m.blocks@[nb_id as int].state == BlockState::Free
                            &&& new_blk.key.is_none()
                        } else {
                            &&& old_blk.key.is_some()
                            &&& spec_shared_matches(post_free, g2, nb_id, old_blk.key.unwrap().spec_view())
                        }
                    }
                    _ => false,
                }
            },
    {
        assert(post_free.reqs@[r as int].tab@.len() == old_m.decls@.len()
            && post_free.reqs@[r as int].live@.len() == old_m.decls@.len()
            && forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] post_free.reqs@[r as int].tab@[c])@.len() == old_m.num_indices as int) by {
            reveal(Contexts::spec_move_prepare_frame);
        };
        assert forall|c: int| 0 <= c < old_m.decls@.len() implies {
            let nl = #[trigger] post_free.reqs@[r as int].live@[c];
            if old_m.decls@[c].kind == Kind::Overwrite {
                match (old_m.reqs@[r as int].live@[c], nl) {
                    (Some(olb), Some(nlb)) => {
                        &&& (nlb as int) < old_m.blocks@.len()
                        &&& old_m.blocks@[nlb as int].state == BlockState::Free
                        &&& post_free.blocks@[nlb as int].state == BlockState::Private
                        &&& post_free.blocks@[nlb as int].group == Some(g2)
                        &&& post_free.blocks@[nlb as int].key.is_none()
                        &&& post_free.blocks@[nlb as int].val@ == old_m.blocks@[olb as int].val@
                    }
                    _ => false,
                }
            } else {
                nl.is_none()
            }
        } by {
            Self::lemma_move_running_live_at(old_m, pre_set, post_set, post_free, r, g2, old_priv, c);
        };
        assert forall|c: int, k: int| 0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int implies {
            match (old_m.reqs@[r as int].tab@[c]@[k], #[trigger] post_free.reqs@[r as int].tab@[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb_id)) => {
                    let old_blk = old_m.blocks@[ob as int];
                    let new_blk = post_free.blocks@[nb_id as int];
                    &&& (nb_id as int) < old_m.blocks@.len()
                    &&& new_blk.state == old_blk.state
                    &&& new_blk.group == Some(g2)
                    &&& new_blk.val@ == old_blk.val@
                    &&& if old_blk.state == BlockState::Private {
                        &&& old_m.blocks@[nb_id as int].state == BlockState::Free
                        &&& new_blk.key.is_none()
                    } else {
                        &&& old_blk.key.is_some()
                        &&& spec_shared_matches(post_free, g2, nb_id, old_blk.key.unwrap().spec_view())
                    }
                }
                _ => false,
            }
        } by {
            Self::lemma_move_running_tab_at(old_m, pre_set, post_set, post_free, r, g2, old_priv, c, k);
        };
    }

    proof fn lemma_move_running_proves_spec(
        old_m: Contexts,
        pre_set: Contexts,
        post_set: Contexts,
        post_free: Contexts,
        r: usize,
        g2: usize,
        old_priv: Seq<usize>,
    )
        requires
            old_m.wf(),
            pre_set.wf(),
            post_free.wf(),
            old_m.blocks@.len() <= usize::MAX as int,
            (r as int) < old_m.reqs@.len(),
            (g2 as int) < old_m.caps@.len(),
            g2 != old_m.reqs@[r as int].group,
            old_m.reqs@[r as int].state == RequestState::Running,
            old_m.reqs@[r as int].steps@.len() == 0,
            spec_same_config(old_m, pre_set),
            spec_same_config(old_m, post_set),
            spec_same_config(old_m, post_free),
            pre_set.ver == old_m.ver,
            post_set.ver == old_m.ver,
            post_free.ver == old_m.ver,
            pre_set.ever == old_m.ever,
            post_set.ever == old_m.ever,
            post_free.ever == old_m.ever,
            pre_set.reqs@ == old_m.reqs@,
            post_set.blocks@ == pre_set.blocks@,
            post_free.reqs@ == post_set.reqs@,
            post_set.reqs@.len() == old_m.reqs@.len(),
            forall|r2: int| 0 <= r2 < old_m.reqs@.len() && r2 != r as int ==>
                post_set.reqs@[r2] == old_m.reqs@[r2],
            post_set.reqs@[r as int].state == RequestState::Running,
            post_set.reqs@[r as int].rec@ == old_m.reqs@[r as int].rec@,
            post_set.reqs@[r as int].n == old_m.reqs@[r as int].n,
            post_set.reqs@[r as int].group == g2,
            post_set.reqs@[r as int].steps@.len() == 0,
            Self::spec_move_prepare_frame(
                old_m,
                pre_set,
                r as int,
                g2,
                post_set.reqs@[r as int].live@,
                post_set.reqs@[r as int].tab@,
            ),
            forall|i: int| 0 <= i < old_priv.len() ==> {
                let b = (#[trigger] old_priv[i]) as int;
                &&& 0 <= b < old_m.blocks@.len()
                &&& pre_set.blocks@[b].state == BlockState::Private
                &&& pre_set.spec_holds(r as int, b)
            },
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && pre_set.blocks@[b].state == BlockState::Private
                && pre_set.spec_holds(r as int, b) ==>
                exists|i: int| 0 <= i < old_priv.len() && old_priv[i] as int == b,
            forall|i: int| 0 <= i < old_priv.len() ==>
                spec_block_free(post_free.blocks@[old_priv[i] as int], old_m.block_size as nat),
            forall|b: int| 0 <= b < old_m.blocks@.len()
                && (forall|i: int| 0 <= i < old_priv.len() ==> old_priv[i] as int != b) ==>
                post_free.blocks@[b] == post_set.blocks@[b],
        ensures
            spec_move(old_m, post_free, r, g2),
    {
        assert forall|i: int| 0 <= i < old_priv.len() implies {
            let b = (#[trigger] old_priv[i]) as int;
            &&& 0 <= b < old_m.blocks@.len()
            &&& old_m.blocks@[b].state == BlockState::Private
            &&& old_m.spec_holds(r as int, b)
        } by {
            let b = old_priv[i] as int;
            assert(old_m.spec_holds(r as int, b));
            old_m.lemma_wf_implies_isolated();
            assert(old_m.blocks@[b].state != BlockState::Free);
            assert(pre_set.blocks@[b] == old_m.blocks@[b]) by {
                reveal(Contexts::spec_move_prepare_frame);
            };
        };
        assert forall|b: int| 0 <= b < old_m.blocks@.len()
            && old_m.blocks@[b].state == BlockState::Private
            && old_m.spec_holds(r as int, b)
        implies exists|i: int| 0 <= i < old_priv.len() && old_priv[i] as int == b by {
            assert(pre_set.blocks@[b] == old_m.blocks@[b]) by {
                reveal(Contexts::spec_move_prepare_frame);
            };
            assert(pre_set.spec_holds(r as int, b));
        };
        Self::lemma_move_running_room_and_distinct(old_m, pre_set, post_set, post_free, r, g2, old_priv);
        Self::lemma_move_running_blocks(old_m, pre_set, post_set, post_free, r, g2, old_priv);
        Self::lemma_move_running_cells(old_m, pre_set, post_set, post_free, r, g2, old_priv);
        Self::lemma_move_running_assemble_spec(old_m, post_free, r, g2);
    }

    proof fn lemma_move_running_assemble_spec(old_m: Contexts, post_m: Contexts, r: usize, g2: usize)
        requires
            spec_same_config(old_m, post_m),
            post_m.ver == old_m.ver,
            post_m.ever =~= old_m.ever,
            spec_counters_match(post_m),
            (r as int) < old_m.reqs@.len(),
            post_m.reqs@.len() == old_m.reqs@.len(),
            (g2 as int) < old_m.caps@.len(),
            g2 != old_m.reqs@[r as int].group,
            old_m.reqs@[r as int].state == RequestState::Running,
            old_m.reqs@[r as int].steps@.len() == 0,
            forall|rr: int| 0 <= rr < old_m.reqs@.len() && rr != r as int ==>
                post_m.reqs@[rr] == old_m.reqs@[rr],
            post_m.reqs@[r as int].group == g2,
            post_m.reqs@[r as int].state == RequestState::Running,
            post_m.reqs@[r as int].rec@ == old_m.reqs@[r as int].rec@,
            post_m.reqs@[r as int].n == old_m.reqs@[r as int].n,
            post_m.reqs@[r as int].steps@.len() == 0,
            spec_room(old_m, g2 as int, spec_alloc_set(old_m, post_m).len()),
            post_m.reqs@[r as int].tab@.len() == old_m.decls@.len(),
            post_m.reqs@[r as int].live@.len() == old_m.decls@.len(),
            forall|c: int| 0 <= c < old_m.decls@.len() ==>
                (#[trigger] post_m.reqs@[r as int].tab@[c])@.len() == old_m.num_indices as int,
            forall|c: int| 0 <= c < old_m.decls@.len() ==> {
                let nl = #[trigger] post_m.reqs@[r as int].live@[c];
                if old_m.decls@[c].kind == Kind::Overwrite {
                    match (old_m.reqs@[r as int].live@[c], nl) {
                        (Some(olb), Some(nlb)) => {
                            &&& (nlb as int) < old_m.blocks@.len()
                            &&& old_m.blocks@[nlb as int].state == BlockState::Free
                            &&& post_m.blocks@[nlb as int].state == BlockState::Private
                            &&& post_m.blocks@[nlb as int].group == Some(g2)
                            &&& post_m.blocks@[nlb as int].key.is_none()
                            &&& post_m.blocks@[nlb as int].val@ == old_m.blocks@[olb as int].val@
                        }
                        _ => false,
                    }
                } else {
                    nl.is_none()
                }
            },
            forall|c: int, k: int| 0 <= c < old_m.decls@.len() && 0 <= k < old_m.num_indices as int ==> {
                match (old_m.reqs@[r as int].tab@[c]@[k], #[trigger] post_m.reqs@[r as int].tab@[c]@[k]) {
                    (None, None) => true,
                    (Some(ob), Some(nb_id)) => {
                        let old_blk = old_m.blocks@[ob as int];
                        let new_blk = post_m.blocks@[nb_id as int];
                        &&& (nb_id as int) < old_m.blocks@.len()
                        &&& new_blk.state == old_blk.state
                        &&& new_blk.group == Some(g2)
                        &&& new_blk.val@ == old_blk.val@
                        &&& if old_blk.state == BlockState::Private {
                            &&& old_m.blocks@[nb_id as int].state == BlockState::Free
                            &&& new_blk.key.is_none()
                        } else {
                            &&& old_blk.key.is_some()
                            &&& spec_shared_matches(post_m, g2, nb_id, old_blk.key.unwrap().spec_view())
                        }
                    }
                    _ => false,
                }
            },
            spec_move_priv_distinct(post_m, r),
            forall|b: int| 0 <= b < old_m.blocks@.len() ==> {
                let nc = old_m.decls@.len() as int;
                let ni = old_m.num_indices as int;
                let nb = old_m.blocks@.len() as int;
                let bs = old_m.block_size as nat;
                let ob = old_m.blocks@[b];
                let pb = #[trigger] post_m.blocks@[b];
                if ob.state == BlockState::Free {
                    if pb.state == BlockState::Free {
                        pb == ob
                    } else if pb.state == BlockState::Private {
                        &&& pb.group == Some(g2)
                        &&& pb.key.is_none()
                        &&& pb.val@.len() == bs as int
                        &&& post_m.spec_holds(r as int, b)
                    } else {
                        exists|c: int, k: int, src: usize|
                            0 <= c < nc && 0 <= k < ni
                            && old_m.reqs@[r as int].tab@[c]@[k] == Some(src)
                            && (src as int) < nb
                            && old_m.blocks@[src as int].state == BlockState::Shared
                            && old_m.blocks@[src as int].key.is_some()
                            && !old_m.has_shared_key(g2, old_m.blocks@[src as int].key.unwrap().spec_view())
                            && spec_shared_matches(
                                post_m,
                                g2,
                                b as usize,
                                old_m.blocks@[src as int].key.unwrap().spec_view(),
                            )
                            && pb.val@ == old_m.blocks@[src as int].val@
                    }
                } else if ob.state == BlockState::Private && old_m.spec_holds(r as int, b) {
                    spec_block_free(pb, bs)
                } else {
                    pb == ob
                }
            },
        ensures
            spec_move(old_m, post_m, r, g2),
    {
        reveal(spec_move);
        assert(old_m.spec_decls() == old_m.decls@);
        assert(old_m.spec_reqs() == old_m.reqs@);
        assert(old_m.spec_blocks() == old_m.blocks@);
        assert(post_m.spec_reqs() == post_m.reqs@);
        assert(post_m.spec_blocks() == post_m.blocks@);
        let nc = old_m.spec_decls().len() as int;
        let ni = old_m.spec_num_indices() as int;
        let nb = old_m.spec_blocks().len() as int;
        assert forall|c: int| 0 <= c < nc implies {
            let nl = #[trigger] post_m.spec_reqs()[r as int].live@[c];
            if old_m.spec_decls()[c].kind == Kind::Overwrite {
                match (old_m.spec_reqs()[r as int].live@[c], nl) {
                    (Some(olb), Some(nlb)) => {
                        &&& (nlb as int) < nb
                        &&& old_m.spec_blocks()[nlb as int].spec_state() == BlockState::Free
                        &&& post_m.spec_blocks()[nlb as int].spec_state() == BlockState::Private
                        &&& post_m.spec_blocks()[nlb as int].spec_group() == Some(g2)
                        &&& post_m.spec_blocks()[nlb as int].spec_key().is_none()
                        &&& post_m.spec_blocks()[nlb as int].spec_val() == old_m.spec_blocks()[olb as int].spec_val()
                    }
                    _ => false,
                }
            } else {
                nl.is_none()
            }
        } by {
            assert(post_m.spec_reqs()[r as int].live@[c] == post_m.reqs@[r as int].live@[c]);
        };
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies {
            match (old_m.spec_reqs()[r as int].tab@[c]@[k], #[trigger] post_m.spec_reqs()[r as int].tab@[c]@[k]) {
                (None, None) => true,
                (Some(ob), Some(nb_id)) => {
                    let old_blk = old_m.spec_blocks()[ob as int];
                    let new_blk = post_m.spec_blocks()[nb_id as int];
                    &&& (nb_id as int) < nb
                    &&& new_blk.spec_state() == old_blk.spec_state()
                    &&& new_blk.spec_group() == Some(g2)
                    &&& new_blk.spec_val() == old_blk.spec_val()
                    &&& if old_blk.spec_state() == BlockState::Private {
                        &&& old_m.spec_blocks()[nb_id as int].spec_state() == BlockState::Free
                        &&& new_blk.spec_key().is_none()
                    } else {
                        &&& old_blk.spec_key().is_some()
                        &&& spec_shared_matches(post_m, g2, nb_id, old_blk.spec_key().unwrap().spec_view())
                    }
                }
                _ => false,
            }
        } by {
            assert(post_m.spec_reqs()[r as int].tab@[c]@[k] == post_m.reqs@[r as int].tab@[c]@[k]);
        };
        assert forall|b: int| 0 <= b < nb implies {
            let ob = old_m.spec_blocks()[b];
            let pb = #[trigger] post_m.spec_blocks()[b];
            if ob.spec_state() == BlockState::Free {
                if pb.spec_state() == BlockState::Free {
                    pb == ob
                } else if pb.spec_state() == BlockState::Private {
                    &&& pb.spec_group() == Some(g2)
                    &&& pb.spec_key().is_none()
                    &&& pb.spec_val().len() == old_m.spec_block_size() as int
                    &&& post_m.spec_holds(r as int, b)
                } else {
                    exists|c: int, k: int, src: usize|
                        0 <= c < nc && 0 <= k < ni
                        && old_m.spec_reqs()[r as int].tab@[c]@[k] == Some(src)
                        && (src as int) < nb
                        && old_m.spec_blocks()[src as int].spec_state() == BlockState::Shared
                        && old_m.spec_blocks()[src as int].spec_key().is_some()
                        && !old_m.has_shared_key(g2, old_m.spec_blocks()[src as int].spec_key().unwrap().spec_view())
                        && spec_shared_matches(
                            post_m,
                            g2,
                            b as usize,
                            old_m.spec_blocks()[src as int].spec_key().unwrap().spec_view(),
                        )
                        && pb.spec_val() == old_m.spec_blocks()[src as int].spec_val()
                }
            } else if ob.spec_state() == BlockState::Private && old_m.spec_holds(r as int, b) {
                spec_block_free(pb, old_m.spec_block_size() as nat)
            } else {
                pb == ob
            }
        } by {
            assert(post_m.spec_blocks()[b] == post_m.blocks@[b]);
            assert(old_m.spec_blocks()[b] == old_m.blocks@[b]);
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(40)]
    fn move_group_install_running(
        &mut self,
        r: usize,
        g2: usize,
        new_live: Vec<Option<usize>>,
        new_tab: Vec<Vec<Option<usize>>>,
        pre_live_blocks: Ghost<Seq<Block>>,
        pre_tab_blocks: Ghost<Seq<Block>>,
    )
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            (g2 as int) < old(self).caps@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() == 0,
            g2 != old(self).reqs@[r as int].group,
            Self::spec_move_prepare_ready(
                *old(self),
                r as int,
                g2,
                new_live@,
                new_tab@,
                pre_live_blocks@,
                pre_tab_blocks@,
            ),
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).blocks@ == old(self).blocks@,
            final(self).reqs@.len() == old(self).reqs@.len(),
            forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                final(self).reqs@[r2] == old(self).reqs@[r2],
            final(self).reqs@[r as int].state == RequestState::Running,
            final(self).reqs@[r as int].rec@ == old(self).reqs@[r as int].rec@,
            final(self).reqs@[r as int].n == old(self).reqs@[r as int].n,
            final(self).reqs@[r as int].group == g2,
            final(self).reqs@[r as int].steps@.len() == 0,
            final(self).reqs@[r as int].live@ == new_live@,
            final(self).reqs@[r as int].tab@ == new_tab@,
            forall|b: int| 0 <= b < final(self).blocks@.len()
                && final(self).blocks@[b].state == BlockState::Private
                && old(self).spec_holds(r as int, b) ==>
                forall|rr: int| 0 <= rr < final(self).reqs@.len() ==> !final(self).spec_holds(rr, b),
    {
        let rec_copy = clone_tokens(&self.reqs[r].rec);
        let n = self.reqs[r].n;
        let ghost pre_set = *self;
        self.reqs.set(r, Request {
            state: RequestState::Running,
            rec: rec_copy,
            n,
            group: g2,
            tab: new_tab,
            live: new_live,
            steps: Vec::new(),
        });
        proof {
            reveal(Contexts::spec_move_prepare_ready);
            Self::lemma_same_blocks_preserves_block_count_inv(&pre_set, self);
            assert(self.config_wf()) by {
                assert(self.state_config_wf());
            };
            Self::lemma_move_running_req_inv(&pre_set, self, r as int, g2);
            Self::lemma_move_running_step_inv(&pre_set, self, r as int);
            Self::lemma_move_running_content_inv(&pre_set, self, r as int);
            Self::lemma_move_running_retained_inv(&pre_set, self, r as int);
            Self::lemma_move_running_priv_unique(&pre_set, self, r as int, pre_live_blocks@, pre_tab_blocks@);
            assert forall|b: int| 0 <= b < self.blocks@.len()
                && self.blocks@[b].state == BlockState::Private
                && pre_set.spec_holds(r as int, b)
            implies forall|rr: int| 0 <= rr < self.reqs@.len() ==> !self.spec_holds(rr, b) by {
                assert forall|rr: int| 0 <= rr < self.reqs@.len() implies !self.spec_holds(rr, b) by {
                    if rr == r as int {
                        assert(!self.spec_holds(r as int, b));
                    } else {
                        assert(self.spec_holds(rr, b) == pre_set.spec_holds(rr, b));
                        assert(!pre_set.spec_holds(rr, b)) by {
                            reveal(Contexts::priv_unique);
                        };
                    }
                };
            };
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    fn move_group_running(&mut self, r: usize, g2: usize) -> (res: Option<(Vec<(usize, usize)>, Vec<usize>)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            (g2 as int) < old(self).caps@.len(),
            old(self).reqs@[r as int].state == RequestState::Running,
            old(self).reqs@[r as int].steps@.len() == 0,
            g2 != old(self).reqs@[r as int].group,
        ensures
            final(self).wf(),
            res.is_some() ==> spec_move(*old(self), *final(self), r, g2),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            final(self).reqs@.len() == old(self).reqs@.len(),
            res.is_some() ==> {
                &&& final(self).reqs@[r as int].group == g2
                &&& final(self).reqs@[r as int].state == RequestState::Running
                &&& final(self).reqs@[r as int].n == old(self).reqs@[r as int].n
                &&& forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                    final(self).reqs@[r2] == old(self).reqs@[r2]
            },
    {
        let _nb = self.blocks.len();
        let was_free = snapshot_free_flags(&self.blocks);
        let (new_live, new_tab, pre_live_blocks, pre_tab_blocks) = match self.move_group_prepare(r, g2) {
            Some(v) => v,
            None => return None,
        };
        let copies = collect_move_copies(&self.reqs[r].tab, &new_tab, &self.reqs[r].live, &new_live, &was_free);
        let old_priv = self.collect_private_blocks(r);
        let ghost pre_set = *self;
        self.move_group_install_running(r, g2, new_live, new_tab, pre_live_blocks, pre_tab_blocks);
        let ghost post_set = *self;
        self.free_unheld_list(&old_priv);
        proof {
            Self::lemma_move_running_proves_spec(*old(self), pre_set, post_set, *self, r, g2, old_priv@);
        }
        Some((copies, old_priv))
    }

    pub(super) fn move_group_inner(&mut self, r: usize, g2: usize) -> (res: Option<(usize, Vec<(usize, usize)>, Vec<usize>)>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            (g2 as int) < old(self).caps@.len(),
        ensures
            final(self).wf(),
            res.is_some() ==> spec_move(*old(self), *final(self), r, g2),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            final(self).reqs@.len() == old(self).reqs@.len(),
            res.is_some() ==> {
                // C7 HandoffKeeps: moving a request between groups keeps its state and progress.
                &&& old(self).reqs@[r as int].state != RequestState::Done
                &&& old(self).reqs@[r as int].steps@.len() == 0
                &&& g2 != old(self).reqs@[r as int].group
                &&& final(self).reqs@[r as int].group == g2
                &&& final(self).reqs@[r as int].state == old(self).reqs@[r as int].state
                &&& final(self).reqs@[r as int].n == old(self).reqs@[r as int].n
            },
    {
        let from = self.reqs[r].group;
        if g2 == from || !self.reqs[r].steps.is_empty() || matches!(self.reqs[r].state, RequestState::Done) {
            return None;
        }
        if matches!(self.reqs[r].state, RequestState::Waiting) {
            self.move_group_waiting(r, g2);
            Some((from, Vec::new(), Vec::new()))
        } else {
            match self.move_group_running(r, g2) {
                Some((copies, freed)) => Some((from, copies, freed)),
                None => None,
            }
        }
    }

}

} // verus!
