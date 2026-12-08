//! The verified constructor, the observers and the input handlers of [`Requests`], each
//! performing its `Requests.tla` action when the guard holds and refusing the input
//! otherwise.

// The machine's imports and types.
use super::*;

verus! {

impl Requests {
    /// Verified constructor from a non-empty `Vec<RankId>` and positive `max_in_flight`.
    pub fn from_ranks(ranks_vec: Vec<RankId>, max_in_flight: usize) -> (res: Self)
        requires
            ranks_vec@.len() > 0,
            max_in_flight >= 1,
        ensures
            res.inv(),
            spec_init(res),
            res.max_in_flight_spec() == max_in_flight as nat,
            res.ranks_spec() =~= ranks_vec@.to_set(),
    {
        let mut ranks = RankSet::new();
        let n = ranks_vec.len();
        let mut i: usize = 0;
        while i < n
            invariant
                ranks.wf(),
                0 <= i <= n,
                n == ranks_vec@.len(),
                n > 0,
                i > 0 ==> !ranks.set_view().is_empty(),
                ranks.set_view() =~= ranks_vec@.subrange(0, i as int).to_set(),
            decreases n - i,
        {
            let r = ranks_vec[i];
            let ghost before = ranks.set_view();
            let _ = ranks.insert(r);
            proof {
                assert(ranks.set_view().contains(r));
                assert(!ranks.set_view().is_empty());
                let next = ranks_vec@.subrange(0, i as int + 1);
                assert(next =~= ranks_vec@.subrange(0, i as int).push(r));
                assert forall|x: RankId| next.to_set().contains(x) <==> ranks.set_view().contains(x) by {
                    if next.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < next.len() && next[k] == x;
                        if k < i {
                            assert(ranks_vec@.subrange(0, i as int)[k] == x);
                            assert(ranks_vec@.subrange(0, i as int).to_set().contains(x));
                        }
                    }
                    if ranks.set_view().contains(x) && x != r {
                        assert(before.contains(x));
                        let k = choose|k: int| 0 <= k < i && ranks_vec@.subrange(0, i as int)[k] == x;
                        assert(next[k] == x);
                    }
                    if x == r {
                        assert(next[i as int] == r);
                    }
                };
            }
            i += 1;
        }
        proof {
            assert(ranks_vec@.subrange(0, n as int) =~= ranks_vec@);
        }
        let res = Self {
            ranks,
            max_in_flight,
            records: RecordMap::new(),
            outputs: FifoQueue::new(),
        };
        proof {
            lemma_requests_init_inv(res);
        }
        res
    }

    /// The outputs queued and not yet taken.
    pub(crate) fn queued(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.outputs_spec().len(),
    {
        self.outputs.len()
    }

    /// Maximum concurrent in-flight steps per request.
    pub fn max_in_flight(&self) -> (res: usize)
        ensures
            res as nat == self.max_in_flight_spec(),
    {
        self.max_in_flight
    }

    /// Look up one request record by ID.
    pub fn get(&self, request: RequestId) -> (res: Option<&RequestRecord>)
        requires
            self.wf(),
        ensures
            match res {
                Some(r) => self.records_spec().dom().contains(request)
                    && *r == self.records_spec()[request],
                None => !self.records_spec().dom().contains(request),
            },
    {
        self.records.get(&request)
    }

    /// Every request record held by the daemon.
    pub fn records(&self) -> (res: &RecordMap)
        ensures
            res.map_view() =~= self.records_spec(),
            self.wf() ==> res.wf(),
    {
        &self.records
    }

    pub(super) fn emit(&mut self, output: Output)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).outputs.view() == old(self).outputs.view().push(output),
            final(self).ranks == old(self).ranks,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).records == old(self).records,
    {
        self.outputs.push_back(output);
    }

    /// Refuses the input: nothing changes but the `Rejected` output.
    pub(super) fn reject(&mut self, reason: &'static str)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_refused(*old(self), *final(self)),
            final(self).records == old(self).records,
    {
        self.emit(Output::Rejected { reason });
        proof {
            assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
        }
    }

    pub(super) fn take_admit(&mut self, request: RequestId, prompt: Vec<Token>, seed: u64, stop: Stop)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Admit { request, prompt, seed, stop }),
    {
        let (pos, found) = self.records.find_pos(request);
        if prompt.is_empty() || stop.max_tokens == 0 || found {
            self.reject("empty prompt, zero max_tokens, or duplicate request id");
            return;
        }
        let pending = prompt.len();
        let ghost p_seq = prompt@;
        let ghost stop_g = stop;
        let rec = RequestRecord {
            state: RecordState::Running,
            prompt,
            seed,
            stop,
            generated: Vec::new(),
            rec_pos: 0,
            durable_pos: 0,
            origins: Vec::new(),
            mounted: false,
            ctx_committed: 0,
            steps: Vec::new(),
        };
        self.records.insert_at(pos, request, rec);
        self.emit(Output::Admitted { request, pending });
        proof {
            assert(spec_admit(*old(self), *self, request, p_seq, seed, stop_g));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
                let r = (#[trigger] self.records.entries_spec()[i]).1;
                &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
                &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
            } by {
                if i == pos as int {
                    assert(self.records.entries_spec()[i].1 == rec);
                } else {
                    let oi = if i < pos as int { i } else { i - 1 };
                    assert(self.records.entries_spec()[i] == old(self).records.entries_spec()[oi]);
                }
            };
            assert(self.wf());
        }
    }

    pub(super) fn take_mount(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Mount { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || self.records.entries[pos].1.mounted
            || !self.records.entries[pos].1.steps.is_empty()
        {
            self.reject("request is not mountable");
            return;
        }
        let resume_pos = self.records.entries[pos].1.rec_pos;
        self.records.entries[pos].1.mounted = true;
        self.records.entries[pos].1.ctx_committed = resume_pos;
        self.emit(Output::Mounted {
            request,
            resume_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_mount(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_mapped(&mut self, request: RequestId, prefix: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Mapped { request, prefix }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !self.records.entries[pos].1.steps.is_empty()
            || prefix <= self.records.entries[pos].1.rec_pos
            || prefix >= total
        {
            self.reject("the prefix maps no position a step would compute");
            return;
        }
        self.records.entries[pos].1.rec_pos = prefix;
        self.records.entries[pos].1.ctx_committed = prefix;
        if prefix > self.records.entries[pos].1.durable_pos {
            self.records.entries[pos].1.durable_pos = prefix;
        }
        self.emit(Output::Mapped { request, pos: prefix });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_mapped(*old(self), *self, request, prefix));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_launch(&mut self, request: RequestId, bound: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Launch { request, bound }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;
        let cur_in_flight = self.records.entries[pos].1.in_flight();
        let steps_len = self.records.entries[pos].1.steps.len();
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || steps_len >= self.max_in_flight
            || bound == 0
            || cur_in_flight > usize::MAX - rec_pos
            || bound > usize::MAX - (rec_pos + cur_in_flight)
        {
            self.reject("invalid launch parameters or request state");
            return;
        }
        self.records.entries[pos].1.steps.push(ActiveStep {
            bound,
            ranks_done: RankSet::new(),
            context_committed: false,
            committed: 0,
        });
        self.emit(Output::Launched { request, bound });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_launch(*old(self), *self, request, bound));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_rank_finish(&mut self, request: RequestId, rank: RankId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RankFinish { request, rank }),
    {
        if !self.ranks.contains(rank) {
            self.reject("unknown rank");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !self.records.entries[pos].1.mounted {
            self.reject("request not mounted");
            return;
        }
        let n_steps = self.records.entries[pos].1.steps.len();
        let mut target: usize = n_steps;
        let mut i: usize = 0;
        while i < n_steps
            invariant_except_break
                target == n_steps,
            invariant
                self.inv(),
                0 <= i <= n_steps,
                n_steps == self.records.entries@[pos as int].1.steps@.len(),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@[pos as int].0 == request,
                forall|j: int| 0 <= j < i ==> {
                    let s = #[trigger] self.records.entries@[pos as int].1.steps@[j];
                    s.context_committed || s.ranks_done.set_view().contains(rank)
                },
            ensures
                target <= n_steps,
                target < n_steps ==> {
                    let s = self.records.entries@[pos as int].1.steps@[target as int];
                    &&& !s.context_committed
                    &&& !s.ranks_done.set_view().contains(rank)
                    &&& forall|j: int| 0 <= j < target as int ==> {
                        let sj = #[trigger] self.records.entries@[pos as int].1.steps@[j];
                        sj.context_committed || sj.ranks_done.set_view().contains(rank)
                    }
                },
                target == n_steps ==> forall|j: int| 0 <= j < n_steps ==> {
                    let sj = #[trigger] self.records.entries@[pos as int].1.steps@[j];
                    sj.context_committed || sj.ranks_done.set_view().contains(rank)
                },
            decreases n_steps - i,
        {
            let s = &self.records.entries[pos].1.steps[i];
            if !s.context_committed && !s.ranks_done.contains(rank) {
                target = i;
                break;
            }
            i += 1;
        }
        if target == n_steps {
            self.reject("no uncommitted step awaiting this rank");
            return;
        }
        let _ = self.records.entries[pos].1.steps[target].ranks_done.insert(rank);
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(0 <= target as int && (target as int) < old(self).records_spec()[request].steps@.len());
            assert(spec_rank_finish(*old(self), *self, request, rank));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_context_commit(&mut self, request: RequestId, committed: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::ContextCommit { request, committed }),
    {
        if committed == 0 {
            self.reject("zero commit");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
        {
            self.reject("request is not running and mounted");
            return;
        }
        let n_steps = self.records.entries[pos].1.steps.len();
        let mut target: usize = n_steps;
        let mut i: usize = 0;
        while i < n_steps
            invariant_except_break
                target == n_steps,
            invariant
                self.inv(),
                0 <= i <= n_steps,
                n_steps == self.records.entries@[pos as int].1.steps@.len(),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@[pos as int].0 == request,
                forall|j: int| 0 <= j < i ==>
                    self.records.entries@[pos as int].1.steps@[j].context_committed,
            ensures
                target <= n_steps,
                target < n_steps ==> {
                    &&& !self.records.entries@[pos as int].1.steps@[target as int].context_committed
                    &&& forall|j: int| 0 <= j < target as int ==>
                        self.records.entries@[pos as int].1.steps@[j].context_committed
                },
                target == n_steps ==> forall|j: int| 0 <= j < n_steps ==>
                    self.records.entries@[pos as int].1.steps@[j].context_committed,
            decreases n_steps - i,
        {
            if !self.records.entries[pos].1.steps[i].context_committed {
                target = i;
                break;
            }
            i += 1;
        }
        if target == n_steps {
            self.reject("no uncommitted active step");
            return;
        }
        let all_ranks_done = self.records.entries[pos].1.steps[target].ranks_done.eq_set(&self.ranks);
        let step_bound = self.records.entries[pos].1.steps[target].bound;
        if !all_ranks_done || committed > step_bound {
            proof {
                // The guard's step is the oldest uncommitted one, which is `target`.
                let steps = old(self).records_spec()[request].steps@;
                if spec_context_commit_guard(*old(self), request, committed) {
                    let idx = choose|idx: int| {
                        &&& 0 <= idx < steps.len()
                        &&& !steps[idx].context_committed
                        &&& (forall|j: int| 0 <= j < idx ==> steps[j].context_committed)
                        &&& steps[idx].ranks_done.set_view() =~= old(self).ranks_spec()
                        &&& committed <= steps[idx].bound
                    };
                    if idx < target as int {
                        assert(steps[idx].context_committed);
                    } else if idx > target as int {
                        assert(steps[target as int].context_committed);
                    }
                    assert(idx == target as int);
                }
            }
            self.reject("not all ranks finished or commit exceeds bound");
            return;
        }
        proof {
            let old_steps = self.records.entries@[pos as int].1.steps@;
            let updated_step = ActiveStep {
                committed,
                context_committed: true,
                ..old_steps[target as int]
            };
            let upd = old_steps.update(target as int, updated_step);
            lemma_in_flight_sum_update(old_steps, target as int, updated_step);
            lemma_committed_sum_update(old_steps, target as int, updated_step);
            assert forall|k: int| 0 <= k < upd.len() implies upd[k].committed <= upd[k].bound by {};
            lemma_committed_le_in_flight(upd);
            assert(self.records.entries@[pos as int].1.ctx_committed as nat + committed as nat
                <= usize::MAX as nat);
        }
        let new_pos = self.records.entries[pos].1.ctx_committed + committed;
        self.records.entries[pos].1.ctx_committed = new_pos;
        if new_pos > self.records.entries[pos].1.durable_pos {
            self.records.entries[pos].1.durable_pos = new_pos;
        }
        self.records.entries[pos].1.steps[target].context_committed = true;
        self.records.entries[pos].1.steps[target].committed = committed;
        self.emit(Output::ContextCommitted {
            request,
            pos: new_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_context_commit(*old(self), *self, request, committed));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    /// The first of `tokens`, appended to `generated` generated tokens, that meets a stop fact.
    pub(super) fn first_stop(stop: &Stop, generated: usize, tokens: &Vec<Token>) -> (res: Option<usize>)
        requires
            generated as nat + tokens@.len() <= usize::MAX as nat,
        ensures
            match res {
                Some(j) => {
                    &&& j < tokens@.len()
                    &&& spec_stop_fact(*stop, (generated + j + 1) as nat, tokens@[j as int])
                    &&& forall|k: int| 0 <= k < j ==>
                        !spec_stop_fact(*stop, (generated + k + 1) as nat, #[trigger] tokens@[k])
                }
                None => forall|k: int| 0 <= k < tokens@.len() ==>
                    !spec_stop_fact(*stop, (generated + k + 1) as nat, #[trigger] tokens@[k]),
            },
    {
        let n = tokens.len();
        let mut j: usize = 0;
        while j < n
            invariant
                0 <= j <= n,
                n == tokens@.len(),
                generated as nat + n <= usize::MAX as nat,
                forall|k: int| 0 <= k < j ==>
                    !spec_stop_fact(*stop, (generated + k + 1) as nat, #[trigger] tokens@[k]),
            decreases n - j,
        {
            if stops_at(stop, generated + j + 1, tokens[j]) {
                return Some(j);
            }
            j += 1;
        }
        None
    }

    /// Commits a prefill-only head step (`new_rec_pos < total`, empty `tokens`).
    fn commit_prefill_step(&mut self, pos: usize, request: RequestId, new_rec_pos: usize)
        requires
            old(self).inv(),
            (pos as int) < old(self).records.entries@.len(),
            old(self).records.entries@[pos as int].0 == request,
            ({
                let r = old(self).records.entries@[pos as int].1;
                &&& r.state == RecordState::Running
                &&& r.mounted
                &&& r.steps@.len() >= 1
                &&& r.steps@[0].context_committed
                &&& new_rec_pos as nat == r.rec_pos as nat + r.steps@[0].committed as nat
                &&& (new_rec_pos as nat) < r.total_len_spec()
            }),
        ensures
            final(self).inv(),
            spec_record_commit_tokens(*old(self), *final(self), request, Seq::empty()),
            spec_emits(*old(self), *final(self), Output::PosCommitted { request, pos: new_rec_pos }),
    {
        let _ = self.records.entries[pos].1.steps.remove(0);
        self.records.entries[pos].1.rec_pos = new_rec_pos;
        self.emit(Output::PosCommitted {
            request,
            pos: new_rec_pos,
        });
        proof {
            let ghost toks: Seq<Token> = Seq::empty();
            old(self).records.lemma_map_view_spec();
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(self.records.entries@[pos as int].1.steps@
                =~= old(self).records.entries@[pos as int].1.steps@.subrange(
                    1,
                    old(self).records.entries@[pos as int].1.steps@.len() as int,
                ));
            assert(!spec_tokens_stop(
                old(self).records_spec()[request].stop,
                old(self).records_spec()[request].generated@,
                toks,
            ));
            assert(spec_record_commit_tokens(*old(self), *self, request, toks));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    /// Appends the first `keep` tokens of `tokens` with provenance from `ranks_done` to record `pos`.
    fn append_committed_tokens(
        &mut self,
        pos: usize,
        request: RequestId,
        tokens: &Vec<Token>,
        keep: usize,
        ranks_done: &RankSet,
    )
        requires
            (pos as int) < old(self).records.entries@.len(),
            keep <= tokens@.len(),
            ranks_done.wf(),
        ensures
            final(self).ranks == old(self).ranks,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).outputs == old(self).outputs,
            final(self).records.entries@.len() == old(self).records.entries@.len(),
            forall|j: int| 0 <= j < old(self).records.entries@.len() && j != pos as int ==>
                final(self).records.entries@[j] == old(self).records.entries@[j],
            ({
                let o = old(self).records.entries@[pos as int].1;
                let n = final(self).records.entries@[pos as int].1;
                &&& final(self).records.entries@[pos as int].0 == old(self).records.entries@[pos as int].0
                &&& n.state == o.state
                &&& n.prompt@ == o.prompt@
                &&& n.seed == o.seed
                &&& n.stop == o.stop
                &&& n.rec_pos == o.rec_pos
                &&& n.durable_pos == o.durable_pos
                &&& n.mounted == o.mounted
                &&& n.ctx_committed == o.ctx_committed
                &&& n.steps@ == o.steps@
                &&& n.generated@ =~= o.generated@ + tokens@.subrange(0, keep as int)
                &&& n.origins@.len() == o.origins@.len() + keep as int
                &&& (forall|j: int| 0 <= j < o.origins@.len() ==> n.origins@[j] == o.origins@[j])
                &&& (forall|j: int| o.origins@.len() <= j < n.origins@.len() ==> {
                    let orig = #[trigger] n.origins@[j];
                    &&& orig.request == request
                    &&& orig.ranks.wf()
                    &&& orig.ranks.set_view() =~= ranks_done.set_view()
                })
            }),
    {
        let ghost orig_orig_len = self.records.entries@[pos as int].1.origins@.len();
        let mut idx: usize = 0;
        while idx < keep
            invariant
                0 <= idx <= keep <= tokens@.len(),
                ranks_done.wf(),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@.len() == old(self).records.entries@.len(),
                forall|j: int| 0 <= j < self.records.entries@.len() && j != pos as int ==>
                    self.records.entries@[j] == old(self).records.entries@[j],
                self.records.entries@[pos as int].0 == old(self).records.entries@[pos as int].0,
                self.records.entries@[pos as int].1.state == old(self).records.entries@[pos as int].1.state,
                self.records.entries@[pos as int].1.prompt@ == old(self).records.entries@[pos as int].1.prompt@,
                self.records.entries@[pos as int].1.seed == old(self).records.entries@[pos as int].1.seed,
                self.records.entries@[pos as int].1.stop == old(self).records.entries@[pos as int].1.stop,
                self.records.entries@[pos as int].1.rec_pos == old(self).records.entries@[pos as int].1.rec_pos,
                self.records.entries@[pos as int].1.durable_pos == old(self).records.entries@[pos as int].1.durable_pos,
                self.records.entries@[pos as int].1.mounted == old(self).records.entries@[pos as int].1.mounted,
                self.records.entries@[pos as int].1.ctx_committed == old(self).records.entries@[pos as int].1.ctx_committed,
                self.records.entries@[pos as int].1.steps@ == old(self).records.entries@[pos as int].1.steps@,
                orig_orig_len == old(self).records.entries@[pos as int].1.origins@.len(),
                self.records.entries@[pos as int].1.generated@
                    =~= old(self).records.entries@[pos as int].1.generated@ + tokens@.subrange(0, idx as int),
                self.records.entries@[pos as int].1.origins@.len() == orig_orig_len + idx as int,
                forall|j: int| 0 <= j < orig_orig_len ==>
                    self.records.entries@[pos as int].1.origins@[j]
                        == old(self).records.entries@[pos as int].1.origins@[j],
                forall|j: int| orig_orig_len <= j < self.records.entries@[pos as int].1.origins@.len() ==> {
                    let orig = #[trigger] self.records.entries@[pos as int].1.origins@[j];
                    &&& orig.request == request
                    &&& orig.ranks.wf()
                    &&& orig.ranks.set_view() =~= ranks_done.set_view()
                },
                self.ranks == old(self).ranks,
                self.max_in_flight == old(self).max_in_flight,
                self.outputs == old(self).outputs,
            decreases keep - idx,
        {
            let tok = tokens[idx];
            self.records.entries[pos].1.generated.push(tok);
            let ranks_copy = ranks_done.clone_set();
            self.records.entries[pos].1.origins.push(TokenOrigin {
                request,
                ranks: ranks_copy,
            });
            proof {
                assert(tokens@.subrange(0, (idx as int) + 1)
                    =~= tokens@.subrange(0, idx as int).push(tok));
            }
            idx += 1;
        }
    }

    /// Commits a decode step where no token meets a stop fact (zero `kept` allocation).
    fn commit_tokens_continue(
        &mut self,
        pos: usize,
        request: RequestId,
        tokens: Vec<Token>,
        new_rec_pos: usize,
    )
        requires
            old(self).inv(),
            (pos as int) < old(self).records.entries@.len(),
            old(self).records.entries@[pos as int].0 == request,
            ({
                let r = old(self).records.entries@[pos as int].1;
                &&& r.state == RecordState::Running
                &&& r.mounted
                &&& r.steps@.len() >= 1
                &&& r.steps@[0].context_committed
                &&& new_rec_pos as nat == r.rec_pos as nat + r.steps@[0].committed as nat
                &&& (new_rec_pos as nat) >= r.total_len_spec()
                &&& new_rec_pos < usize::MAX
                &&& tokens@.len() == (new_rec_pos as nat - r.total_len_spec() + 1)
                &&& forall|k: int| 0 <= k < tokens@.len() ==>
                    !spec_stop_fact(r.stop, (r.generated@.len() + k + 1) as nat, #[trigger] tokens@[k])
            }),
        ensures
            final(self).inv(),
            !spec_tokens_stop(old(self).records_spec()[request].stop, old(self).records_spec()[request].generated@, tokens@),
            spec_record_commit_tokens(*old(self), *final(self), request, tokens@),
            final(self).outputs_spec().len() == old(self).outputs_spec().len() + 1,
            final(self).outputs_spec().drop_last() == old(self).outputs_spec(),
            spec_is_tokens_committed(final(self).outputs_spec().last(), request, tokens@, new_rec_pos),
    {
        let ghost pre = *self;
        let ghost old_r = pre.records_spec()[request];
        let ghost orig_orig_len = pre.records.entries@[pos as int].1.origins@.len();
        let ghost toks_seq = tokens@;
        let step = self.records.entries[pos].1.steps.remove(0);
        let keep = tokens.len();
        self.append_committed_tokens(pos, request, &tokens, keep, &step.ranks_done);
        self.records.entries[pos].1.rec_pos = new_rec_pos;
        self.emit(Output::TokensCommitted {
            request,
            tokens,
            pos: new_rec_pos,
        });
        proof {
            pre.records.lemma_map_view_spec();
            assert(old_r == pre.records.entries@[pos as int].1);
            assert(toks_seq.subrange(0, toks_seq.len() as int) =~= toks_seq);
            assert forall|k: int| 0 <= k < toks_seq.len() implies
                !spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, k)
            by {
                assert((old_r.generated@ + toks_seq)[old_r.generated@.len() + k] == toks_seq[k]);
            };
            assert(!spec_tokens_stop(old_r.stop, old_r.generated@, toks_seq));
            RecordMap::lemma_update_at_preserves_map(&pre.records, &self.records, pos as int);
            assert(self.records.entries@[pos as int].1.steps@
                =~= pre.records.entries@[pos as int].1.steps@.subrange(
                    1,
                    pre.records.entries@[pos as int].1.steps@.len() as int,
                ));
            assert(spec_record_commit_tokens(pre, *self, request, toks_seq));
            lemma_requests_next_preserves_inv(pre, *self);
            self.lemma_wf_after_append(pre, pos as int, orig_orig_len as int);
            assert(self.outputs_spec().drop_last() =~= pre.outputs_spec());
        }
    }

    /// Commits a decode step where token `stop_idx` is the first to meet a stop fact.
    fn commit_tokens_stop(
        &mut self,
        pos: usize,
        request: RequestId,
        tokens: Vec<Token>,
        total: usize,
        stop_idx: usize,
    )
        requires
            old(self).inv(),
            (pos as int) < old(self).records.entries@.len(),
            old(self).records.entries@[pos as int].0 == request,
            ({
                let r = old(self).records.entries@[pos as int].1;
                let new_rec_pos = r.rec_pos as nat + r.steps@[0].committed as nat;
                &&& r.state == RecordState::Running
                &&& r.mounted
                &&& r.steps@.len() >= 1
                &&& r.steps@[0].context_committed
                &&& total as nat == r.total_len_spec()
                &&& new_rec_pos >= total as nat
                &&& new_rec_pos < usize::MAX as nat
                &&& tokens@.len() == (new_rec_pos - total as nat + 1)
                &&& (stop_idx as int) < tokens@.len()
                &&& spec_stop_fact(r.stop, (r.generated@.len() + stop_idx + 1) as nat, tokens@[stop_idx as int])
                &&& forall|k: int| 0 <= k < stop_idx ==>
                    !spec_stop_fact(r.stop, (r.generated@.len() + k + 1) as nat, #[trigger] tokens@[k])
            }),
        ensures
            final(self).inv(),
            spec_tokens_stop(old(self).records_spec()[request].stop, old(self).records_spec()[request].generated@, tokens@),
            spec_record_stop(*old(self), *final(self), request, tokens@),
            ({
                let n = old(self).outputs_spec().len() as int;
                let old_r = old(self).records_spec()[request];
                let new_r = final(self).records_spec()[request];
                &&& final(self).outputs_spec().len() == n + 2
                &&& final(self).outputs_spec().subrange(0, n) == old(self).outputs_spec()
                &&& spec_is_tokens_committed(
                    final(self).outputs_spec()[n],
                    request,
                    new_r.generated@.subrange(old_r.generated@.len() as int, new_r.generated@.len() as int),
                    new_r.rec_pos,
                )
                &&& final(self).outputs_spec()[n + 1] == Output::Stopped { request, pos: new_r.rec_pos }
            }),
    {
        let ghost pre = *self;
        let ghost old_r = pre.records_spec()[request];
        let ghost orig_orig_len = pre.records.entries@[pos as int].1.origins@.len();
        let ghost toks_seq = tokens@;
        let keep = stop_idx + 1;
        let step = self.records.entries[pos].1.steps.remove(0);
        self.append_committed_tokens(pos, request, &tokens, keep, &step.ranks_done);
        let mut kept: Vec<Token> = Vec::with_capacity(keep);
        let mut idx: usize = 0;
        while idx < keep
            invariant
                0 <= idx <= keep <= tokens@.len(),
                tokens@ == toks_seq,
                kept@ =~= toks_seq.subrange(0, idx as int),
            decreases keep - idx,
        {
            kept.push(tokens[idx]);
            proof {
                assert(toks_seq.subrange(0, (idx as int) + 1)
                    =~= toks_seq.subrange(0, idx as int).push(toks_seq[idx as int]));
            }
            idx += 1;
        }
        let stop_pos = total + stop_idx;
        self.records.entries[pos].1.rec_pos = stop_pos;
        self.records.entries[pos].1.state = RecordState::Done;
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.steps = Vec::new();
        self.emit(Output::TokensCommitted {
            request,
            tokens: kept,
            pos: stop_pos,
        });
        self.emit(Output::Stopped {
            request,
            pos: stop_pos,
        });
        proof {
            pre.records.lemma_map_view_spec();
            assert(old_r == pre.records.entries@[pos as int].1);
            assert forall|k: int| 0 <= k < toks_seq.len() implies
                spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, k)
                    == spec_stop_fact(old_r.stop, (old_r.generated@.len() + k + 1) as nat, toks_seq[k])
            by {
                assert((old_r.generated@ + toks_seq)[old_r.generated@.len() + k] == toks_seq[k]);
            };
            RecordMap::lemma_update_at_preserves_map(&pre.records, &self.records, pos as int);
            let new_r = self.records_spec()[request];
            assert(new_r.generated@ =~= old_r.generated@ + toks_seq.subrange(0, stop_idx as int + 1));
            assert(spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, stop_idx as int));
            assert(spec_tokens_stop(old_r.stop, old_r.generated@, toks_seq));
            assert(spec_record_stop(pre, *self, request, toks_seq));
            lemma_requests_next_preserves_inv(pre, *self);
            self.lemma_wf_after_append(pre, pos as int, orig_orig_len as int);
            assert(new_r.generated@.subrange(old_r.generated@.len() as int, new_r.generated@.len() as int)
                =~= kept@);
            let n = pre.outputs_spec().len() as int;
            assert(self.outputs_spec().subrange(0, n) =~= pre.outputs_spec());
        }
    }

    pub(super) fn take_record_commit_tokens(
        &mut self,
        request: RequestId,
        tokens: Vec<Token>,
        _named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RecordCommitTokens { request, tokens, named_outputs: _named_outputs }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.steps.is_empty()
            || !self.records.entries[pos].1.steps[0].context_committed
        {
            self.reject("head step is not context-committed");
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        let old_rec_pos = self.records.entries[pos].1.rec_pos;
        let head_committed = self.records.entries[pos].1.steps[0].committed;
        proof {
            lemma_in_flight_sum_tail(self.records.entries@[pos as int].1.steps@);
            assert(old_rec_pos as nat + head_committed as nat <= usize::MAX as nat);
        }
        let new_rec_pos = old_rec_pos + head_committed;
        if new_rec_pos < total {
            if !tokens.is_empty() {
                self.reject("unexpected tokens before reaching total_len");
                return;
            }
            self.commit_prefill_step(pos, request, new_rec_pos);
            return;
        }
        if new_rec_pos == usize::MAX {
            self.reject("token sequence length overflow");
            return;
        }
        let expected_tokens = (new_rec_pos - total) + 1;
        if tokens.len() != expected_tokens {
            self.reject("committed token count does not match step advance");
            return;
        }

        // The record ends at the first committed token that meets a stop fact.
        let generated_len = self.records.entries[pos].1.generated.len();
        let first = Self::first_stop(&self.records.entries[pos].1.stop, generated_len, &tokens);
        match first {
            None => self.commit_tokens_continue(pos, request, tokens, new_rec_pos),
            Some(stop_idx) => self.commit_tokens_stop(pos, request, tokens, total, stop_idx),
        }
    }

    /// The record at `pos` gained tokens with full provenance and kept no step it did not have:
    /// the collections stay well-formed.
    pub(super) proof fn lemma_wf_after_append(&self, pre: Requests, pos: int, orig_orig_len: int)
        requires
            pre.wf(),
            self.ranks == pre.ranks,
            self.outputs.wf(),
            self.records.wf(),
            0 <= pos < self.records.entries@.len(),
            self.records.entries@.len() == pre.records.entries@.len(),
            forall|j: int| 0 <= j < self.records.entries@.len() && j != pos ==>
                self.records.entries@[j] == pre.records.entries@[j],
            orig_orig_len == pre.records.entries@[pos].1.origins@.len(),
            orig_orig_len <= self.records.entries@[pos].1.origins@.len(),
            forall|j: int| 0 <= j < orig_orig_len ==>
                self.records.entries@[pos].1.origins@[j] == pre.records.entries@[pos].1.origins@[j],
            forall|j: int| orig_orig_len <= j < self.records.entries@[pos].1.origins@.len() ==>
                (#[trigger] self.records.entries@[pos].1.origins@[j]).ranks.wf(),
            pre.records.entries@[pos].1.steps@.len() >= 1,
            self.records.entries@[pos].1.steps@.len() == 0
                || self.records.entries@[pos].1.steps@
                    =~= pre.records.entries@[pos].1.steps@.subrange(1, pre.records.entries@[pos].1.steps@.len() as int),
        ensures
            self.wf(),
    {
        assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
            let r = (#[trigger] self.records.entries_spec()[i]).1;
            &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
            &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
        } by {
            if i == pos {
                let r = self.records.entries@[pos].1;
                let o = pre.records.entries@[pos].1;
                assert forall|k: int| 0 <= k < r.origins@.len() implies r.origins@[k].ranks.wf() by {
                    if k < orig_orig_len {
                        assert(r.origins@[k] == o.origins@[k]);
                    }
                };
                assert forall|k: int| 0 <= k < r.steps@.len() implies r.steps@[k].ranks_done.wf() by {
                    assert(r.steps@.len() > 0);
                    assert(r.steps@ =~= o.steps@.subrange(1, o.steps@.len() as int));
                    assert(r.steps@[k] == o.steps@[k + 1]);
                };
            }
        };
    }

    pub(super) fn take_record_finish(
        &mut self,
        request: RequestId,
        _named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RecordFinish { request, named_outputs: _named_outputs }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.steps.is_empty()
            || !self.records.entries[pos].1.steps[0].context_committed
            || self.records.entries[pos].1.generated.is_empty()
        {
            self.reject("cannot finish request before committing final step");
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        let old_rec_pos = self.records.entries[pos].1.rec_pos;
        let head_committed = self.records.entries[pos].1.steps[0].committed;
        proof {
            lemma_in_flight_sum_tail(self.records.entries@[pos as int].1.steps@);
            assert(old_rec_pos as nat + head_committed as nat <= usize::MAX as nat);
        }
        let new_rec_pos = old_rec_pos + head_committed;
        if new_rec_pos != total {
            self.reject("final step committed position does not match total_len");
            return;
        }
        self.records.entries[pos].1.rec_pos = new_rec_pos;
        self.records.entries[pos].1.state = RecordState::Done;
        self.records.entries[pos].1.steps = Vec::new();
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.emit(Output::Finished {
            request,
            pos: new_rec_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_record_finish(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_discard(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Discard { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running) {
            self.reject("request is not running");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;
        self.records.entries[pos].1.state = RecordState::Done;
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.steps = Vec::new();
        self.emit(Output::Discarded {
            request,
            pos: rec_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_discard(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_preempt(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Preempt { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.steps.len() > 0
        {
            self.reject("request is not mounted, running and idle");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;

        // The engine released the positions its contexts held: the record reaches none.
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.rec_pos = 0;
        self.records.entries[pos].1.durable_pos = 0;
        self.emit(Output::Preempted { request, pos: rec_pos });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_preempt(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_lose(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Lose { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
        {
            self.reject("request is not mounted and running");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;

        // The steps in flight are dropped with the group that computed them; the record keeps
        // the positions it committed.
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.steps = Vec::new();
        self.emit(Output::Lost { request, pos: rec_pos });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_lose(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    pub(super) fn take_forget(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Forget { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Done) {
            self.reject("request has not ended");
            return;
        }
        self.records.remove_at(pos);
        self.emit(Output::Forgotten { request });
        proof {
            assert(spec_forget(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
                let r = (#[trigger] self.records.entries_spec()[i]).1;
                &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
                &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
            } by {
                let oi = if i < pos as int { i } else { i + 1 };
                assert(self.records.entries_spec()[i] == old(self).records.entries_spec()[oi]);
            };
            assert(self.wf());
        }
    }
}

} // verus!
