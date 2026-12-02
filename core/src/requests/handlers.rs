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
            engine_alive: true,
            engine_gen: 0,
            loss_count: 0,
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

    /// Whether an engine process is currently alive.
    pub fn engine_alive(&self) -> (res: bool)
        ensures
            res == self.engine_alive_spec(),
    {
        self.engine_alive
    }

    /// Generation number of the active engine (increments on each restart).
    pub fn engine_gen(&self) -> (res: u64)
        ensures
            res == self.engine_gen_spec(),
    {
        self.engine_gen
    }

    /// Number of engine losses survived.
    pub fn loss_count(&self) -> (res: u64)
        ensures
            res == self.loss_count_spec(),
    {
        self.loss_count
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

    /// Running requests not yet mounted on the active engine, in ascending `RequestId` order.
    pub fn unmounted_running(&self) -> (res: Vec<RequestId>)
        requires
            self.wf(),
        ensures
            forall|k: int| 0 <= k < res@.len() ==> {
                let id = #[trigger] res@[k];
                &&& self.records_spec().dom().contains(id)
                &&& self.records_spec()[id].state == RecordState::Running
                &&& !self.records_spec()[id].mounted
            },
    {
        proof {
            self.records.lemma_map_view_spec();
        }
        let mut out = Vec::new();
        let n = self.records.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.records.entries@.len(),
                forall|k: int| 0 <= k < out@.len() ==> {
                    let id = #[trigger] out@[k];
                    &&& self.records_spec().dom().contains(id)
                    &&& self.records_spec()[id].state == RecordState::Running
                    &&& !self.records_spec()[id].mounted
                },
            decreases n - i,
        {
            let id = self.records.entries[i].0;
            let rec = &self.records.entries[i].1;
            if matches!(rec.state, RecordState::Running) && !rec.mounted {
                proof {
                    self.records.lemma_map_view_spec();
                }
                out.push(id);
            }
            i += 1;
        }
        out
    }

    pub(super) fn emit(&mut self, output: Output)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).outputs.view() == old(self).outputs.view().push(output),
            final(self).ranks == old(self).ranks,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).engine_alive == old(self).engine_alive,
            final(self).engine_gen == old(self).engine_gen,
            final(self).loss_count == old(self).loss_count,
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
        if prompt.is_empty() || found {
            self.reject("empty prompt or duplicate request id");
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
            named_outputs: NamedOutputs::new(),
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
                &&& r.named_outputs.wf()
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
        if !self.engine_alive {
            self.reject("engine is not alive");
            return;
        }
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
        let after_loss = self.loss_count > 0;
        self.emit(Output::Mounted {
            request,
            resume_pos,
            after_loss,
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
        if !self.engine_alive {
            self.reject("engine is not alive");
            return;
        }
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
        if !self.engine_alive {
            self.reject("engine is not alive");
            return;
        }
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
        let engine_gen = self.engine_gen;
        self.records.entries[pos].1.steps.push(ActiveStep {
            engine_gen,
            bound,
            ranks_done: RankSet::new(),
            context_committed: false,
            committed: 0,
        });
        self.emit(Output::Launched {
            request,
            engine_gen,
            bound,
        });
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
        if !self.engine_alive || !self.ranks.contains(rank) {
            self.reject("engine not alive or unknown rank");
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
        if !self.engine_alive || committed == 0 {
            self.reject("engine not alive or zero commit");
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

    #[verifier::spinoff_prover]
    #[verifier::rlimit(120)]
    pub(super) fn take_record_commit_tokens(
        &mut self,
        request: RequestId,
        tokens: Vec<Token>,
        named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RecordCommitTokens { request, tokens, named_outputs }),
    {
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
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
            let _ = self.records.entries[pos].1.steps.remove(0);
            self.records.entries[pos].1.rec_pos = new_rec_pos;
            self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
            self.emit(Output::PosCommitted {
                request,
                pos: new_rec_pos,
            });
            proof {
                let ghost toks: Seq<Token> = Seq::empty();
                assert(tokens@ =~= toks);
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
        let keep = match first {
            Some(j) => j + 1,
            None => tokens.len(),
        };

        let step = self.records.entries[pos].1.steps.remove(0);
        let ghost toks_seq = tokens@;
        let ghost orig_gen_len = self.records.entries@[pos as int].1.generated@.len();
        let ghost orig_orig_len = self.records.entries@[pos as int].1.origins@.len();
        let mut kept: Vec<Token> = Vec::new();
        let mut idx: usize = 0;
        while idx < keep
            invariant
                0 <= idx <= keep,
                keep <= tokens@.len(),
                tokens@ == toks_seq,
                kept@ =~= toks_seq.subrange(0, idx as int),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@.len() == old(self).records.entries@.len(),
                forall|j: int| 0 <= j < self.records.entries@.len() && j != pos as int ==>
                    self.records.entries@[j] == old(self).records.entries@[j],
                self.records.entries@[pos as int].0 == request,
                self.records.entries@[pos as int].1.state == old(self).records.entries@[pos as int].1.state,
                self.records.entries@[pos as int].1.prompt@ == old(self).records.entries@[pos as int].1.prompt@,
                self.records.entries@[pos as int].1.seed == old(self).records.entries@[pos as int].1.seed,
                self.records.entries@[pos as int].1.stop == old(self).records.entries@[pos as int].1.stop,
                self.records.entries@[pos as int].1.rec_pos == old_rec_pos,
                self.records.entries@[pos as int].1.durable_pos == old(self).records.entries@[pos as int].1.durable_pos,
                self.records.entries@[pos as int].1.mounted == old(self).records.entries@[pos as int].1.mounted,
                self.records.entries@[pos as int].1.ctx_committed == old(self).records.entries@[pos as int].1.ctx_committed,
                self.records.entries@[pos as int].1.named_outputs.wf(),
                self.records.entries@[pos as int].1.steps@
                    =~= old(self).records.entries@[pos as int].1.steps@.subrange(
                        1,
                        old(self).records.entries@[pos as int].1.steps@.len() as int,
                    ),
                step == old(self).records.entries@[pos as int].1.steps@[0],
                step.ranks_done.wf(),
                orig_gen_len == old(self).records.entries@[pos as int].1.generated@.len(),
                orig_orig_len == old(self).records.entries@[pos as int].1.origins@.len(),
                self.records.entries@[pos as int].1.generated@
                    =~= old(self).records.entries@[pos as int].1.generated@ + toks_seq.subrange(0, idx as int),
                self.records.entries@[pos as int].1.origins@.len() == orig_orig_len + idx as int,
                forall|j: int| 0 <= j < orig_orig_len ==>
                    self.records.entries@[pos as int].1.origins@[j]
                        == old(self).records.entries@[pos as int].1.origins@[j],
                forall|j: int| orig_orig_len <= j < self.records.entries@[pos as int].1.origins@.len() ==> {
                    let orig = #[trigger] self.records.entries@[pos as int].1.origins@[j];
                    &&& orig.engine_gen == step.engine_gen
                    &&& orig.request == request
                    &&& orig.ranks.wf()
                    &&& orig.ranks.set_view() =~= step.ranks_done.set_view()
                },
                self.ranks == old(self).ranks,
                self.max_in_flight == old(self).max_in_flight,
                self.engine_alive == old(self).engine_alive,
                self.engine_gen == old(self).engine_gen,
                self.loss_count == old(self).loss_count,
                self.outputs == old(self).outputs,
            decreases keep - idx,
        {
            let tok = tokens[idx];
            self.records.entries[pos].1.generated.push(tok);
            kept.push(tok);
            let ranks_copy = step.ranks_done.clone_set();
            self.records.entries[pos].1.origins.push(TokenOrigin {
                engine_gen: step.engine_gen,
                request,
                ranks: ranks_copy,
            });
            proof {
                assert(toks_seq.subrange(0, (idx as int) + 1)
                    =~= toks_seq.subrange(0, idx as int).push(tok));
            }
            idx += 1;
        }
        self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
        let after_loss = self.loss_count > 0;
        let ghost old_r = old(self).records_spec()[request];
        proof {
            // The positions and the stop facts as the specification states them.
            assert(old_r == old(self).records.entries@[pos as int].1);
            assert(old_r.total_len_spec() == total as nat);
            assert forall|k: int| 0 <= k < toks_seq.len() implies
                spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, k)
                    == spec_stop_fact(old_r.stop, (generated_len + k + 1) as nat, toks_seq[k])
            by {
                assert((old_r.generated@ + toks_seq)[old_r.generated@.len() + k] == toks_seq[k]);
            };
        }
        match first {
            None => {
                self.records.entries[pos].1.rec_pos = new_rec_pos;
                self.emit(Output::TokensCommitted {
                    request,
                    tokens,
                    pos: new_rec_pos,
                    after_loss,
                });
                proof {
                    assert(toks_seq.subrange(0, toks_seq.len() as int) =~= toks_seq);
                    RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
                    assert(!spec_tokens_stop(old_r.stop, old_r.generated@, toks_seq));
                    assert(spec_record_commit_tokens(*old(self), *self, request, toks_seq));
                    lemma_requests_next_preserves_inv(*old(self), *self);
                    self.lemma_wf_after_append(*old(self), pos as int, orig_orig_len as int);
                    assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
                }
            }
            Some(j) => {
                let stop_pos = total + j;
                self.records.entries[pos].1.rec_pos = stop_pos;
                self.records.entries[pos].1.state = RecordState::Done;
                self.records.entries[pos].1.mounted = false;
                self.records.entries[pos].1.ctx_committed = 0;
                self.records.entries[pos].1.steps = Vec::new();
                self.emit(Output::TokensCommitted {
                    request,
                    tokens: kept,
                    pos: stop_pos,
                    after_loss,
                });
                self.emit(Output::Stopped {
                    request,
                    pos: stop_pos,
                    after_loss,
                });
                proof {
                    RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
                    let new_r = self.records_spec()[request];
                    assert(new_r.generated@ =~= old_r.generated@ + toks_seq.subrange(0, j as int + 1));
                    assert(spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, j as int));
                    assert(spec_tokens_stop(old_r.stop, old_r.generated@, toks_seq));
                    assert(spec_record_stop(*old(self), *self, request, toks_seq));
                    lemma_requests_next_preserves_inv(*old(self), *self);
                    self.lemma_wf_after_append(*old(self), pos as int, orig_orig_len as int);
                    assert(new_r.generated@.subrange(old_r.generated@.len() as int, new_r.generated@.len() as int)
                        =~= kept@);
                    let n = old(self).outputs_spec().len() as int;
                    assert(self.outputs_spec().subrange(0, n) =~= old(self).outputs_spec());
                }
            }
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
            self.records.entries@[pos].1.named_outputs.wf(),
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
            &&& r.named_outputs.wf()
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
        named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RecordFinish { request, named_outputs }),
    {
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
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
        self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
        let after_loss = self.loss_count > 0;
        self.emit(Output::Finished {
            request,
            pos: new_rec_pos,
            after_loss,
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
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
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
        if !self.engine_alive {
            self.reject("engine not alive");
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
            self.reject("request is not mounted and running");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;

        // The steps in flight are dropped with the group that computed them; the record keeps
        // the positions it committed.
        if self.loss_count < u64::MAX {
            self.loss_count = self.loss_count + 1;
        }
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
                &&& r.named_outputs.wf()
                &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
                &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
            } by {
                let oi = if i < pos as int { i } else { i + 1 };
                assert(self.records.entries_spec()[i] == old(self).records.entries_spec()[oi]);
            };
            assert(self.wf());
        }
    }

    pub(super) fn take_lose_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::LoseEngine),
    {
        if !self.engine_alive || self.loss_count == u64::MAX {
            self.reject("engine already dead");
            return;
        }
        self.engine_alive = false;
        self.loss_count += 1;
        let mut resumable = Vec::new();
        let n = self.records.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == old(self).records.entries@.len(),
                self.records.entries@.len() == n,
                self.ranks == old(self).ranks,
                self.max_in_flight == old(self).max_in_flight,
                self.outputs == old(self).outputs,
                !self.engine_alive,
                self.loss_count == old(self).loss_count + 1,
                self.engine_gen == old(self).engine_gen,
                forall|k: int| 0 <= k < n ==>
                    self.records.entries@[k].0 == old(self).records.entries@[k].0,
                forall|k: int| i <= k < n ==>
                    self.records.entries@[k] == old(self).records.entries@[k],
                forall|k: int| 0 <= k < i ==> {
                    let old_r = old(self).records.entries@[k].1;
                    let new_r = (#[trigger] self.records.entries@[k]).1;
                    &&& new_r.state == old_r.state
                    &&& new_r.prompt@ == old_r.prompt@
                    &&& new_r.seed == old_r.seed
                    &&& new_r.stop == old_r.stop
                    &&& new_r.generated@ == old_r.generated@
                    &&& new_r.rec_pos == old_r.rec_pos
                    &&& new_r.durable_pos == old_r.durable_pos
                    &&& new_r.origins@ == old_r.origins@
                    &&& new_r.named_outputs == old_r.named_outputs
                    &&& !new_r.mounted
                    &&& new_r.ctx_committed == 0
                    &&& new_r.steps@.len() == 0
                },
            decreases n - i,
        {
            let id = self.records.entries[i].0;
            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.steps = Vec::new();
            if matches!(self.records.entries[i].1.state, RecordState::Running) {
                resumable.push(id);
            }
            i += 1;
        }
        self.emit(Output::EngineLost { resumable });
        proof {
            assert forall|a: int, b: int| 0 <= a < b < self.records.entries@.len() implies
                (#[trigger] self.records.entries@[a]).0 < (#[trigger] self.records.entries@[b]).0
            by {
                assert(self.records.entries@[a].0 == old(self).records.entries@[a].0);
                assert(self.records.entries@[b].0 == old(self).records.entries@[b].0);
            };
            assert(self.records.wf());
            old(self).records.lemma_map_view_spec();
            self.records.lemma_map_view_spec();
            assert(self.records_spec().dom() =~= old(self).records_spec().dom()) by {
                assert forall|q: RequestId|
                    self.records_spec().dom().contains(q) <==> old(self).records_spec().dom().contains(q)
                by {
                    if self.records_spec().dom().contains(q) {
                        let k = choose|k: int| 0 <= k < n && self.records.entries@[k].0 == q;
                        assert(old(self).records.entries@[k].0 == q);
                    }
                    if old(self).records_spec().dom().contains(q) {
                        let k = choose|k: int| 0 <= k < n && old(self).records.entries@[k].0 == q;
                        assert(self.records.entries@[k].0 == q);
                    }
                };
            };
            assert forall|q: RequestId| old(self).records_spec().dom().contains(q) implies {
                let old_r = old(self).records_spec()[q];
                let new_r = self.records_spec()[q];
                &&& new_r.state == old_r.state
                &&& new_r.prompt@ == old_r.prompt@
                &&& new_r.seed == old_r.seed
                &&& new_r.stop == old_r.stop
                &&& new_r.generated@ == old_r.generated@
                &&& new_r.rec_pos == old_r.rec_pos
                &&& new_r.durable_pos == old_r.durable_pos
                &&& new_r.origins@ == old_r.origins@
                &&& !new_r.mounted
                &&& new_r.ctx_committed == 0
                &&& new_r.steps@.len() == 0
            } by {
                let k = choose|k: int| 0 <= k < n && old(self).records.entries@[k].0 == q;
                assert(self.records.entries@[k].0 == q);
                assert(old(self).records_spec()[q] == old(self).records.entries@[k].1);
                assert(self.records_spec()[q] == self.records.entries@[k].1);
            };
            assert(spec_lose_engine(*old(self), *self));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
            assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
        }
    }

    pub(super) fn take_restart_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RestartEngine),
    {
        if self.engine_alive || self.engine_gen == u64::MAX {
            self.reject("engine already alive");
            return;
        }
        self.engine_alive = true;
        self.engine_gen += 1;
        let resumable = self.unmounted_running();
        let engine_gen = self.engine_gen;
        self.emit(Output::EngineRestarted {
            engine_gen,
            resumable,
        });
        proof {
            assert(spec_restart_engine(*old(self), *self));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
            assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
        }
    }
}

} // verus!
