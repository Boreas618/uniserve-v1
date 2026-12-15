//! Arrival: a request routed to this scheduler is registered, admitted and mounted, or waits
//! for the host tier's blocks that deepen its start.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

/// `AddRequest`: the request waits in the lowest free slot (a new one past the others when none
/// is free), its record the prompt.
pub(super) proof fn lemma_added(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
    inputs: Seq<Placeholder>,
    salt: Seq<u8>,
    skip: bool,
    no_write: bool,
)
    requires
        spec_add_request(pre, post, home, prompt, inputs, salt, skip, no_write),
        0 <= crate::contexts::spec_first_free(pre.reqs@, 0) <= pre.reqs@.len(),
    ensures
        ({
            let r = crate::contexts::spec_first_free(pre.reqs@, 0);
            &&& post.reqs@.len() == if r < pre.reqs@.len() { pre.reqs@.len() } else { pre.reqs@.len() + 1 }
            &&& forall|s: int| 0 <= s < pre.reqs@.len() && s != r ==> #[trigger] post.reqs@[s] == pre.reqs@[s]
            &&& post.reqs@[r].state == RequestState::Waiting
            &&& post.reqs@[r].rec@ == prompt
            &&& post.reqs@[r].steps@.len() == 0
        }),
{
    reveal(spec_add_request);
}

/// `Admit` of a waiting request: it runs, having committed a block-aligned prefix of its record,
/// shorter than the record.
pub(super) proof fn lemma_admitted(pre: Contexts, post: Contexts, slot: usize)
    requires
        spec_admit(pre, post, slot),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].state == RequestState::Running,
        post.reqs@[slot as int].rec@ == pre.reqs@[slot as int].rec@,
        post.reqs@[slot as int].n < pre.reqs@[slot as int].rec@.len(),
        post.reqs@[slot as int].steps@.len() == 0,
{
    reveal(spec_admit);
}

/// `Discard` then `Forget` of a waiting request: its slot is free again.
pub(super) proof fn lemma_unregistered(a: Contexts, b: Contexts, b2: Contexts, c: Contexts, slot: usize)
    requires
        (slot as int) < a.reqs@.len(),
        a.reqs@[slot as int].state == RequestState::Waiting,
        spec_discard(a, b, slot),
        b2.reqs@ == b.reqs@,
        spec_forget_enabled(b2, slot) ==> spec_forget(b2, c, slot),
    ensures
        c.reqs@.len() == a.reqs@.len(),
        forall|s: int| 0 <= s < a.reqs@.len() && s != slot ==> #[trigger] c.reqs@[s] == a.reqs@[s],
        c.reqs@[slot as int].state == RequestState::Free,
{
    reveal(spec_discard);
    reveal(spec_forget);
}

/// The request `id` was registered in the free slot `slot` and refused: everything the
/// agreements read is as it was but the slot's `Contexts` request, free again.
pub(super) proof fn lemma_refused_arrival(pre: Serving, post: Serving, slot: int)
    requires
        pre.spec_inv(),
        0 <= slot <= pre.contexts.reqs@.len(),
        post.contexts.reqs@.len() == if slot < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
        forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot ==> #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s],
        post.contexts.reqs@[slot].state == RequestState::Free,
        slot < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[slot].state == RequestState::Free,
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
    ensures
        post.spec_linked(Set::empty()),
        spec_answered(post, Seq::empty()),
{
    lemma_same_answers(pre, post, Seq::empty());
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        if s == slot {
            assert(pre.entries@[s] is None);
        } else {
            match pre.entries@[s] {
                None => {},
                Some(e) => {
                    assert(post.spec_scheduled(e.id) == pre.spec_scheduled(e.id));
                },
            }
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        if s != slot {
            assert(pre.contexts.reqs@[s].state == RequestState::Free);
        }
    };
    assert forall|id: RequestId| #[trigger] post.ids.map_view().dom().contains(id) implies {
        let s = post.ids.map_view()[id];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == id
    } by {
        assert(pre.ids.map_view().dom().contains(id));
    };
}

/// The request `id` was admitted in the free slot `slot`, held there with the entry the slot now
/// holds, and its agreements hold: every agreement holds.
pub(super) proof fn lemma_arrived(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        pre.spec_inv(),
        !pre.ids.map_view().dom().contains(id),
        0 <= slot <= pre.contexts.reqs@.len(),
        post.contexts.reqs@.len() == if slot < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
        forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot ==> #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s],
        slot < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[slot].state == RequestState::Free,
        post.requests.records_spec().dom() =~= pre.requests.records_spec().dom().insert(id),
        crate::requests::other_records_unchanged(pre.requests, post.requests, id),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.entries@.len() == if slot < pre.entries@.len() { pre.entries@.len() as int } else { slot + 1 },
        forall|s: int| 0 <= s < pre.entries@.len() && s != slot ==> #[trigger] post.entries@[s] == pre.entries@[s],
        forall|s: int| pre.entries@.len() <= s < post.entries@.len() && s != slot ==> (#[trigger] post.entries@[s]) is None,
        post.entries@[slot] is Some,
        post.entries@[slot].unwrap().id == id,
        !spec_own_reservation(post.entries@[slot]),
        post.ids.map_view() == pre.ids.map_view().insert(id, slot as usize),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
        post.spec_link(slot, 0),
    ensures
        post.spec_linked(Set::empty()),
        spec_answered(post, Seq::empty()),
{
    let l = Set::<int>::empty();
    assert(pre.entries@.len() <= pre.contexts.reqs@.len());
    assert(slot < pre.entries@.len() ==> pre.entries@[slot] is None) by {
        if slot < pre.entries@.len() {
            assert(pre.spec_link(slot, spec_lag(l, slot)));
        }
    };
    lemma_answered_add_entry(pre, post, slot, id);
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        if s != slot {
            if s < pre.entries@.len() {
                assert(pre.spec_link(s, spec_lag(l, s)));
                match pre.entries@[s] {
                    None => {},
                    Some(e) => {
                        let x = e.id;
                        assert(pre.ids.map_view()[x] == s);
                        assert(x != id);
                        assert(post.spec_scheduled(x) == pre.spec_scheduled(x));
                        lemma_runs_tla_eq(
                            post.requests.records_spec()[x],
                            pre.requests.records_spec()[x],
                            pre.contexts.reqs@[s],
                            e,
                            pre.spec_scheduled(x),
                            0,
                        );
                    },
                }
            } else {
                assert(post.entries@[s] is None);
                assert(pre.contexts.reqs@[s].state == RequestState::Free);
            }
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(s != slot);
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
    assert forall|x: RequestId| #[trigger] post.ids.map_view().dom().contains(x) implies {
        let s = post.ids.map_view()[x];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == x
    } by {
        if x != id {
            let s = pre.ids.map_view()[x];
            assert(pre.entries@[s as int].is_some());
            assert(s != slot);
        }
    };
    assert(post.requests.records_spec().dom() =~= post.ids.map_view().dom());
    assert forall|x: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(x)
        implies post.ids.map_view().dom().contains(x) by {
        assert(pre.ids.map_view().dom().contains(x));
    };
}

impl Serving {
    /// A request routed to this scheduler: `Contexts` registers it in its lowest free slot and
    /// admits it, mapping the deepest cached prefix every context reaches, and `Requests` admits
    /// and mounts its record, which reaches that prefix with no step; the backend learns it is
    /// admitted ([`Admit`]) and the model is asked for its first step. A
    /// request of a number served already, an empty prompt or one no shorter than the length
    /// limit, a group that does not exist, or a stop that allows no token, is refused.
    pub(super) fn arrive(&mut self, arrival: Arrival)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        // Every path keeps the agreements by a lemma over whole states (`lemma_same_links`,
        // `lemma_refused_arrival`) or hands the registered request on (`arrive_waiting`,
        // `arrive_running`), so the body reasons about them as facts and never unfolds them for
        // each state it passes through.
        hide(Serving::spec_linked);
        hide(Serving::spec_link);
        // `Contexts`' invariant passes from each of its transitions to the next as a fact: the
        // body reads the request it registers through the transitions' own postconditions, so
        // the per-request quantifiers of the invariant stay folded for every state it passes.
        hide(Contexts::config_wf);
        hide(Contexts::req_inv);
        let ghost pre = *self;
        let request = arrival.request;
        let seed = arrival.seed;
        let stop = arrival.stop;
        let continues = arrival.continues;
        let import = arrival.import;
        let context = arrival.context;
        // An import names positions of the prompt.
        let imports_within = match import {
            Some(through) => through <= context.prompt.len(),
            None => true,
        };
        // A request that may generate no token has nothing to compute (`Requests` refuses it).
        if self.cordoned
            || self.ids.contains_key(&request)
            || context.prompt.len() == 0
            || context.prompt.len() >= self.contexts.max_len
            || context.home >= self.contexts.shared.len()
            || context.home > u32::MAX as usize
            || !inputs_within(&context.inputs, context.prompt.len())
            || !imports_within
            || stop.max_tokens == 0
        {
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // A request `Serving` holds no number of has no record and is not scheduled either
        // (`spec_tables`).
        proof {
            assert(!pre.requests.records_spec().dom().contains(request)
                && !pre.scheduler.spec_requests_map().dom().contains(request)) by {
                reveal(Serving::spec_linked);
            };
        }

        // `Contexts` registers the request in its lowest free slot, which holds no request.
        let home: GroupId = context.home as GroupId;
        let skip_reading_prefix_cache = context.skip_reading_prefix_cache;
        let slot = self.contexts.first_free();
        let mut none: Vec<(usize, usize)> = Vec::new();
        let prompt = copy_vec(&context.prompt);
        let ghost rows = context.inputs@;
        let ghost key = context.salt@;
        let ghost no_write = context.no_write;
        self.contexts.take(CtxInput::AddRequest(context));
        let ghost added = self.contexts;
        let _ = self.drain_contexts(request, slot, home, 0, &mut none);
        let waits = slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if !waits {
            proof {
                if !spec_stutter(pre.contexts, added) {
                    lemma_added(pre.contexts, added, home as usize, prompt@, rows, key, skip_reading_prefix_cache, no_write);
                }
            }
            self.refuse();
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(!spec_stutter(pre.contexts, added));
            lemma_added(pre.contexts, added, home as usize, prompt@, rows, key, skip_reading_prefix_cache, no_write);
        }
        let ghost waiting = self.contexts;

        // Blocks of the host tier would let it start deeper: it waits, holding no position,
        // until the pool loaded them ([`Load`]). A request that imports its prompt's positions
        // takes them from the host that computed them instead.
        // A continuation of a record another engine computed waits, holding no position, for
        // the blocks the pool holds in its group: that engine published them through its own
        // catalogue, which this one never learned.
        if continues && !skip_reading_prefix_cache && import.is_none() {
            let list = Output::List(List { request, slot, group: home });
            self.arrive_waiting((request, slot, home), prompt, (seed, stop), list, Ghost(pre));
            return;
        }
        let hits = self.contexts.tier_hits(slot);
        if hits.len() > 0 && import.is_none() {
            let load = Output::Load(Load::new(request, slot, home, hits));
            self.arrive_waiting((request, slot, home), prompt, (seed, stop), load, Ghost(pre));
            return;
        }

        // `Contexts` admits it, mapping the deepest cached prefix every context reaches.
        self.contexts.take(CtxInput::Admit { request: slot });
        let ghost admitted = self.contexts;
        let drained = self.drain_contexts(request, slot, home, 0, &mut none);
        proof {
            if !spec_stutter(waiting, admitted) {
                lemma_admitted(waiting, admitted, slot);
            }
        }
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs {
            // `Contexts` did not admit it: the registration is undone.
            proof {
                if !spec_stutter(waiting, admitted) {
                    lemma_admitted(waiting, admitted, slot);
                }
                assert(spec_discard_enabled(self.contexts, slot));
            }
            let ghost undone = self.contexts;
            self.contexts.discard(slot);
            let ghost discarded = self.contexts;
            let _ = self.drain_contexts(request, slot, home, 0, &mut none);
            let ghost drained = self.contexts;
            self.contexts.forget(slot);
            let ghost forgotten = self.contexts;
            let _ = self.drain_contexts(request, slot, home, 0, &mut none);
            self.refuse();
            self.emit(Output::Emit(Emit { request, event: Event::End(End::Refused) }));
            proof {
                lemma_unregistered(undone, discarded, drained, forgotten, slot);
                lemma_refused_arrival(pre, *self, slot as int);
            }
            return;
        }
        proof {
            assert(!spec_stutter(waiting, admitted));
            lemma_admitted(waiting, admitted, slot);
        }
        self.arrive_running((request, slot, home), prompt, (seed, stop), import, drained.reach, Ghost(pre));
    }

    /// The arrival of `request`, registered in `Contexts` slot `slot` (free before the arrival
    /// `pre`) and admitted there running from the cached prefix `Contexts` mapped: `Requests`
    /// admits and mounts its record, which reaches that prefix with no step, the backend learns
    /// it is admitted ([`Admit`]), and the model is asked for its first step, or, for a request
    /// that imports its prompt's positions through `import`, the import starts.
    ///
    /// It is a function of its own, as [`Self::arrive_waiting`] is, and [`Self::admit_record`]
    /// takes `Requests`' transitions, so that each proof reasons only about the states of its own
    /// transitions: `Contexts`' in `arrive`, `Requests`' in `admit_record`, the slot's entry here.
    pub(super) fn arrive_running(
        &mut self,
        target: (RequestId, usize, GroupId),
        prompt: Vec<Token>,
        sampling: (u64, Stop),
        import: Option<usize>,
        reach: usize,
        Ghost(pre): Ghost<Serving>,
    )
        requires
            old(self).wf(),
            pre.spec_inv(),
            !pre.ids.map_view().dom().contains(target.0),
            !pre.requests.records_spec().dom().contains(target.0),
            !pre.scheduler.spec_requests_map().dom().contains(target.0),
            old(self).requests == pre.requests,
            old(self).scheduler == pre.scheduler,
            old(self).entries@ == pre.entries@,
            old(self).ids == pre.ids,
            old(self).pending == pre.pending,
            old(self).aside@ == pre.aside@,
            0 <= target.1 <= pre.contexts.reqs@.len(),
            old(self).contexts.reqs@.len() == if target.1 < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
            forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != target.1 ==> #[trigger] old(self).contexts.reqs@[s] == pre.contexts.reqs@[s],
            target.1 < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[target.1 as int].state == RequestState::Free,
            old(self).contexts.reqs@[target.1 as int].state == RequestState::Running,
            old(self).contexts.reqs@[target.1 as int].rec@ == prompt@,
            old(self).contexts.reqs@[target.1 as int].n < prompt@.len(),
            old(self).contexts.reqs@[target.1 as int].steps@.len() == 0,
            sampling.1.max_tokens >= 1,
        ensures
            final(self).spec_inv(),
    {
        // As in `arrive`: the agreements are kept by `lemma_arrived` over whole states, and
        // `Contexts`' invariant passes through unchanged as a fact, so neither is unfolded for
        // the states the body passes through; only the new slot's agreement is unfolded.
        hide(Serving::spec_linked);
        hide(Serving::spec_link);
        hide(Contexts::config_wf);
        hide(Contexts::req_inv);
        let (request, slot, home) = target;

        // `Requests` admits and mounts the record, which reaches the cached prefix with no step.
        let prefix = self.contexts.reqs[slot].n;
        let prompt_len = prompt.len();
        self.admit_record(request, prompt, sampling, prefix);

        // The slot's entry, and the request's number.
        self.extend_entries(slot);
        let import_top = match import {
            Some(through) => through,
            None => 0,
        };
        let checkpoint_interval = self.checkpoint_interval;
        self.put_entry(slot, Some(Entry {
            id: request,
            group: home,
            prompt: prompt_len,
            reach,
            checkpoint_interval,
            ended: None,
            reserved: false,
            rows: 0,
            question: None,
            asked_at: (usize::MAX, usize::MAX),
            function: 0,
            deferred: Vec::new(),
            handoff: None,
            unanswered: None,
            held: Vec::new(),
            lend_due: false,
            shortage_wait: false,
            deferred_pending: 0,
            is_continuation: import.is_some(),
            import_submitted: false,
            import_top,
            committed: 0,
        }));
        let _ = self.ids.insert(request, slot);
        self.emit(Output::Admit(Admit { request }));
        proof {
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.rec@ =~= r.prompt@ + r.generated@);
            assert(self.spec_scheduled(request) is None);
            assert(self.spec_link(slot as int, 0)) by {
                reveal(Serving::spec_link);
            };
            lemma_arrived(pre, *self, slot as int, request);
        }
        match import {
            Some(through) => self.start_import(slot, through),
            None => self.ask_next(slot),
        }
    }

    /// `Requests` admits the record of `request` with the prompt `prompt` and the seed and stop
    /// of `sampling`, and mounts it at `prefix`, the cached prefix `Contexts` mapped: the record
    /// runs, mounted, reaching `prefix` with no step and no generated token, and every other
    /// record keeps what the agreements read of it. Nothing but `Requests` and the output queue
    /// changes.
    ///
    /// The caller passes no request `Requests` holds, a prefix shorter than the prompt, and a
    /// stop that allows a token, so each of the three transitions takes effect.
    fn admit_record(&mut self, request: RequestId, prompt: Vec<Token>, sampling: (u64, Stop), prefix: usize)
        requires
            old(self).wf(),
            !old(self).requests.records_spec().dom().contains(request),
            prefix < prompt@.len(),
            sampling.1.max_tokens >= 1,
        ensures
            final(self).wf(),
            final(self).contexts == old(self).contexts,
            final(self).scheduler == old(self).scheduler,
            final(self).entries@ == old(self).entries@,
            final(self).ids == old(self).ids,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).requests.ranks_spec() == old(self).requests.ranks_spec(),
            final(self).requests.records_spec().dom() =~= old(self).requests.records_spec().dom().insert(request),
            crate::requests::other_records_unchanged(old(self).requests, final(self).requests, request),
            ({
                let r = final(self).requests.records_spec()[request];
                &&& r.state == RecordState::Running
                &&& r.mounted
                &&& r.rec_pos == prefix
                &&& r.prompt@ == prompt@
                &&& r.steps@.len() == 0
                &&& r.generated@.len() == 0
            }),
    {
        let (seed, stop) = sampling;
        let ghost before = *self;
        self.requests.take(ReqInput::Admit { request, prompt, seed, stop });
        self.drain_requests(End::Refused);
        let ghost admitted_r = self.requests;
        self.requests.take(ReqInput::Mount { request });
        self.drain_requests(End::Refused);
        let ghost mounted_r = self.requests;
        if prefix > 0 {
            self.requests.take(ReqInput::Mapped { request, prefix });
            self.drain_requests(End::Refused);
        }
        proof {
            // Each transition keeps what the agreements read of every other record, so their
            // composition does: `rec_tla_eq` chains from the record before the admission to
            // the record after the last transition.
            assert(crate::requests::other_records_unchanged(before.requests, self.requests, request)) by {
                assert forall|x: RequestId| x != request && before.requests.records_spec().dom().contains(x)
                    implies crate::requests::rec_tla_eq(self.requests.records_spec()[x], before.requests.records_spec()[x]) by {
                    lemma_tla_eq_trans(
                        mounted_r.records_spec()[x],
                        admitted_r.records_spec()[x],
                        before.requests.records_spec()[x],
                    );
                    if prefix == 0 {
                        lemma_tla_eq_refl(mounted_r.records_spec()[x]);
                    }
                    lemma_tla_eq_trans(
                        self.requests.records_spec()[x],
                        mounted_r.records_spec()[x],
                        before.requests.records_spec()[x],
                    );
                };
            };
        }
    }

    /// The arrival of `request`, registered waiting in `Contexts` slot `slot` (free before the
    /// arrival `pre`): `Requests` admits its record, which is not mounted and reaches no
    /// position, the backend learns it is admitted ([`Admit`]), and the pool is asked for
    /// `asked` ([`List`] or [`Load`]). It is admitted in `Contexts` once that answer arrives.
    pub(super) fn arrive_waiting(
        &mut self,
        target: (RequestId, usize, GroupId),
        prompt: Vec<Token>,
        sampling: (u64, Stop),
        asked: Output,
        Ghost(pre): Ghost<Serving>,
    )
        requires
            old(self).wf(),
            pre.spec_inv(),
            !pre.ids.map_view().dom().contains(target.0),
            !pre.requests.records_spec().dom().contains(target.0),
            old(self).requests == pre.requests,
            old(self).scheduler == pre.scheduler,
            old(self).entries@ == pre.entries@,
            old(self).ids == pre.ids,
            old(self).pending == pre.pending,
            old(self).aside@ == pre.aside@,
            0 <= target.1 <= pre.contexts.reqs@.len(),
            old(self).contexts.reqs@.len() == if target.1 < pre.contexts.reqs@.len() { pre.contexts.reqs@.len() } else { pre.contexts.reqs@.len() + 1 },
            forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != target.1 ==> #[trigger] old(self).contexts.reqs@[s] == pre.contexts.reqs@[s],
            target.1 < pre.contexts.reqs@.len() ==> pre.contexts.reqs@[target.1 as int].state == RequestState::Free,
            old(self).contexts.reqs@[target.1 as int].state == RequestState::Waiting,
            old(self).contexts.reqs@[target.1 as int].rec@ == prompt@,
            prompt@.len() > 0,
            sampling.1.max_tokens >= 1,
        ensures
            final(self).spec_inv(),
    {
        let (request, slot, home) = target;
        let (seed, stop) = sampling;
        let prompt_len = prompt.len();
        let ghost before = *self;
        self.requests.take(ReqInput::Admit { request, prompt, seed, stop });
        self.drain_requests(End::Refused);
        proof {
            let r = self.requests.records_spec()[request];
            assert(r.state == RecordState::Running);
            assert(!r.mounted);
            assert(r.rec_pos == 0);
            assert(r.steps@.len() == 0);
            assert(r.generated@.len() == 0);
            assert(crate::requests::other_records_unchanged(before.requests, self.requests, request));
        }

        // The slot's entry, and the request's number.
        self.extend_entries(slot);
        let checkpoint_interval = self.checkpoint_interval;
        self.put_entry(slot, Some(Entry {
            id: request,
            group: home,
            prompt: prompt_len,
            reach: 0,
            checkpoint_interval,
            ended: None,
            reserved: false,
            rows: 0,
            question: None,
            asked_at: (usize::MAX, usize::MAX),
            function: 0,
            deferred: Vec::new(),
            handoff: None,
            unanswered: None,
            held: Vec::new(),
            lend_due: false,
            shortage_wait: false,
            deferred_pending: 0,
            is_continuation: false,
            import_submitted: false,
            import_top: 0,
            committed: 0,
        }));
        let _ = self.ids.insert(request, slot);
        self.emit(Output::Admit(Admit { request }));
        self.emit(asked);
        proof {
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.n == 0);
            assert(c.steps@.len() == 0);
            assert(c.rec@ =~= r.prompt@ + r.generated@);
            assert(self.spec_scheduled(request) is None);
            assert(spec_waits(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request)));
            assert(self.spec_link(slot as int, 0));
            lemma_arrived(pre, *self, slot as int, request);
        }
    }
}

} // verus!
