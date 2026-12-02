//! The 1-to-1 `Requests.tla` specification of the multi-in-flight machine: its actions, the
//! properties Q1 to Q5 and the proofs that every action keeps them, and what `take` does
//! with each input.

// The machine's imports and types.
use super::*;

verus! {

/// Compares two `ActiveStep` values on all modeled fields.
pub open spec fn step_tla_eq(a: ActiveStep, b: ActiveStep) -> bool {
    &&& a.engine_gen == b.engine_gen
    &&& a.bound == b.bound
    &&& a.ranks_done.set_view() =~= b.ranks_done.set_view()
    &&& a.context_committed == b.context_committed
    &&& a.committed == b.committed
}

/// Compares all TLA+-modeled fields of two `RequestRecord` values (ignoring `named_outputs`).
pub open spec fn rec_tla_eq(a: RequestRecord, b: RequestRecord) -> bool {
    &&& a.state == b.state
    &&& a.prompt@ == b.prompt@
    &&& a.seed == b.seed
    &&& a.stop == b.stop
    &&& a.generated@ == b.generated@
    &&& a.rec_pos == b.rec_pos
    &&& a.durable_pos == b.durable_pos
    &&& a.origins@.len() == b.origins@.len()
    &&& (forall|i: int| 0 <= i < a.origins@.len() ==> (
        a.origins@[i].engine_gen == b.origins@[i].engine_gen
        && a.origins@[i].request == b.origins@[i].request
        && a.origins@[i].ranks.set_view() =~= b.origins@[i].ranks.set_view()
    ))
    &&& a.mounted == b.mounted
    &&& a.ctx_committed == b.ctx_committed
    &&& a.steps@.len() == b.steps@.len()
    &&& (forall|i: int| 0 <= i < a.steps@.len() ==> step_tla_eq(a.steps@[i], b.steps@[i]))
}

/// All durable/volatile fields except `q` are unchanged across a per-request transition.
pub open spec fn other_records_unchanged(pre: Requests, post: Requests, q: RequestId) -> bool {
    forall|r: RequestId| r != q ==> (
        (post.records_spec().dom().contains(r) <==> pre.records_spec().dom().contains(r))
        && (pre.records_spec().dom().contains(r) ==>
            rec_tla_eq(post.records_spec()[r], pre.records_spec()[r]))
    )
}

/// Stuttering on all TLA+ state variables (e.g., when `take` emits `Output::Rejected`).
pub open spec fn spec_stutter(pre: Requests, post: Requests) -> bool {
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.records_spec() =~= pre.records_spec()
}

/// `Requests` initial state predicate.
pub open spec fn spec_init(s: Requests) -> bool {
    &&& !s.ranks_spec().is_empty()
    &&& s.max_in_flight_spec() >= 1
    &&& s.engine_alive_spec()
    &&& s.engine_gen_spec() == 0
    &&& s.loss_count_spec() == 0
    &&& s.records_spec() =~= Map::empty()
}

/// `Admit(q, pSeq, s)`.
pub open spec fn spec_admit(
    pre: Requests,
    post: Requests,
    q: RequestId,
    p_seq: Seq<Token>,
    seed: u64,
    stop: Stop,
) -> bool {
    &&& !pre.records_spec().dom().contains(q)
    &&& p_seq.len() >= 1
    &&& p_seq.len() <= usize::MAX as nat
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.records_spec().dom() =~= pre.records_spec().dom().insert(q)
    &&& other_records_unchanged(pre, post, q)
    &&& {
        let r = post.records_spec()[q];
        &&& r.state == RecordState::Running
        &&& r.prompt@ =~= p_seq
        &&& r.seed == seed
        &&& r.stop == stop
        &&& r.generated@.len() == 0
        &&& r.rec_pos == 0
        &&& r.durable_pos == 0
        &&& r.origins@.len() == 0
        &&& !r.mounted
        &&& r.ctx_committed == 0
        &&& r.steps@.len() == 0
    }
}

/// `Mount(q)`.
pub open spec fn spec_mount(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& !old_r.mounted
        &&& old_r.steps@.len() == 0
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted
        &&& new_r.ctx_committed == old_r.rec_pos
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Launch(q, bound)`: enqueues a new in-flight step with upper bound `bound` (`>= 1`).
pub open spec fn spec_launch(pre: Requests, post: Requests, q: RequestId, bound: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& bound >= 1
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() < pre.max_in_flight_spec()
        &&& old_r.rec_pos as nat + spec_in_flight_sum(old_r.steps@) + bound as nat <= usize::MAX as nat
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted == old_r.mounted
        &&& new_r.ctx_committed == old_r.ctx_committed
        &&& new_r.steps@.len() == old_r.steps@.len() + 1
        &&& (forall|i: int| 0 <= i < old_r.steps@.len() ==> new_r.steps@[i] == old_r.steps@[i])
        &&& {
            let s = new_r.steps@[old_r.steps@.len() as int];
            &&& s.engine_gen == pre.engine_gen_spec()
            &&& s.bound == bound
            &&& s.ranks_done.set_view() =~= Set::empty()
            &&& !s.context_committed
            &&& s.committed == 0
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `RankFinish(q, r)`: marks rank `r` complete on the earliest uncommitted step `idx` lacking `r`.
pub open spec fn spec_rank_finish(pre: Requests, post: Requests, q: RequestId, r: RankId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.ranks_spec().contains(r)
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.mounted
        &&& exists|idx: int| {
            &&& 0 <= idx < old_r.steps@.len()
            &&& !old_r.steps@[idx].context_committed
            &&& !old_r.steps@[idx].ranks_done.set_view().contains(r)
            &&& forall|j: int| 0 <= j < idx ==>
                (old_r.steps@[j].context_committed || old_r.steps@[j].ranks_done.set_view().contains(r))
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == old_r.state
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.generated@ == old_r.generated@
            &&& new_r.rec_pos == old_r.rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@ == old_r.origins@
            &&& new_r.mounted == old_r.mounted
            &&& new_r.ctx_committed == old_r.ctx_committed
            &&& new_r.steps@.len() == old_r.steps@.len()
            &&& (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
                new_r.steps@[j] == old_r.steps@[j])
            &&& {
                let os = old_r.steps@[idx];
                let ns = new_r.steps@[idx];
                &&& ns.engine_gen == os.engine_gen
                &&& ns.bound == os.bound
                &&& ns.ranks_done.set_view() =~= os.ranks_done.set_view().insert(r)
                &&& !ns.context_committed
                &&& ns.committed == 0
            }
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `ContextCommit(q, committed)`: commits `committed` (`1..=bound`) positions for the earliest
/// uncommitted step of `q` once all ranks finished it.
pub open spec fn spec_context_commit(
    pre: Requests,
    post: Requests,
    q: RequestId,
    committed: usize,
) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& committed >= 1
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& exists|idx: int| {
            &&& 0 <= idx < old_r.steps@.len()
            &&& !old_r.steps@[idx].context_committed
            &&& forall|j: int| 0 <= j < idx ==> old_r.steps@[j].context_committed
            &&& {
                let os = old_r.steps@[idx];
                let new_pos = old_r.ctx_committed as nat + committed as nat;
                let new_durable = if old_r.durable_pos as nat >= new_pos {
                    old_r.durable_pos as nat
                } else {
                    new_pos
                };
                &&& committed <= os.bound
                &&& os.ranks_done.set_view() =~= pre.ranks_spec()
                &&& post.records_spec().dom() =~= pre.records_spec().dom()
                &&& other_records_unchanged(pre, post, q)
                &&& new_r.state == old_r.state
                &&& new_r.prompt@ == old_r.prompt@
                &&& new_r.seed == old_r.seed
                &&& new_r.stop == old_r.stop
                &&& new_r.generated@ == old_r.generated@
                &&& new_r.rec_pos == old_r.rec_pos
                &&& new_r.ctx_committed as nat == new_pos
                &&& new_r.durable_pos as nat == new_durable
                &&& new_r.origins@ == old_r.origins@
                &&& new_r.mounted == old_r.mounted
                &&& new_r.steps@.len() == old_r.steps@.len()
                &&& (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
                    new_r.steps@[j] == old_r.steps@[j])
                &&& {
                    let ns = new_r.steps@[idx];
                    &&& ns.engine_gen == os.engine_gen
                    &&& ns.bound == os.bound
                    &&& ns.ranks_done.set_view() =~= os.ranks_done.set_view()
                    &&& ns.context_committed
                    &&& ns.committed == committed
                }
            }
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `RecordCommitTokens(q, toks)`: consumes FIFO head step `steps[0]`, advances `rec_pos` by
/// `steps[0].committed`, and appends 0 tokens (when `new_rec_pos < total_len`) or
/// `new_rec_pos - total_len + 1` tokens with full rank provenance (when `new_rec_pos >= total_len`).
pub open spec fn spec_record_commit_tokens(
    pre: Requests,
    post: Requests,
    q: RequestId,
    toks: Seq<Token>,
) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() >= 1
        &&& old_r.steps@[0].context_committed
        &&& {
            let s0 = old_r.steps@[0];
            let new_rec_pos = old_r.rec_pos as nat + s0.committed as nat;
            let expected_tokens: nat = if new_rec_pos < old_r.total_len_spec() {
                0
            } else {
                (new_rec_pos - old_r.total_len_spec() + 1) as nat
            };
            &&& toks.len() == expected_tokens
            &&& old_r.total_len_spec() + expected_tokens <= usize::MAX as nat
            &&& !spec_tokens_stop(old_r.stop, old_r.generated@, toks)
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == old_r.state
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.generated@ =~= old_r.generated@ + toks
            &&& new_r.rec_pos as nat == new_rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@.len() == old_r.origins@.len() + toks.len()
            &&& (forall|i: int| 0 <= i < old_r.origins@.len() ==>
                new_r.origins@[i] == old_r.origins@[i])
            &&& (forall|i: int| old_r.origins@.len() <= i < new_r.origins@.len() ==> {
                let orig = #[trigger] new_r.origins@[i];
                &&& orig.engine_gen == s0.engine_gen
                &&& orig.request == q
                &&& orig.ranks.set_view() =~= s0.ranks_done.set_view()
            })
            &&& new_r.mounted == old_r.mounted
            &&& new_r.ctx_committed == old_r.ctx_committed
            &&& new_r.steps@ =~= old_r.steps@.subrange(1, old_r.steps@.len() as int)
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `RecordFinish(q)`: consumes final committed head step at `total_len` and ends `q`.
pub open spec fn spec_record_finish(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() >= 1
        &&& old_r.steps@[0].context_committed
        &&& old_r.generated@.len() >= 1
        &&& {
            let new_rec_pos = old_r.rec_pos as nat + old_r.steps@[0].committed as nat;
            &&& new_rec_pos == old_r.total_len_spec()
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == RecordState::Done
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.generated@ == old_r.generated@
            &&& new_r.rec_pos as nat == new_rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@ == old_r.origins@
            &&& !new_r.mounted
            &&& new_r.ctx_committed == 0
            &&& new_r.steps@.len() == 0
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// Whether a token of `toks`, appended to `generated`, meets a stop fact of `stop`.
pub open spec fn spec_tokens_stop(stop: Stop, generated: Seq<Token>, toks: Seq<Token>) -> bool {
    exists|j: int| 0 <= j < toks.len() && #[trigger] spec_appended_stops(stop, generated, toks, j)
}

/// Whether token `j` of `toks`, appended to `generated`, meets a stop fact of `stop`.
pub open spec fn spec_appended_stops(stop: Stop, generated: Seq<Token>, toks: Seq<Token>, j: int) -> bool {
    spec_meets_stop(stop, generated + toks, generated.len() + j)
}

/// `RecordStop(q, toks)`: consumes the context-committed head step as `RecordCommitTokens` does,
/// but a token of `toks` meets a stop fact. The record keeps the tokens up to and including the
/// first such one, with full rank provenance, and ends: it reached the position before that
/// token, and its volatile mount and every step still in flight are dropped.
pub open spec fn spec_record_stop(pre: Requests, post: Requests, q: RequestId, toks: Seq<Token>) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() >= 1
        &&& old_r.steps@[0].context_committed
        &&& {
            let s0 = old_r.steps@[0];
            let new_rec_pos = old_r.rec_pos as nat + s0.committed as nat;
            let expected_tokens: nat = if new_rec_pos < old_r.total_len_spec() {
                0
            } else {
                (new_rec_pos - old_r.total_len_spec() + 1) as nat
            };
            &&& toks.len() == expected_tokens
            &&& old_r.total_len_spec() + expected_tokens <= usize::MAX as nat
            &&& exists|j: int| {
                &&& 0 <= j < toks.len()
                &&& spec_appended_stops(old_r.stop, old_r.generated@, toks, j)
                &&& (forall|k: int| 0 <= k < j ==> !spec_appended_stops(old_r.stop, old_r.generated@, toks, k))
                &&& new_r.generated@ =~= old_r.generated@ + toks.subrange(0, j + 1)
                &&& new_r.rec_pos as int == old_r.total_len_spec() as int + j
                &&& new_r.origins@.len() == old_r.origins@.len() + j + 1
            }
            &&& (forall|i: int| 0 <= i < old_r.origins@.len() ==>
                new_r.origins@[i] == old_r.origins@[i])
            &&& (forall|i: int| old_r.origins@.len() <= i < new_r.origins@.len() ==> {
                let orig = #[trigger] new_r.origins@[i];
                &&& orig.engine_gen == s0.engine_gen
                &&& orig.request == q
                &&& orig.ranks.set_view() =~= s0.ranks_done.set_view()
            })
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == RecordState::Done
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.durable_pos == old_r.durable_pos
            &&& !new_r.mounted
            &&& new_r.ctx_committed == 0
            &&& new_r.steps@.len() == 0
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Mapped(q, prefix)`: the context layer found the record's first `prefix` positions cached; the
/// record reaches them with no step. Nothing is in flight, and a position of the record is left
/// for a step to compute, so the next token is still sampled.
pub open spec fn spec_mapped(pre: Requests, post: Requests, q: RequestId, prefix: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() == 0
        &&& old_r.rec_pos < prefix
        &&& (prefix as nat) < old_r.total_len_spec()
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == prefix
        &&& new_r.ctx_committed == prefix
        &&& new_r.durable_pos == (if old_r.durable_pos >= prefix { old_r.durable_pos } else { prefix })
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted == old_r.mounted
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Forget(q)`: an ended record leaves the machine, so its id may be admitted again.
pub open spec fn spec_forget(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Done
    &&& post.records_spec() == pre.records_spec().remove(q)
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Discard(q)`: terminates running request `q`, dropping any volatile mount/in-flight steps while
/// preserving its durable prompt, committed generated tokens, provenance, and durable position.
pub open spec fn spec_discard(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == RecordState::Done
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
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Preempt(q)`: mounted running request `q`, with no step in flight, is unmounted and its
/// record reaches no position: its contexts no longer hold any. Its prompt, seed, stop facts and
/// committed tokens stay.
pub open spec fn spec_preempt(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() == 0
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == 0
        &&& new_r.durable_pos == 0
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == 0
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Lose(q)`: mounted running request `q` loses its steps in flight with the group computing
/// them: they are dropped and it is unmounted; its record keeps its tokens, the positions it
/// committed and their durable blocks. Counted with the engine's losses (the count saturates at
/// `u64::MAX`, past which `Requests.tla` counts on).
pub open spec fn spec_lose(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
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
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == if pre.loss_count_spec() < u64::MAX {
        (pre.loss_count_spec() + 1) as u64
    } else {
        pre.loss_count_spec()
    }
}

/// `LoseEngine`.
pub open spec fn spec_lose_engine(pre: Requests, post: Requests) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.loss_count_spec() < u64::MAX
    &&& !post.engine_alive_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec() + 1
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.records_spec().dom() =~= pre.records_spec().dom()
    &&& forall|q: RequestId| pre.records_spec().dom().contains(q) ==> {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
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
    }
}

/// `RestartEngine`.
pub open spec fn spec_restart_engine(pre: Requests, post: Requests) -> bool {
    &&& !pre.engine_alive_spec()
    &&& pre.engine_gen_spec() < u64::MAX
    &&& post.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec() + 1
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.records_spec() =~= pre.records_spec()
}

/// Disjunction of all thirteen `Requests` design actions.
pub open spec fn spec_next(pre: Requests, post: Requests) -> bool {
    ||| (exists|q: RequestId, p_seq: Seq<Token>, seed: u64, stop: Stop| spec_admit(pre, post, q, p_seq, seed, stop))
    ||| (exists|q: RequestId| spec_mount(pre, post, q))
    ||| (exists|q: RequestId, prefix: usize| spec_mapped(pre, post, q, prefix))
    ||| (exists|q: RequestId, bound: usize| spec_launch(pre, post, q, bound))
    ||| (exists|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r))
    ||| (exists|q: RequestId, committed: usize| spec_context_commit(pre, post, q, committed))
    ||| (exists|q: RequestId, toks: Seq<Token>| spec_record_commit_tokens(pre, post, q, toks))
    ||| (exists|q: RequestId, toks: Seq<Token>| spec_record_stop(pre, post, q, toks))
    ||| (exists|q: RequestId| spec_record_finish(pre, post, q))
    ||| (exists|q: RequestId| spec_discard(pre, post, q))
    ||| (exists|q: RequestId| spec_forget(pre, post, q))
    ||| (exists|q: RequestId| spec_preempt(pre, post, q))
    ||| (exists|q: RequestId| spec_lose(pre, post, q))
    ||| spec_lose_engine(pre, post)
    ||| spec_restart_engine(pre, post)
}

/// Q1 (`Q1_TokenFromCompletedStep`): every committed generated token originated from a step
/// launched for that request that completed on every rank.
pub open spec fn q1_token_from_completed_step(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.origins@.len() == rec.generated@.len()
        &&& forall|i: int| 0 <= i < rec.origins@.len() ==> (
            rec.origins@[i].request == q
            && rec.origins@[i].ranks.set_view() =~= s.ranks_spec()
        )
    }
}

/// Q2 (`Q2_TokensAppendOnly`): while a record exists, its prompt, seed and stop facts stay
/// immutable and its committed generated tokens only grow by appending at the tail (a record
/// leaves only by `Forget`, once it ended: Q5).
pub open spec fn q2_tokens_append_only(pre: Requests, post: Requests) -> bool {
    forall|q: RequestId| pre.records_spec().dom().contains(q) && post.records_spec().dom().contains(q) ==> {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& old_r.generated@.len() <= new_r.generated@.len()
        &&& forall|i: int| 0 <= i < old_r.generated@.len() ==>
            new_r.generated@[i] == old_r.generated@[i]
    }
}

/// Q3 (`Q3_PositionCommitted`): the record's position is committed in its durable blocks and
/// active engine context.
pub open spec fn q3_position_committed(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.rec_pos <= rec.durable_pos
        &&& (rec.rec_pos as nat) <= rec.total_len_spec()
        &&& (rec.mounted ==> {
            &&& rec.rec_pos <= rec.ctx_committed
            &&& rec.ctx_committed <= rec.durable_pos
            &&& ((rec.steps@.len() == 0 || !rec.steps@[0].context_committed) ==>
                rec.rec_pos == rec.ctx_committed)
        })
    }
}

/// Q4 (`Q4_ResumableAfterLoss`): every running request holds a complete continuation record and
/// drops all volatile engine mount/step state while the engine is lost.
pub open spec fn q4_resumable_after_loss(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.prompt@.len() >= 1
        &&& (rec.state == RecordState::Running ==> {
            &&& (rec.rec_pos as nat) <= rec.total_len_spec()
            &&& rec.rec_pos <= rec.durable_pos
        })
        &&& (!s.engine_alive_spec() ==> (!rec.mounted && rec.steps@.len() == 0 && rec.ctx_committed == 0))
    }
}

/// Inductive step queue invariant (`StepInv`) + overflow bounds.
pub open spec fn spec_step_inv(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.total_len_spec() <= usize::MAX as nat
        &&& (rec.mounted ==> s.engine_alive_spec() && rec.state == RecordState::Running)
        &&& (!rec.mounted ==> rec.steps@.len() == 0)
        &&& rec.steps@.len() <= s.max_in_flight_spec()
        &&& rec.rec_pos as nat + spec_in_flight_sum(rec.steps@) <= usize::MAX as nat
        &&& (rec.mounted ==>
            rec.ctx_committed as nat == rec.rec_pos as nat + spec_committed_sum(rec.steps@))
        &&& forall|i: int, j: int|
            0 <= i < j < rec.steps@.len() && rec.steps@[j].context_committed ==>
                rec.steps@[i].context_committed
        &&& forall|i: int| 0 <= i < rec.steps@.len() ==> {
            let st = #[trigger] rec.steps@[i];
            &&& s.engine_alive_spec()
            &&& rec.state == RecordState::Running
            &&& rec.mounted
            &&& st.engine_gen == s.engine_gen_spec()
            &&& st.bound >= 1
            &&& st.ranks_done.set_view().subset_of(s.ranks_spec())
            &&& if st.context_committed {
                &&& st.ranks_done.set_view() =~= s.ranks_spec()
                &&& 1 <= st.committed <= st.bound
            } else {
                &&& st.committed == 0
            }
        }
    }
}

/// Q5 (`Q5_RunningMeetsNoStop`): a running record holds no committed token that meets a stop
/// fact; the token that meets one ended it.
pub open spec fn q5_running_meets_no_stop(s: Requests) -> bool {
    forall|q: RequestId| #[trigger] s.records_spec().dom().contains(q)
        && s.records_spec()[q].state == RecordState::Running ==>
        forall|i: int| 0 <= i < s.records_spec()[q].generated@.len() ==>
            !spec_meets_stop(s.records_spec()[q].stop, s.records_spec()[q].generated@, i)
}

/// Q5 (`Q5_EndsOnce`, action property): an ended record never runs again, and only an ended
/// record leaves the machine.
pub open spec fn q5_ends_once(pre: Requests, post: Requests) -> bool {
    forall|q: RequestId| #[trigger] pre.records_spec().dom().contains(q) ==> {
        &&& (pre.records_spec()[q].state == RecordState::Done && post.records_spec().dom().contains(q))
            ==> post.records_spec()[q].state == RecordState::Done
        &&& !post.records_spec().dom().contains(q) ==> pre.records_spec()[q].state == RecordState::Done
    }
}

/// Full inductive invariant (`IndInv`).
pub open spec fn spec_inv(s: Requests) -> bool {
    &&& !s.ranks_spec().is_empty()
    &&& s.max_in_flight_spec() >= 1
    &&& q1_token_from_completed_step(s)
    &&& q3_position_committed(s)
    &&& q4_resumable_after_loss(s)
    &&& q5_running_meets_no_stop(s)
    &&& spec_step_inv(s)
}

/// Initiation: `spec_init ==> spec_inv`.
pub proof fn lemma_requests_init_inv(s: Requests)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
{
}

/// Safety implication: `spec_inv ==> Q1 && Q3 && Q4`.
pub proof fn lemma_requests_inv_implies_q1_q3_q4(s: Requests)
    requires
        spec_inv(s),
    ensures
        q1_token_from_completed_step(s),
        q3_position_committed(s),
        q4_resumable_after_loss(s),
{
}

pub(super) proof fn lemma_tla_eq_preserves_sums(a: RequestRecord, b: RequestRecord)
    requires
        rec_tla_eq(a, b),
    ensures
        spec_in_flight_sum(a.steps@) == spec_in_flight_sum(b.steps@),
        spec_committed_sum(a.steps@) == spec_committed_sum(b.steps@),
{
    lemma_steps_tla_eq_sums(a.steps@, b.steps@);
}

pub(super) proof fn lemma_steps_tla_eq_sums(a: Seq<ActiveStep>, b: Seq<ActiveStep>)
    requires
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> step_tla_eq(a[i], b[i]),
    ensures
        spec_in_flight_sum(a) == spec_in_flight_sum(b),
        spec_committed_sum(a) == spec_committed_sum(b),
    decreases a.len(),
{
    if a.len() > 0 {
        lemma_steps_tla_eq_sums(a.drop_last(), b.drop_last());
    }
}

pub(super) proof fn lemma_other_records_preserve_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        post.ranks_spec() =~= pre.ranks_spec(),
        post.max_in_flight_spec() == pre.max_in_flight_spec(),
        post.engine_alive_spec() == pre.engine_alive_spec(),
        post.engine_gen_spec() == pre.engine_gen_spec(),
        other_records_unchanged(pre, post, q),
    ensures
        forall|r: RequestId| r != q && post.records_spec().dom().contains(r) ==> {
            let old_r = pre.records_spec()[r];
            let new_r = post.records_spec()[r];
            &&& spec_in_flight_sum(new_r.steps@) == spec_in_flight_sum(old_r.steps@)
            &&& spec_committed_sum(new_r.steps@) == spec_committed_sum(old_r.steps@)
        },
{
    assert forall|r: RequestId| r != q && post.records_spec().dom().contains(r) implies {
        let old_r = pre.records_spec()[r];
        let new_r = post.records_spec()[r];
        &&& spec_in_flight_sum(new_r.steps@) == spec_in_flight_sum(old_r.steps@)
        &&& spec_committed_sum(new_r.steps@) == spec_committed_sum(old_r.steps@)
    } by {
        lemma_tla_eq_preserves_sums(post.records_spec()[r], pre.records_spec()[r]);
    };
}

pub(super) proof fn lemma_admit_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    p_seq: Seq<Token>,
    seed: u64,
    stop: Stop,
)
    requires
        spec_inv(pre),
        spec_admit(pre, post, q, p_seq, seed, stop),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

pub(super) proof fn lemma_mount_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_mount(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

pub(super) proof fn lemma_launch_preserves_inv(pre: Requests, post: Requests, q: RequestId, bound: usize)
    requires
        spec_inv(pre),
        spec_launch(pre, post, q, bound),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let s = new_r.steps@[old_r.steps@.len() as int];
    assert(new_r.steps@ =~= old_r.steps@.push(s));
    lemma_in_flight_sum_push(old_r.steps@, s);
    lemma_committed_sum_push(old_r.steps@, s);
}

pub(super) proof fn lemma_rank_finish_preserves_inv(pre: Requests, post: Requests, q: RequestId, r: RankId)
    requires
        spec_inv(pre),
        spec_rank_finish(pre, post, q, r),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let idx = choose|idx: int|
        0 <= idx < old_r.steps@.len()
        && !old_r.steps@[idx].context_committed
        && !old_r.steps@[idx].ranks_done.set_view().contains(r)
        && (forall|j: int| 0 <= j < idx ==>
            (old_r.steps@[j].context_committed || old_r.steps@[j].ranks_done.set_view().contains(r)))
        && (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
            new_r.steps@[j] == old_r.steps@[j])
        && new_r.steps@[idx].engine_gen == old_r.steps@[idx].engine_gen
        && new_r.steps@[idx].bound == old_r.steps@[idx].bound
        && new_r.steps@[idx].ranks_done.set_view() =~= old_r.steps@[idx].ranks_done.set_view().insert(r)
        && !new_r.steps@[idx].context_committed
        && new_r.steps@[idx].committed == 0;
    assert(new_r.steps@ =~= old_r.steps@.update(idx, new_r.steps@[idx]));
    lemma_in_flight_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
    lemma_committed_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
}

pub(super) proof fn lemma_context_commit_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    committed: usize,
)
    requires
        spec_inv(pre),
        spec_context_commit(pre, post, q, committed),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let idx = choose|idx: int|
        0 <= idx < old_r.steps@.len()
        && !old_r.steps@[idx].context_committed
        && (forall|j: int| 0 <= j < idx ==> old_r.steps@[j].context_committed)
        && committed <= old_r.steps@[idx].bound
        && old_r.steps@[idx].ranks_done.set_view() =~= pre.ranks_spec()
        && new_r.steps@.len() == old_r.steps@.len()
        && (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
            new_r.steps@[j] == old_r.steps@[j])
        && new_r.steps@[idx].engine_gen == old_r.steps@[idx].engine_gen
        && new_r.steps@[idx].bound == old_r.steps@[idx].bound
        && new_r.steps@[idx].ranks_done.set_view() =~= old_r.steps@[idx].ranks_done.set_view()
        && new_r.steps@[idx].context_committed
        && new_r.steps@[idx].committed == committed;
    assert(new_r.steps@ =~= old_r.steps@.update(idx, new_r.steps@[idx]));
    lemma_in_flight_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
    lemma_committed_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
    assert(new_r.steps@[0].context_committed) by {
        if idx == 0 {
            assert(new_r.steps@[0].context_committed);
        } else {
            assert(old_r.steps@[0].context_committed);
        }
    };
}

pub(super) proof fn lemma_record_commit_tokens_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    toks: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_record_commit_tokens(pre, post, q, toks),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let s0 = old_r.steps@[0];
    lemma_in_flight_sum_tail(old_r.steps@);
    lemma_committed_sum_tail(old_r.steps@);
    assert(new_r.steps@ =~= old_r.steps@.subrange(1, old_r.steps@.len() as int));
    assert(new_r.ctx_committed as nat == new_r.rec_pos as nat + spec_committed_sum(new_r.steps@));
    assert(new_r.rec_pos as nat + spec_in_flight_sum(new_r.steps@) <= usize::MAX as nat);
    if new_r.steps@.len() == 0 || !new_r.steps@[0].context_committed {
        assert forall|i: int| 0 <= i < new_r.steps@.len() implies new_r.steps@[i].committed == 0 by {
            if new_r.steps@[i].context_committed {
                assert(0 < i);
                assert(new_r.steps@[0].context_committed);
            }
        };
        lemma_committed_sum_zero(new_r.steps@);
        assert(new_r.rec_pos == new_r.ctx_committed);
    }
    assert forall|i: int| 0 <= i < new_r.origins@.len() implies (
        new_r.origins@[i].request == q
        && new_r.origins@[i].ranks.set_view() =~= post.ranks_spec()
    ) by {
        if i < old_r.origins@.len() {
            assert(new_r.origins@[i] == old_r.origins@[i]);
        } else {
            assert(s0.ranks_done.set_view() =~= pre.ranks_spec());
        }
    };
    assert forall|i: int| 0 <= i < old_r.generated@.len() implies
        new_r.generated@[i] == old_r.generated@[i]
    by {};
    // No appended token meets a stop fact, and the earlier ones met none before (Q5).
    assert forall|i: int| 0 <= i < new_r.generated@.len() implies
        !spec_meets_stop(new_r.stop, new_r.generated@, i)
    by {
        assert(new_r.generated@ =~= old_r.generated@ + toks);
        if i < old_r.generated@.len() {
            assert(new_r.generated@[i] == old_r.generated@[i]);
            assert(!spec_meets_stop(old_r.stop, old_r.generated@, i));
        } else {
            let j = i - old_r.generated@.len();
            assert(!spec_appended_stops(old_r.stop, old_r.generated@, toks, j));
        }
    };
}

pub(super) proof fn lemma_record_stop_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    toks: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_record_stop(pre, post, q, toks),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let s0 = old_r.steps@[0];
    let j = choose|j: int| {
        &&& 0 <= j < toks.len()
        &&& spec_appended_stops(old_r.stop, old_r.generated@, toks, j)
        &&& (forall|k: int| 0 <= k < j ==> !spec_appended_stops(old_r.stop, old_r.generated@, toks, k))
        &&& new_r.generated@ =~= old_r.generated@ + toks.subrange(0, j + 1)
        &&& new_r.rec_pos as int == old_r.total_len_spec() as int + j
        &&& new_r.origins@.len() == old_r.origins@.len() + j + 1
    };
    // The head step committed every position up to the stopping token's: the record's position
    // lies in its durable blocks.
    lemma_committed_sum_tail(old_r.steps@);
    assert(old_r.ctx_committed as nat >= old_r.rec_pos as nat + s0.committed as nat);
    assert(new_r.rec_pos <= new_r.durable_pos);
    assert(new_r.generated@.len() == old_r.generated@.len() + j + 1);
    assert forall|i: int| 0 <= i < new_r.origins@.len() implies (
        new_r.origins@[i].request == q
        && new_r.origins@[i].ranks.set_view() =~= post.ranks_spec()
    ) by {
        if i < old_r.origins@.len() {
            assert(new_r.origins@[i] == old_r.origins@[i]);
        } else {
            assert(s0.ranks_done.set_view() =~= pre.ranks_spec());
        }
    };
    assert forall|i: int| 0 <= i < old_r.generated@.len() implies
        new_r.generated@[i] == old_r.generated@[i]
    by {};
}

pub(super) proof fn lemma_mapped_preserves_inv(pre: Requests, post: Requests, q: RequestId, prefix: usize)
    requires
        spec_inv(pre),
        spec_mapped(pre, post, q, prefix),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let new_r = post.records_spec()[q];
    assert(new_r.steps@ =~= Seq::<ActiveStep>::empty());
}

pub(super) proof fn lemma_forget_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_forget(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
}

pub(super) proof fn lemma_record_finish_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_record_finish(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    lemma_committed_sum_tail(old_r.steps@);
}

pub(super) proof fn lemma_discard_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_discard(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

pub(super) proof fn lemma_preempt_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

pub(super) proof fn lemma_lose_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_lose(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

pub(super) proof fn lemma_lose_engine_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_lose_engine(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
}

pub(super) proof fn lemma_restart_engine_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_restart_engine(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
}

/// Inductive step + Q2 and Q5 action properties for `spec_next`.
pub proof fn lemma_requests_next_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    if exists|q: RequestId, p_seq: Seq<Token>, seed: u64, stop: Stop| spec_admit(pre, post, q, p_seq, seed, stop) {
        let (q, p_seq, seed, stop) = choose|q: RequestId, p_seq: Seq<Token>, seed: u64, stop: Stop|
            spec_admit(pre, post, q, p_seq, seed, stop);
        lemma_admit_preserves_inv(pre, post, q, p_seq, seed, stop);
    } else if exists|q: RequestId| spec_mount(pre, post, q) {
        let q = choose|q: RequestId| spec_mount(pre, post, q);
        lemma_mount_preserves_inv(pre, post, q);
    } else if exists|q: RequestId, prefix: usize| spec_mapped(pre, post, q, prefix) {
        let (q, prefix) = choose|q: RequestId, prefix: usize| spec_mapped(pre, post, q, prefix);
        lemma_mapped_preserves_inv(pre, post, q, prefix);
    } else if exists|q: RequestId, bound: usize| spec_launch(pre, post, q, bound) {
        let (q, bound) = choose|q: RequestId, bound: usize| spec_launch(pre, post, q, bound);
        lemma_launch_preserves_inv(pre, post, q, bound);
    } else if exists|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r) {
        let (q, r) = choose|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r);
        lemma_rank_finish_preserves_inv(pre, post, q, r);
    } else if exists|q: RequestId, committed: usize| spec_context_commit(pre, post, q, committed) {
        let (q, committed) = choose|q: RequestId, committed: usize|
            spec_context_commit(pre, post, q, committed);
        lemma_context_commit_preserves_inv(pre, post, q, committed);
    } else if exists|q: RequestId, toks: Seq<Token>| spec_record_commit_tokens(pre, post, q, toks) {
        let (q, toks) = choose|q: RequestId, toks: Seq<Token>|
            spec_record_commit_tokens(pre, post, q, toks);
        lemma_record_commit_tokens_preserves_inv(pre, post, q, toks);
    } else if exists|q: RequestId, toks: Seq<Token>| spec_record_stop(pre, post, q, toks) {
        let (q, toks) = choose|q: RequestId, toks: Seq<Token>| spec_record_stop(pre, post, q, toks);
        lemma_record_stop_preserves_inv(pre, post, q, toks);
    } else if exists|q: RequestId| spec_record_finish(pre, post, q) {
        let q = choose|q: RequestId| spec_record_finish(pre, post, q);
        lemma_record_finish_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_discard(pre, post, q) {
        let q = choose|q: RequestId| spec_discard(pre, post, q);
        lemma_discard_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_forget(pre, post, q) {
        let q = choose|q: RequestId| spec_forget(pre, post, q);
        lemma_forget_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_preempt(pre, post, q) {
        let q = choose|q: RequestId| spec_preempt(pre, post, q);
        lemma_preempt_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_lose(pre, post, q) {
        let q = choose|q: RequestId| spec_lose(pre, post, q);
        lemma_lose_preserves_inv(pre, post, q);
    } else if spec_lose_engine(pre, post) {
        lemma_lose_engine_preserves_inv(pre, post);
    } else {
        assert(spec_restart_engine(pre, post));
        lemma_restart_engine_preserves_inv(pre, post);
    }
}

// ===========================================================================
// What `take` does with each input: its action when the guard holds, with the outputs it gives,
// and otherwise a refusal that changes nothing but the `Rejected` output.
// ===========================================================================

/// Whether `o` is a refusal.
pub open spec fn spec_is_rejected(o: Output) -> bool {
    match o {
        Output::Rejected { .. } => true,
        _ => false,
    }
}

/// The input was refused: the state stutters and one `Rejected` is queued.
pub open spec fn spec_refused(pre: Requests, post: Requests) -> bool {
    &&& spec_stutter(pre, post)
    &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
    &&& post.outputs_spec().drop_last() == pre.outputs_spec()
    &&& spec_is_rejected(post.outputs_spec().last())
}

/// Exactly `o` is queued.
pub open spec fn spec_emits(pre: Requests, post: Requests, o: Output) -> bool {
    post.outputs_spec() == pre.outputs_spec().push(o)
}

/// Whether `o` reports `toks` committed for `request`, the record reaching `pos`.
pub open spec fn spec_is_tokens_committed(
    o: Output,
    request: RequestId,
    toks: Seq<Token>,
    pos: usize,
    after_loss: bool,
) -> bool {
    match o {
        Output::TokensCommitted { request: r, tokens: t, pos: p, after_loss: a } =>
            r == request && t@ == toks && p == pos && a == after_loss,
        _ => false,
    }
}

/// `Lose(q)` is enabled.
pub open spec fn spec_lose_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
}

/// `Preempt(q)` is enabled.
pub open spec fn spec_preempt_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() == 0
}

pub open spec fn spec_mount_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& !pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() == 0
}

/// `Mapped(q, prefix)` is enabled.
pub open spec fn spec_mapped_guard(pre: Requests, q: RequestId, prefix: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() == 0
    &&& pre.records_spec()[q].rec_pos < prefix
    &&& (prefix as nat) < pre.records_spec()[q].total_len_spec()
}

/// `Launch(q, bound)` is enabled.
pub open spec fn spec_launch_guard(pre: Requests, q: RequestId, bound: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() < pre.max_in_flight_spec()
    &&& bound >= 1
    &&& pre.records_spec()[q].rec_pos as nat + spec_in_flight_sum(pre.records_spec()[q].steps@) + bound as nat
        <= usize::MAX as nat
}

/// `RankFinish(q, r)` is enabled: a step of `q` not yet committed awaits rank `r`.
pub open spec fn spec_rank_finish_guard(pre: Requests, q: RequestId, r: RankId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.ranks_spec().contains(r)
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].mounted
    &&& exists|idx: int| 0 <= idx < pre.records_spec()[q].steps@.len()
        && !pre.records_spec()[q].steps@[idx].context_committed
        && !pre.records_spec()[q].steps@[idx].ranks_done.set_view().contains(r)
}

/// `ContextCommit(q, committed)` is enabled: every rank ended `q`'s oldest uncommitted step, whose
/// bound covers `committed`.
pub open spec fn spec_context_commit_guard(pre: Requests, q: RequestId, committed: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& committed >= 1
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& exists|idx: int| {
        &&& 0 <= idx < pre.records_spec()[q].steps@.len()
        &&& !pre.records_spec()[q].steps@[idx].context_committed
        &&& (forall|j: int| 0 <= j < idx ==> pre.records_spec()[q].steps@[j].context_committed)
        &&& pre.records_spec()[q].steps@[idx].ranks_done.set_view() =~= pre.ranks_spec()
        &&& committed <= pre.records_spec()[q].steps@[idx].bound
    }
}

/// `RecordCommitTokens(q, toks)` is enabled: `q`'s head step is committed in its context, and
/// `toks` holds exactly the tokens its committed positions sampled.
pub open spec fn spec_record_guard(pre: Requests, q: RequestId, toks: Seq<Token>) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() >= 1
    &&& pre.records_spec()[q].steps@[0].context_committed
    &&& {
        let old_r = pre.records_spec()[q];
        let new_rec_pos = old_r.rec_pos as nat + old_r.steps@[0].committed as nat;
        if new_rec_pos < old_r.total_len_spec() {
            toks.len() == 0
        } else {
            &&& new_rec_pos < usize::MAX as nat
            &&& toks.len() == new_rec_pos - old_r.total_len_spec() + 1
        }
    }
}

/// `RecordFinish(q)` is enabled: `q`'s committed head step reached the record's end.
pub open spec fn spec_record_finish_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() >= 1
    &&& pre.records_spec()[q].steps@[0].context_committed
    &&& pre.records_spec()[q].generated@.len() >= 1
    &&& pre.records_spec()[q].rec_pos as nat + pre.records_spec()[q].steps@[0].committed as nat
        == pre.records_spec()[q].total_len_spec()
}

/// What `take` does with `input` (`Machine::spec_step`).
pub open spec fn spec_take(pre: Requests, post: Requests, input: Input) -> bool {
    match input {
        Input::Admit { request, prompt, seed, stop } => {
            if !pre.records_spec().dom().contains(request) && prompt@.len() >= 1 {
                &&& spec_admit(pre, post, request, prompt@, seed, stop)
                &&& spec_emits(pre, post, Output::Admitted { request, pending: prompt@.len() as usize })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Mount { request } => {
            if spec_mount_guard(pre, request) {
                &&& spec_mount(pre, post, request)
                &&& spec_emits(pre, post, Output::Mounted {
                    request,
                    resume_pos: pre.records_spec()[request].rec_pos,
                    after_loss: pre.loss_count_spec() > 0,
                })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Mapped { request, prefix } => {
            if spec_mapped_guard(pre, request, prefix) {
                &&& spec_mapped(pre, post, request, prefix)
                &&& spec_emits(pre, post, Output::Mapped { request, pos: prefix })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Launch { request, bound } => {
            if spec_launch_guard(pre, request, bound) {
                &&& spec_launch(pre, post, request, bound)
                &&& spec_emits(pre, post, Output::Launched { request, engine_gen: pre.engine_gen_spec(), bound })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RankFinish { request, rank } => {
            if spec_rank_finish_guard(pre, request, rank) {
                &&& spec_rank_finish(pre, post, request, rank)
                &&& post.outputs_spec() == pre.outputs_spec()
            } else {
                spec_refused(pre, post)
            }
        }
        Input::ContextCommit { request, committed } => {
            if spec_context_commit_guard(pre, request, committed) {
                &&& spec_context_commit(pre, post, request, committed)
                &&& spec_emits(pre, post, Output::ContextCommitted {
                    request,
                    pos: post.records_spec()[request].ctx_committed,
                })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RecordCommitTokens { request, tokens, named_outputs } => {
            if spec_record_guard(pre, request, tokens@) {
                let old_r = pre.records_spec()[request];
                let new_r = post.records_spec()[request];
                let after_loss = pre.loss_count_spec() > 0;
                if tokens@.len() == 0 {
                    &&& spec_record_commit_tokens(pre, post, request, tokens@)
                    &&& spec_emits(pre, post, Output::PosCommitted { request, pos: new_r.rec_pos })
                } else if !spec_tokens_stop(old_r.stop, old_r.generated@, tokens@) {
                    &&& spec_record_commit_tokens(pre, post, request, tokens@)
                    &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
                    &&& post.outputs_spec().drop_last() == pre.outputs_spec()
                    &&& spec_is_tokens_committed(post.outputs_spec().last(), request, tokens@, new_r.rec_pos, after_loss)
                } else {
                    let n = pre.outputs_spec().len() as int;
                    &&& spec_record_stop(pre, post, request, tokens@)
                    &&& post.outputs_spec().len() == pre.outputs_spec().len() + 2
                    &&& post.outputs_spec().subrange(0, n) == pre.outputs_spec()
                    &&& spec_is_tokens_committed(
                        post.outputs_spec()[n],
                        request,
                        new_r.generated@.subrange(old_r.generated@.len() as int, new_r.generated@.len() as int),
                        new_r.rec_pos,
                        after_loss,
                    )
                    &&& post.outputs_spec()[n + 1] == Output::Stopped { request, pos: new_r.rec_pos, after_loss }
                }
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RecordFinish { request, named_outputs } => {
            if spec_record_finish_guard(pre, request) {
                &&& spec_record_finish(pre, post, request)
                &&& spec_emits(pre, post, Output::Finished {
                    request,
                    pos: post.records_spec()[request].rec_pos,
                    after_loss: pre.loss_count_spec() > 0,
                })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Discard { request } => {
            if pre.records_spec().dom().contains(request)
                && pre.records_spec()[request].state == RecordState::Running
            {
                &&& spec_discard(pre, post, request)
                &&& spec_emits(pre, post, Output::Discarded { request, pos: pre.records_spec()[request].rec_pos })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Preempt { request } => {
            if spec_preempt_guard(pre, request) {
                &&& spec_preempt(pre, post, request)
                &&& spec_emits(pre, post, Output::Preempted { request, pos: pre.records_spec()[request].rec_pos })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Lose { request } => {
            if spec_lose_guard(pre, request) {
                &&& spec_lose(pre, post, request)
                &&& spec_emits(pre, post, Output::Lost { request, pos: pre.records_spec()[request].rec_pos })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Forget { request } => {
            if pre.records_spec().dom().contains(request)
                && pre.records_spec()[request].state == RecordState::Done
            {
                &&& spec_forget(pre, post, request)
                &&& spec_emits(pre, post, Output::Forgotten { request })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::LoseEngine => {
            if pre.engine_alive_spec() && pre.loss_count_spec() < u64::MAX {
                &&& spec_lose_engine(pre, post)
                &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
                &&& post.outputs_spec().drop_last() == pre.outputs_spec()
                &&& post.outputs_spec().last() is EngineLost
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RestartEngine => {
            if !pre.engine_alive_spec() && pre.engine_gen_spec() < u64::MAX {
                &&& spec_restart_engine(pre, post)
                &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
                &&& post.outputs_spec().drop_last() == pre.outputs_spec()
                &&& match post.outputs_spec().last() {
                    Output::EngineRestarted { engine_gen, .. } => engine_gen == post.engine_gen_spec(),
                    _ => false,
                }
            } else {
                spec_refused(pre, post)
            }
        }
    }
}

} // verus!
