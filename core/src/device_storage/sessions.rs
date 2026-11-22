//! The sessions' steps: an engine's main process opens its buffer pool session under its
//! deployment's claim, its opener closes it, and the server reports its end.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::actions::*;
use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

impl DeviceStorage {
    /// The index of session `k` in the session list.
    pub(crate) fn find_session(&self, k: SessionId) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(i) => (i as int) < self.sessions@.len() && self.sessions@[i as int].0 == k
                    && self.spec_view().sessions.contains_key(k)
                    && self.spec_view().sessions[k] == self.sessions@[i as int].1,
                None => !self.spec_view().sessions.contains_key(k),
            },
    {
        let mut i: usize = 0;
        while i < self.sessions.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.sessions@.len(),
                forall|j: int| 0 <= j < i ==> self.sessions@[j].0 != k,
            decreases self.sessions@.len() - i,
        {
            let cur = self.sessions[i].0;
            if cur.0 == k.0 && cur.1 == k.1 && cur.2 == k.2 {
                proof { lemma_kv_dom_finite(self.sessions@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.sessions@); }
        None
    }

    pub(crate) fn do_open_session(&mut self, head: HeadId, epoch: EpochId, generation: u64, token: Option<u128>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::OpenSession { head, epoch, generation, token }),
    {
        let h_idx = match self.find_head(head) {
            Some(i) if self.heads[i].1.1 => i,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let claim = self.resolve_claim(d, token);
        if claim == 0 {
            self.refuse(Refusal::StaleClaim);
            return;
        }
        let held = match self.find_dep(d) {
            Some(idx) => set_u64_contains(&self.deployments[idx].1.epochs, epoch),
            None => false,
        };
        if !held {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }
        let key: SessionId = (d, epoch, generation);
        if self.find_session(key).is_some() {
            self.refuse(Refusal::SessionOpen);
            return;
        }
        let ghost pre_s = self.sessions@;
        self.sessions.push((key, (head, false)));
        let ghost q0 = self.queued();
        let ghost out0 = Output::Open(Open { head, session: key });
        self.outputs.push_back(Output::Open(Open { head, session: key }));
        proof {
            lemma_kv_dom_finite(pre_s);
            lemma_kv_push_fresh(pre_s, key, (head, false));
            lemma_grew_refl(q0);
            lemma_grew_push(q0, q0, out0);
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.sessions =~= pre.sessions.insert(key, (head, false)));
            assert(spec_open_session(pre, post, head, epoch, generation, claim as nat));
            lemma_step_sessions_preserves(pre, post);
            assert(appended(old(self).queued(), self.queued()) =~= seq![out0]);
            lemma_effects_sessions(pre, post, appended(old(self).queued(), self.queued()));
            // The step `spec_take` names quantifies over the claim with the input's fields as
            // arguments: state the witness through those fields.
            let input = Input::OpenSession { head, epoch, generation, token };
            match input {
                Input::OpenSession { head: h, epoch: e, generation: g, .. } => {
                    assert(spec_open_session(pre, post, h, e, g, claim as nat));
                }
                _ => {}
            }
            assert(spec_take(pre, post, input));
        }
    }

    pub(crate) fn do_close_session(&mut self, head: HeadId, epoch: EpochId, generation: u64)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::CloseSession { head, epoch, generation }),
    {
        let h_idx = match self.find_head(head) {
            Some(i) => i,
            None => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let key: SessionId = (d, epoch, generation);
        let s_idx = match self.find_session(key) {
            Some(i) if self.sessions[i].1.0 == head && !self.sessions[i].1.1 => i,
            _ => {
                self.refuse(Refusal::NotOpener);
                return;
            }
        };
        let ghost pre_s = self.sessions@;
        self.sessions.set(s_idx, (key, (head, true)));
        let ghost q0 = self.queued();
        let close = Close { head, session: key, follow: false, procs: Vec::new(), locations: Vec::new() };
        let ghost out0 = Output::Close(close);
        self.outputs.push_back(Output::Close(close));
        proof {
            lemma_kv_update_at(pre_s, s_idx as int, (head, true));
            lemma_grew_refl(q0);
            lemma_grew_push(q0, q0, out0);
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.sessions =~= pre.sessions.insert(key, (head, true)));
            assert(spec_close_session(pre, post, head, key));
            lemma_step_sessions_preserves(pre, post);
            assert(appended(old(self).queued(), self.queued()) =~= seq![out0]);
            lemma_effects_sessions(pre, post, appended(old(self).queued(), self.queued()));
        }
    }

    pub(crate) fn do_session_end(&mut self, e: SessionEnd)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Session(e)),
    {
        let s_idx = match self.find_session(e.session) {
            Some(i) if self.sessions[i].1.1 == e.closed => i,
            _ => {
                self.refuse(Refusal::Unanswered);
                return;
            }
        };
        let ghost pre_s = self.sessions@;
        self.sessions.remove(s_idx);
        proof {
            lemma_kv_remove_at(pre_s, s_idx as int);
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.sessions =~= pre.sessions.remove(e.session));
            assert(spec_session_end(pre, post, e.session));
            lemma_step_sessions_preserves(pre, post);
            lemma_effects_sessions(pre, post, appended(old(self).queued(), self.queued()));
        }
    }
}

} // verus!
