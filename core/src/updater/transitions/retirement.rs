//! The storage of the epochs no update reclaims while it runs ([`Retirement`]): the storage held
//! for engines not proven ended, which their exits free, and the retirement of the epochs
//! awaiting it by claims of their own while no update is in flight ([`Input::Retire`]).

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Updater {
    /// The engine of launch `launch` was proven ended, its node having reaped it (`Updater.tla`
    /// `ProveHeld`): every pair of the storage held for it goes, and each epoch of those pairs
    /// that no pair left holds joins the epochs awaiting retirement, which
    /// [`Output::Retirable`] names. An engine no storage is held for changes nothing.
    pub(super) fn prove_held(&mut self, launch: u64)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).active == old(self).active,
            spec_held_proven(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        let ghost held = self.retire.held@;
        let ghost queued = self.retire.queued@.to_set();
        // The pairs of other engines stay; the epochs of this engine's pairs may be freed.
        let mut left: Vec<(u64, u64)> = Vec::new();
        let mut freed: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.retire.held.len()
            invariant
                0 <= i <= held.len(),
                self.retire.held@ == held,
                forall|k: int| 0 <= k < left@.len() ==> #[trigger] held.contains(left@[k]),
                forall|k: int| 0 <= k < freed@.len() ==> held.contains((#[trigger] freed@[k], launch)),
            decreases held.len() - i,
        {
            let pair = self.retire.held[i];
            if pair.1 == launch {
                proof { assert(held[i as int] == (pair.0, launch)); }
                freed.push(pair.0);
            } else {
                proof { assert(held[i as int] == pair); }
                left.push(pair);
            }
            i = i + 1;
        }
        proof {
            assert forall|p: (u64, u64)| left@.to_set().contains(p) implies held.to_set().contains(p) by {
                let k = choose|k: int| 0 <= k < left@.len() && left@[k] == p;
                assert(held.contains(left@[k]));
            };
        }
        // An epoch another pair still names stays held; one none names awaits retirement.
        let mut joined: Vec<u64> = Vec::new();
        let mut f: usize = 0;
        while f < freed.len()
            invariant
                0 <= f <= freed@.len(),
                Self::step_wf(*old(self), *self),
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.records == old(self).records,
                self.unavailable == old(self).unavailable,
                self.ended == old(self).ended,
                self.retire.held@ == held,
                self.retire.claims == old(self).retire.claims,
                queued.subset_of(self.retire.queued@.to_set()),
                forall|k: int| 0 <= k < freed@.len() ==> held.contains((#[trigger] freed@[k], launch)),
                forall|epoch: u64| #[trigger] self.retire.queued@.to_set().contains(epoch) && !queued.contains(epoch)
                    ==> spec_holds(held.to_set(), epoch) && !spec_holds(left@.to_set(), epoch),
            decreases freed@.len() - f,
        {
            let epoch = freed[f];
            if !pairs_name_epoch(left.as_slice(), epoch) {
                proof {
                    assert(held.contains((epoch, launch)));
                    assert(held.to_set().contains((epoch, launch)));
                }
                u64_set_add(&mut self.retire.queued, epoch);
                u64_set_add(&mut joined, epoch);
            }
            f = f + 1;
        }
        self.retire.held = left;
        if joined.len() > 0 {
            self.emit(Output::Retirable { epochs: joined });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    /// Whether `ticket` is the claim in flight of the retirement in flight.
    pub(super) fn retirement_claims(&self, ticket: EffectId) -> (res: bool)
        ensures
            res ==> self.retire.claims.is_some(),
    {
        match &self.retire.claims {
            Some(claims) => claims.ticket == ticket,
            None => false,
        }
    }

    /// The claims of a retirement of `retire` on the layout `nodes` serve and `hosts`
    /// (`Updater.tla` `LayoutSteps`): each serving epoch, ascending, claimed on every host keeping
    /// every scope it executes there, each retiring `retire`; one batch per serving epoch.
    fn layout_steps(nodes: &[Node], hosts: &[String], retire: &[u64]) -> Vec<ClaimStep> {
        let mut sorted: Vec<String> = Vec::new();
        let mut h: usize = 0;
        while h < hosts.len()
            invariant
                0 <= h <= hosts@.len(),
            decreases hosts@.len() - h,
        {
            str_set_insert_sorted(&mut sorted, clone_string(&hosts[h]));
            h = h + 1;
        }
        let mut serving: Vec<u64> = Vec::new();
        let mut n: usize = 0;
        while n < nodes.len()
            invariant
                0 <= n <= nodes@.len(),
            decreases nodes@.len() - n,
        {
            u64_set_insert_sorted(&mut serving, nodes[n].epoch);
            n = n + 1;
        }
        let mut all: Vec<ClaimStep> = Vec::new();
        let mut batch: usize = 0;
        while batch < serving.len()
            invariant
                0 <= batch <= serving@.len(),
            decreases serving@.len() - batch,
        {
            let epoch = serving[batch];
            let mut keeping: Vec<Node> = Vec::new();
            let mut k: usize = 0;
            while k < nodes.len()
                invariant
                    0 <= k <= nodes@.len(),
                decreases nodes@.len() - k,
            {
                if nodes[k].epoch == epoch {
                    keeping.push(clone_node(&nodes[k]));
                }
                k = k + 1;
            }
            let steps = Self::build_claim_steps(sorted.as_slice(), epoch, keeping.as_slice(), retire, &[], batch);
            Self::append_claim_steps(&mut all, steps);
            batch = batch + 1;
        }
        all
    }

    /// The claim of `step`, asked as `ticket`.
    fn claim_of(step: &ClaimStep, ticket: EffectId) -> (res: Output)
        ensures
            spec_ticket(res) == Some(ticket),
    {
        Output::Claim(Claim {
            ticket,
            host: clone_string(&step.host),
            epoch: step.epoch,
            scopes: clone_scopes(step.scopes.as_slice()),
            retire: clone_u64_vec(step.retire.as_slice()),
            release: clone_scopes(step.release.as_slice()),
        })
    }

    /// Takes a retirement ([`Input::Retire`]): with nothing in flight and epochs awaiting
    /// retirement, the first claim of the layout `nodes` serve on `hosts` goes out, every claim
    /// retiring those epochs (`Updater.tla` `RetireQueued`). With no claim to send, the
    /// retirement ends at once, the epochs still awaiting it; while an update, a retention or
    /// another retirement is in flight, or with no epoch awaiting retirement, nothing changes.
    pub(super) fn retire_queued(&mut self, nodes: Vec<Node>, hosts: Vec<String>)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_retire(old(self).spec_view(), final(self).spec_view()),
    {
        if self.active.is_some()
            || self.retention.is_some()
            || self.retire.claims.is_some()
            || self.retire.queued.len() == 0
        {
            return;
        }
        let epochs = clone_u64_vec(self.retire.queued.as_slice());
        let steps = Self::layout_steps(nodes.as_slice(), hosts.as_slice(), epochs.as_slice());
        if steps.len() == 0 {
            let mut reason = String::new();
            reason.push_str("no engine serves: no host has a claim to retire the epochs");
            self.emit(Output::Retired {
                epochs,
                retired: false,
                reason,
            });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let ghost pre = self.spec_view();
        let ticket = self.issue();
        let output = Self::claim_of(&steps[0], ticket);
        self.retire.claims = Some(RetireClaims {
            epochs,
            steps,
            cursor: 0,
            ticket,
            refused: None,
        });
        self.emit(output);
        proof {
            self.lemma_wf_implies_spec_inv();
            assert(self.spec_view() == SpecUpdater { retiring: true, ..pre });
        }
    }

    /// The claim in flight of the retirement in flight ended as `outcome` states (`Updater.tla`
    /// `RetirementClaimed`): the next claim goes out, past the rest of the refused claim's batch
    /// when the host refused it; after the last, the retirement ends, and the epochs it retired
    /// leave those awaiting retirement unless a claim was refused.
    pub(super) fn retirement_claimed(&mut self, outcome: Outcome)
        requires
            old(self).wf(),
            old(self).retire.claims.is_some(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            spec_updater_retirement_done(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        let ghost before = self.retire.claims;
        proof { self.lemma_wf_retirement(); }
        let ok = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        let mut claims = match self.retire.claims.take() {
            Some(claims) => claims,
            None => {
                proof { assert(false); }
                return;
            }
        };
        proof { assert(before == Some(claims)); }
        let batch = claims.steps[claims.cursor].batch;
        // The claim in flight is one of the steps, so the step after it is at most their count.
        let count = claims.steps.len();
        proof { assert(claims.cursor < count); }
        let mut next = claims.cursor + 1;
        if !ok {
            if claims.refused.is_none() {
                let reason = outcome_reason(outcome);
                claims.refused = Some(fmt_host_msg(claims.steps[claims.cursor].host.as_str(), reason.as_str()));
            }
            // A refused claim ends the claims of its batch: the next serving epoch's go on.
            while next < count && claims.steps[next].batch == batch
                invariant
                    claims.cursor < next <= claims.steps@.len(),
                    count == claims.steps@.len(),
                decreases claims.steps@.len() - next,
            {
                next = next + 1;
            }
        }
        if next < claims.steps.len() {
            let ticket = self.issue();
            let output = Self::claim_of(&claims.steps[next], ticket);
            claims.cursor = next;
            claims.ticket = ticket;
            self.retire.claims = Some(claims);
            self.emit(output);
            proof {
                self.lemma_wf_implies_spec_inv();
                assert(self.spec_view() == pre);
            }
            return;
        }
        let retired = claims.refused.is_none();
        if retired {
            self.retire.queued = u64_vec_without_all(self.retire.queued.as_slice(), claims.epochs.as_slice());
        }
        let reason = match claims.refused {
            Some(reason) => reason,
            None => String::new(),
        };
        self.emit(Output::Retired {
            epochs: claims.epochs,
            retired,
            reason,
        });
        proof { self.lemma_wf_implies_spec_inv(); }
    }
}

} // verus!
