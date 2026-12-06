//! The claim sequences of an update: the claims, retirements and releases the hosts carry out
//! in order before a generation is prepared, abandoned, committed or rolled back, and how each
//! sequence ends.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Phases {
    pub(super) fn build_claim_steps(
        hosts: &[String],
        epoch: u64,
        keeping: &[Node],
        retire: &[u64],
        releasing: &[Node],
        batch: usize,
    ) -> Vec<ClaimStep> {
        let mut out: Vec<ClaimStep> = Vec::new();
        let mut i: usize = 0;
        while i < hosts.len()
            invariant
                0 <= i <= hosts@.len(),
            decreases hosts@.len() - i,
        {
            let host = hosts[i].as_str();
            let scopes = scopes_on(keeping, host);
            let rel_all = scopes_on(releasing, host);
            let mut release: Vec<Scope> = Vec::new();
            let mut j: usize = 0;
            while j < rel_all.len()
                invariant
                    0 <= j <= rel_all@.len(),
                decreases rel_all@.len() - j,
            {
                if !scopes_contains(scopes.as_slice(), &rel_all[j]) {
                    release.push(clone_scope(&rel_all[j]));
                }
                j = j + 1;
            }
            out.push(ClaimStep {
                host: clone_string(&hosts[i]),
                epoch,
                scopes,
                retire: clone_u64_vec(retire),
                release,
                stop_on_error: true,
                batch,
            });
            i = i + 1;
        }
        out
    }

    pub(super) fn append_claim_steps(dst: &mut Vec<ClaimStep>, mut src: Vec<ClaimStep>) {
        let mut i: usize = 0;
        while i < src.len()
            invariant
                0 <= i <= src@.len(),
            decreases src@.len() - i,
        {
            dst.push(ClaimStep {
                host: clone_string(&src[i].host),
                epoch: src[i].epoch,
                scopes: clone_scopes(src[i].scopes.as_slice()),
                retire: clone_u64_vec(src[i].retire.as_slice()),
                release: clone_scopes(src[i].release.as_slice()),
                stop_on_error: src[i].stop_on_error,
                batch: src[i].batch,
            });
            i = i + 1;
        }
        src.clear();
    }

    pub(super) fn retire_everywhere_steps(&self, retire: &[u64]) -> Vec<ClaimStep> {
        let u = match &self.active {
            Some(u) => u,
            None => return Vec::new(),
        };
        let hosts = Self::hosts(u);
        let prev_epochs = Self::previous_epochs(u);
        let mut all: Vec<ClaimStep> = Vec::new();
        let mut batch: usize = 0;
        while batch < prev_epochs.len()
            invariant
                0 <= batch <= prev_epochs@.len(),
            decreases prev_epochs@.len() - batch,
        {
            let previous = prev_epochs[batch];
            let mut keeping: Vec<Node> = Vec::new();
            let mut ni: usize = 0;
            while ni < u.nodes.len()
                invariant
                    0 <= ni <= u.nodes@.len(),
                decreases u.nodes@.len() - ni,
            {
                if u.nodes[ni].epoch == previous {
                    keeping.push(clone_node(&u.nodes[ni]));
                }
                ni = ni + 1;
            }
            let bys = Self::bystanders_of(u, previous);
            let mut bi: usize = 0;
            while bi < bys.len()
                invariant
                    0 <= bi <= bys@.len(),
                decreases bys@.len() - bi,
            {
                keeping.push(clone_node(&bys[bi]));
                bi = bi + 1;
            }
            let steps = Self::build_claim_steps(
                hosts.as_slice(),
                previous,
                keeping.as_slice(),
                retire,
                &[],
                batch,
            );
            Self::append_claim_steps(&mut all, steps);
            batch = batch + 1;
        }
        all
    }

    /// Spec precondition for `start_claim_seq` / `complete_claim_seq`: `self` is well-formed
    /// except possibly `u.stage.spec_ended()` while `continuation` is temporarily `None` before
    /// installing the `ClaimSeq` or settling.
    pub(super) open spec fn claim_ready_wf(&self, finish: &ClaimFinish) -> bool {
        &&& self.queue_wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.continuation.is_none()
        &&& match &self.active {
            None => false,
            Some(u) => {
                &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                &&& (self.trial_observing ==> (
                    u.stage == Stage::Trial
                    || (u.stage == Stage::Switching && u.back)
                    || u.stage.spec_ended()
                ))
                &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                &&& match &u.form {
                    ActiveForm::Generation => false,
                    ActiveForm::Recovery(_) => false,
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& idx_set_wf(t.held_sanitizers@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& match finish {
                            ClaimFinish::Prepare { .. } =>
                                !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                            ClaimFinish::Abandon { .. } => !u.back && u.stage == Stage::Abandoned,
                            ClaimFinish::Commit { .. } => !u.back && u.stage == Stage::Committed,
                            ClaimFinish::Rollback { .. } => u.back && u.stage == Stage::Switching,
                        }
                    }
                }
            }
        }
    }

    /// Precondition of [`Self::abandon_claims`]: `claim_ready_wf` of an abandon's claims.
    pub(super) open spec fn abandon_ready(&self) -> bool {
        &&& self.queue_wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.continuation.is_none()
        &&& match &self.active {
            None => false,
            Some(u) => {
                &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                &&& (self.trial_observing ==> (
                    u.stage == Stage::Trial
                    || (u.stage == Stage::Switching && u.back)
                    || u.stage.spec_ended()
                ))
                &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                &&& match &u.form {
                    ActiveForm::Generation => false,
                    ActiveForm::Recovery(_) => false,
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& idx_set_wf(t.held_sanitizers@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& !u.back && u.stage == Stage::Abandoned
                    }
                }
            }
        }
    }

    /// Whether the engine of launch `launch`, a serving engine or a target of the epoch update
    /// `u`, was proven ended: its node reaped it.
    pub(super) fn proven(u: &ActiveUpdate, launch: u64) -> bool {
        if let ActiveForm::Epoch(t) = &u.form {
            let mut i: usize = 0;
            while i < u.nodes.len()
                invariant
                    0 <= i <= u.nodes@.len(),
                decreases u.nodes@.len() - i,
            {
                if u.nodes[i].launch == launch {
                    return idx_set_contains(&t.previous_exited, i);
                }
                i = i + 1;
            }
            let mut j: usize = 0;
            while j < t.targets.len()
                invariant
                    0 <= j <= t.targets@.len(),
                decreases t.targets@.len() - j,
            {
                if t.targets[j].launch == launch {
                    return u64_vec_contains(t.targets_exited.as_slice(), launch);
                }
                j = j + 1;
            }
        }
        false
    }

    /// The launches of `launches` the update `u` has not proven ended.
    pub(super) fn unproven(u: &ActiveUpdate, launches: &[u64]) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < launches.len()
            invariant
                0 <= i <= launches@.len(),
            decreases launches@.len() - i,
        {
            if !Self::proven(u, launches[i]) {
                out.push(launches[i]);
            }
            i = i + 1;
        }
        out
    }

    /// The epochs whose engines among `launches` the update `u` has not proven ended: the
    /// epochs whose storage it does not reclaim.
    pub(super) fn unproven_epochs(u: &ActiveUpdate, launches: &[u64]) -> Vec<u64> {
        let mut epochs: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < launches.len()
            invariant
                0 <= i <= launches@.len(),
            decreases launches@.len() - i,
        {
            let launch = launches[i];
            if !Self::proven(u, launch) {
                let mut n: usize = 0;
                while n < u.nodes.len()
                    invariant
                        0 <= n <= u.nodes@.len(),
                    decreases u.nodes@.len() - n,
                {
                    if u.nodes[n].launch == launch {
                        u64_set_insert_sorted(&mut epochs, u.nodes[n].epoch);
                    }
                    n = n + 1;
                }
                if let ActiveForm::Epoch(t) = &u.form {
                    let mut j: usize = 0;
                    while j < t.targets.len()
                        invariant
                            0 <= j <= t.targets@.len(),
                        decreases t.targets@.len() - j,
                    {
                        if t.targets[j].launch == launch {
                            u64_set_insert_sorted(&mut epochs, t.plan.epoch);
                        }
                        j = j + 1;
                    }
                }
            }
            i = i + 1;
        }
        epochs
    }

    /// Starts the claim sequence `steps`, which reclaims the storage of the engines of
    /// `stopped`, once each of them was proven ended or its stop ended without proof: until then
    /// it awaits them as the update's continuation.
    pub(super) fn start_claim_seq(&mut self, steps: Vec<ClaimStep>, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && (final(self).continuation.is_none()
                                || final(self).spec_view().continuation == SpecContinuation::ClaimPrepare)
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == Stage::Abandoned
                            && !final(self).active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).ended@ == old(self).ended@)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Abandoned
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimCommit
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Switching
                        && final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimRollback
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => true,
            },
        decreases spec_finish_rank(finish), 3nat,
    {
        let awaiting = match &self.active {
            Some(u) => Self::unproven(u, stopped.as_slice()),
            None => Vec::new(),
        };
        if awaiting.len() > 0 {
            // The claims wait for the stops ahead of them: none goes out before the engines whose
            // storage they reclaim are proven ended, or their stops ended without proof.
            self.continuation = Some(Continuation::ClaimSeq {
                steps,
                cursor: 0,
                first_error: None,
                finish,
                ticket: None,
                stopped,
                awaiting,
            });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.begin_claims(steps, finish, stopped);
    }

    /// Sends the first claim of `steps` once nothing of `stopped` is awaited: an epoch whose
    /// engines among `stopped` were not proven ended is retired by none of the claims, and none
    /// releases its scopes; the update reports its storage as kept.
    pub(super) fn begin_claims(&mut self, steps: Vec<ClaimStep>, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && (final(self).continuation.is_none()
                                || final(self).spec_view().continuation == SpecContinuation::ClaimPrepare)
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == Stage::Abandoned
                            && !final(self).active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).ended@ == old(self).ended@)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Abandoned
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimCommit
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Switching
                        && final(self).active.unwrap().back
                        && final(self).spec_view().continuation == SpecContinuation::ClaimRollback
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => true,
            },
        decreases spec_finish_rank(finish), 2nat,
    {
        let unproven = match &self.active {
            Some(u) => Self::unproven_epochs(u, stopped.as_slice()),
            None => Vec::new(),
        };
        let mut kept: Vec<ClaimStep> = Vec::new();
        let mut i: usize = 0;
        while i < steps.len()
            invariant
                0 <= i <= steps@.len(),
            decreases steps@.len() - i,
        {
            let step = &steps[i];
            let mut retire: Vec<u64> = Vec::new();
            let mut r: usize = 0;
            while r < step.retire.len()
                invariant
                    0 <= r <= step.retire@.len(),
                decreases step.retire@.len() - r,
            {
                if !u64_vec_contains(unproven.as_slice(), step.retire[r]) {
                    retire.push(step.retire[r]);
                }
                r = r + 1;
            }
            // A claim of an epoch an unproven engine may still use keeps the scopes it would
            // release with the ones it names (`Updater.tla` `BeginWith`): on a host where none of
            // the epoch's other engines runs, the scopes it names are none, and a claim of no
            // scope would end the epoch's storage there.
            let open = u64_vec_contains(unproven.as_slice(), step.epoch);
            let mut scopes = clone_scopes(step.scopes.as_slice());
            let release = if open {
                let mut k: usize = 0;
                while k < step.release.len()
                    invariant
                        0 <= k <= step.release@.len(),
                    decreases step.release@.len() - k,
                {
                    if !scopes_contains(scopes.as_slice(), &step.release[k]) {
                        scopes.push(clone_scope(&step.release[k]));
                    }
                    k = k + 1;
                }
                Vec::new()
            } else {
                clone_scopes(step.release.as_slice())
            };
            kept.push(ClaimStep {
                host: clone_string(&step.host),
                epoch: step.epoch,
                scopes,
                retire,
                release,
                stop_on_error: step.stop_on_error,
                batch: step.batch,
            });
            i = i + 1;
        }
        if unproven.len() > 0 {
            if let Some(mut u) = self.active.take() {
                let mut e: usize = 0;
                while e < unproven.len()
                    invariant
                        0 <= e <= unproven@.len(),
                    decreases unproven@.len() - e,
                {
                    u.storage_kept.push(fmt_storage_kept(unproven[e]));
                    e = e + 1;
                }
                self.active = Some(u);
            }
        }
        if kept.len() > 0 {
            let ticket = self.issue();
            let output = Output::Claim(Claim {
                ticket,
                host: clone_string(&kept[0].host),
                epoch: kept[0].epoch,
                scopes: clone_scopes(kept[0].scopes.as_slice()),
                retire: clone_u64_vec(kept[0].retire.as_slice()),
                release: clone_scopes(kept[0].release.as_slice()),
            });
            self.continuation = Some(Continuation::ClaimSeq {
                steps: kept,
                cursor: 0,
                first_error: None,
                finish,
                ticket: Some(ticket),
                stopped,
                awaiting: Vec::new(),
            });
            self.emit(output);
            proof { self.lemma_wf_implies_spec_inv(); }
        } else {
            self.complete_claim_seq_ok(finish, stopped);
        }
    }

    /// Takes the ends the claim sequence in waiting awaits that are now resolved (`launch`'s
    /// stop ended without proof, when named, and every engine proven ended), and starts its
    /// claims once it awaits none.
    pub(super) fn resolve_stops(&mut self, dropped: Option<u64>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let waiting = match &self.continuation {
            Some(Continuation::ClaimSeq { ticket: None, awaiting, .. }) => awaiting.len() > 0,
            _ => false,
        };
        if !waiting || self.active.is_none() {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        // A rollback keeps awaiting a target whose stop ended without proof, which may serve on,
        // and asks its revocation (`Updater.tla` `ResolveStops`): the rollback ends only once
        // every target is proven unable to serve, by its exit observed or its revocation
        // completed.
        let revoke = match (dropped, &self.continuation) {
            (Some(launch), Some(Continuation::ClaimSeq { awaiting, finish: ClaimFinish::Rollback { .. }, .. })) =>
                u64_vec_contains(awaiting.as_slice(), launch),
            _ => false,
        };
        let epoch = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => t.plan.epoch,
                ActiveForm::Generation | ActiveForm::Recovery(_) => u.serving_epoch,
            },
            None => 0,
        };
        if revoke {
            if let Some(launch) = dropped {
                let ticket = self.issue();
                self.emit(Output::Revoke(Revoke { ticket, launch, epoch }));
            }
        }
        let dropped = if revoke { None } else { dropped };
        let cont = self.continuation.take();
        match cont {
            Some(Continuation::ClaimSeq {
                steps,
                cursor,
                first_error,
                finish,
                ticket,
                stopped,
                awaiting,
            }) => {
                let mut left = match &self.active {
                    Some(u) => Self::unproven(u, awaiting.as_slice()),
                    None => Vec::new(),
                };
                if let Some(launch) = dropped {
                    let mut kept: Vec<u64> = Vec::new();
                    let mut i: usize = 0;
                    while i < left.len()
                        invariant
                            0 <= i <= left@.len(),
                        decreases left@.len() - i,
                    {
                        if left[i] != launch {
                            kept.push(left[i]);
                        }
                        i = i + 1;
                    }
                    left = kept;
                }
                if left.len() > 0 {
                    self.continuation = Some(Continuation::ClaimSeq {
                        steps,
                        cursor,
                        first_error,
                        finish,
                        ticket,
                        stopped,
                        awaiting: left,
                    });
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                self.begin_claims(steps, finish, stopped);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            other => {
                self.continuation = other;
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    /// Starts the claims of the abandoned epoch update in flight, once its targets are proven
    /// ended: a claimed target epoch is retired everywhere, and an unclaimed one is retired by
    /// the next epoch update's first claim.
    pub(super) fn abandon_claims(&mut self, now_ns: u64)
        requires
            old(self).abandon_ready(),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            ({
                let u = old(self).active.unwrap();
                ||| (final(self).active.is_some()
                    && final(self).active.unwrap().number == u.number
                    && match (&u.form, &final(self).active.unwrap().form) {
                        (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                        _ => false,
                    }
                    && final(self).active.unwrap().stage == Stage::Abandoned
                    && !final(self).active.unwrap().back
                    && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                    && final(self).ended@ == old(self).ended@)
                ||| (final(self).active.is_none()
                    && !final(self).trial_observing
                    && final(self).continuation.is_none()
                    && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
            }),
        decreases 0nat, 4nat,
    {
        let (epoch, claimed, hosts, launches) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let mut launches: Vec<u64> = Vec::new();
                    let mut i: usize = 0;
                    while i < t.targets.len()
                        invariant
                            0 <= i <= t.targets@.len(),
                        decreases t.targets@.len() - i,
                    {
                        launches.push(t.targets[i].launch);
                        i = i + 1;
                    }
                    (t.plan.epoch, t.claimed, Self::node_hosts(t.targets.as_slice()), launches)
                }
                ActiveForm::Generation | ActiveForm::Recovery(_) => {
                    proof { assert(false); }
                    return;
                }
            },
            None => {
                proof { assert(false); }
                return;
            }
        };
        let steps = if claimed {
            let mut ret: Vec<u64> = Vec::new();
            ret.push(epoch);
            self.retire_everywhere_steps(ret.as_slice())
        } else {
            Vec::new()
        };
        self.start_claim_seq(
            steps,
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
                claimed,
            },
            launches,
        );
    }

    pub(super) fn complete_claim_seq_ok(&mut self, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) =>
                                    t2.plan.epoch == t1.plan.epoch && t2.targets@.len() == t1.targets@.len(),
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && final(self).continuation.is_none()
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == Stage::Abandoned
                            && !final(self).active.unwrap().back
                            && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon
                            && final(self).ended@ == old(self).ended@)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack))
                }
                _ => true,
            },
        decreases spec_finish_rank(finish), 1nat,
    {
        match finish {
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            } => {
                if self.active_is_ended() {
                    // The update was abandoned while its target epoch was being claimed.
                    self.abandon_claims(now_ns);
                    return;
                }
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.claimed = true;
                        t.retire.clear();
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if !retire.is_empty() {
                    self.emit_grow_on(hosts.as_slice(), serving.as_slice());
                }
            }
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
                claimed,
            } => {
                if claimed {
                    let nodes = match &self.active {
                        Some(u) => clone_nodes(u.nodes.as_slice()),
                        None => Vec::new(),
                    };
                    self.emit_grow_on(hosts.as_slice(), nodes.as_slice());
                } else {
                    // An unclaimed target epoch is retired by the next epoch update's first
                    // claim, once its targets are proven ended; unproven, its storage stays held.
                    let proven = match &self.active {
                        Some(u) => Self::unproven(u, stopped.as_slice()).len() == 0,
                        None => false,
                    };
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            if proven {
                                t.retire.push(epoch);
                            } else {
                                u.storage_kept.push(fmt_storage_kept(epoch));
                            }
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                }
                self.release_held_sanitizers();
                self.finish_if_ended(now_ns);
            }
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            } => {
                self.emit_grow_on(released_hosts.as_slice(), targets.as_slice());
                self.finish_if_ended(now_ns);
            }
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                self.emit_grow_on(released_hosts.as_slice(), nodes.as_slice());
                self.release_held_sanitizers();
                self.set_stage_and_emit(Stage::RolledBack);
                self.finish_if_ended(now_ns);
            }
        }
    }

    pub(super) fn complete_claim_seq(&mut self, first_error: Option<String>, finish: ClaimFinish, stopped: Vec<u64>)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            spec_updater_inv(final(self).spec_view()),
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                            _ => false,
                        }
                        && !final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@
                        && (
                            (final(self).active.unwrap().stage == Stage::Preparing
                                && final(self).continuation.is_none())
                            || (final(self).active.unwrap().stage == Stage::Abandoned
                                && final(self).spec_view().continuation == SpecContinuation::ClaimAbandon)
                        ))
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack))
                }
                _ => true,
            },
    {
        match finish {
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            } => {
                if self.active_is_ended() {
                    // The update was abandoned while its target epoch was being claimed.
                    self.abandon_claims(now_ns);
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                if let Some(reason) = first_error {
                    self.abandon(Failure::new(FailureKind::ClaimFailed, reason), now_ns);
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.claimed = true;
                        t.retire.clear();
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if !retire.is_empty() {
                    self.emit_grow_on(hosts.as_slice(), serving.as_slice());
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
                ..
            } => {
                if first_error.is_none() {
                    let nodes = match &self.active {
                        Some(u) => clone_nodes(u.nodes.as_slice()),
                        None => Vec::new(),
                    };
                    self.emit_grow_on(hosts.as_slice(), nodes.as_slice());
                } else {
                    if let Some(mut u) = self.active.take() {
                        u.claim_failed = first_error;
                        self.active = Some(u);
                    }
                    // The retirement a node refused is the next epoch update's first claim's,
                    // as long as the targets are proven ended.
                    let proven = match &self.active {
                        Some(u) => Self::unproven(u, stopped.as_slice()).len() == 0,
                        None => false,
                    };
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            if proven {
                                t.retire.push(epoch);
                            } else {
                                u.storage_kept.push(fmt_storage_kept(epoch));
                            }
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                }
                self.release_held_sanitizers();
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            } => {
                if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    self.active = Some(u);
                }
                self.emit_grow_on(released_hosts.as_slice(), targets.as_slice());
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    self.active = Some(u);
                }
                self.emit_grow_on(released_hosts.as_slice(), nodes.as_slice());
                self.release_held_sanitizers();
                self.set_stage_and_emit(Stage::RolledBack);
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    /// Releases every surviving serving world's held sanitizer (`Updater.tla`
    /// `ReleaseHeldSanitizers`) right before an epoch update ends in `Abandoned` or `RolledBack`.
    pub(super) fn release_held_sanitizers(&mut self)
        requires
            old(self).queue_wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => idx_set_wf(t.held_sanitizers@, old(self).active.unwrap().nodes@.len()),
                _ => true,
            },
        ensures
            final(self).queue_wf(),
            final(self).records == old(self).records,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).spec_view() == old(self).spec_view(),
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().digest == old(self).active.unwrap().digest,
            final(self).active.unwrap().serving_epoch == old(self).active.unwrap().serving_epoch,
            final(self).active.unwrap().group == old(self).active.unwrap().group,
            final(self).active.unwrap().target_modules == old(self).active.unwrap().target_modules,
            final(self).active.unwrap().has_package_source == old(self).active.unwrap().has_package_source,
            final(self).active.unwrap().stage == old(self).active.unwrap().stage,
            final(self).active.unwrap().nodes == old(self).active.unwrap().nodes,
            final(self).active.unwrap().acknowledged == old(self).active.unwrap().acknowledged,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().failure == old(self).active.unwrap().failure,
            final(self).active.unwrap().commit_asked == old(self).active.unwrap().commit_asked,
            final(self).active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked,
            final(self).active.unwrap().trial_ns == old(self).active.unwrap().trial_ns,
            final(self).active.unwrap().switch_began_ns == old(self).active.unwrap().switch_began_ns,
            final(self).active.unwrap().switched_in_ns == old(self).active.unwrap().switched_in_ns,
            final(self).active.unwrap().trial_began_ns == old(self).active.unwrap().trial_began_ns,
            final(self).active.unwrap().uncompared == old(self).active.unwrap().uncompared,
            final(self).active.unwrap().claim_failed == old(self).active.unwrap().claim_failed,
            final(self).active.unwrap().program == old(self).active.unwrap().program,
            match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => {
                    &&& t2.plan == t1.plan
                    &&& t2.retire == t1.retire
                    &&& t2.targets == t1.targets
                    &&& t2.build == t1.build
                    &&& t2.generation == t1.generation
                    &&& t2.parked == t1.parked
                    &&& t2.serving == t1.serving
                    &&& t2.draining == t1.draining
                    &&& t2.drained == t1.drained
                    &&& t2.targets_draining == t1.targets_draining
                    &&& t2.target_left == t1.target_left
                    &&& t2.previous_exited == t1.previous_exited
                    &&& t2.relaunch_due == t1.relaunch_due
                    &&& t2.held_sanitizers@.len() == 0
                    &&& t2.claimed == t1.claimed
                    &&& t2.targets_exited == t1.targets_exited
                    &&& t2.relaunching == t1.relaunching
                    &&& t2.lost == t1.lost
                    &&& t2.staying == t1.staying
                }
                (ActiveForm::Generation, ActiveForm::Generation) => true,
                (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r1 == r2,
                _ => false,
            },
    {
        let mut to_release: Vec<(String, u64)> = Vec::new();
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                let mut i: usize = 0;
                while i < t.held_sanitizers.len()
                    invariant
                        0 <= i <= t.held_sanitizers@.len(),
                        idx_set_wf(t.held_sanitizers@, u.nodes@.len()),
                    decreases t.held_sanitizers@.len() - i,
                {
                    let idx = t.held_sanitizers[i];
                    if idx < u.nodes.len() && !idx_set_contains(&t.previous_exited, idx) {
                        to_release.push((clone_string(&u.nodes[idx].host), u.nodes[idx].launch));
                    }
                    i = i + 1;
                }
                t.held_sanitizers.clear();
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let mut ri: usize = 0;
        while ri < to_release.len()
            invariant
                0 <= ri <= to_release@.len(),
                self.queue_wf(),
                self.records == old(self).records,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
                self.spec_view() == old(self).spec_view(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().digest == old(self).active.unwrap().digest,
                self.active.unwrap().serving_epoch == old(self).active.unwrap().serving_epoch,
                self.active.unwrap().group == old(self).active.unwrap().group,
                self.active.unwrap().target_modules == old(self).active.unwrap().target_modules,
                self.active.unwrap().has_package_source == old(self).active.unwrap().has_package_source,
                self.active.unwrap().stage == old(self).active.unwrap().stage,
                self.active.unwrap().nodes == old(self).active.unwrap().nodes,
                self.active.unwrap().acknowledged == old(self).active.unwrap().acknowledged,
                self.active.unwrap().back == old(self).active.unwrap().back,
                self.active.unwrap().failure == old(self).active.unwrap().failure,
                self.active.unwrap().commit_asked == old(self).active.unwrap().commit_asked,
                self.active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked,
                self.active.unwrap().trial_ns == old(self).active.unwrap().trial_ns,
                self.active.unwrap().switch_began_ns == old(self).active.unwrap().switch_began_ns,
                self.active.unwrap().switched_in_ns == old(self).active.unwrap().switched_in_ns,
                self.active.unwrap().trial_began_ns == old(self).active.unwrap().trial_began_ns,
                self.active.unwrap().uncompared == old(self).active.unwrap().uncompared,
                self.active.unwrap().claim_failed == old(self).active.unwrap().claim_failed,
                self.active.unwrap().program == old(self).active.unwrap().program,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => {
                        &&& t2.plan == t1.plan
                        &&& t2.retire == t1.retire
                        &&& t2.targets == t1.targets
                        &&& t2.build == t1.build
                        &&& t2.generation == t1.generation
                        &&& t2.parked == t1.parked
                        &&& t2.serving == t1.serving
                        &&& t2.draining == t1.draining
                        &&& t2.drained == t1.drained
                        &&& t2.targets_draining == t1.targets_draining
                        &&& t2.target_left == t1.target_left
                        &&& t2.previous_exited == t1.previous_exited
                        &&& t2.relaunch_due == t1.relaunch_due
                        &&& t2.held_sanitizers@.len() == 0
                        &&& t2.claimed == t1.claimed
                        &&& t2.targets_exited == t1.targets_exited
                        &&& t2.relaunching == t1.relaunching
                        &&& t2.lost == t1.lost
                        &&& t2.staying == t1.staying
                    }
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Recovery(r1), ActiveForm::Recovery(r2)) => r1 == r2,
                    _ => false,
                },
            decreases to_release@.len() - ri,
        {
            let ticket = self.issue();
            self.emit(Output::HoldSanitizer(HoldSanitizer {
                ticket,
                host: clone_string(&to_release[ri].0),
                launch: to_release[ri].1,
                held: false,
            }));
            ri = ri + 1;
        }
    }

    /// Transitions `u.stage` to `stage`, clears `u.acknowledged`, and emits `Output::StageEntered`.
    pub(super) fn set_stage_and_emit(&mut self, stage: Stage)
        requires
            old(self).queue_wf(),
            old(self).active.is_some(),
        ensures
            final(self).queue_wf(),
            final(self).records == old(self).records,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).active.is_some(),
            final(self).active.unwrap().stage == stage,
            final(self).active.unwrap().acknowledged@.len() == 0,
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().digest == old(self).active.unwrap().digest,
            final(self).active.unwrap().serving_epoch == old(self).active.unwrap().serving_epoch,
            final(self).active.unwrap().group == old(self).active.unwrap().group,
            final(self).active.unwrap().target_modules == old(self).active.unwrap().target_modules,
            final(self).active.unwrap().has_package_source == old(self).active.unwrap().has_package_source,
            final(self).active.unwrap().form == old(self).active.unwrap().form,
            final(self).active.unwrap().nodes == old(self).active.unwrap().nodes,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().failure == old(self).active.unwrap().failure,
            final(self).active.unwrap().commit_asked == old(self).active.unwrap().commit_asked,
            final(self).active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked,
            final(self).active.unwrap().trial_ns == old(self).active.unwrap().trial_ns,
            final(self).active.unwrap().switch_began_ns == old(self).active.unwrap().switch_began_ns,
            final(self).active.unwrap().switched_in_ns == old(self).active.unwrap().switched_in_ns,
            final(self).active.unwrap().trial_began_ns == old(self).active.unwrap().trial_began_ns,
            final(self).active.unwrap().uncompared == old(self).active.unwrap().uncompared,
            final(self).active.unwrap().claim_failed == old(self).active.unwrap().claim_failed,
            final(self).active.unwrap().program == old(self).active.unwrap().program,
    {
        if let Some(mut u) = self.active.take() {
            u.stage = stage;
            u.acknowledged.clear();
            let number = u.number;
            self.active = Some(u);
            self.emit(Output::StageEntered {
                update: number,
                stage,
            });
        }
    }
}

} // verus!
