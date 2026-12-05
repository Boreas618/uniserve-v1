//! Recoveries ([`UpdateForm::Recovery`]): restarting every replica at the recovered epoch,
//! settling the recovery and publishing it.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Phases {
    /// Starts a recovery ([`UpdateForm::Recovery`]): its epoch is recorded preparing and every
    /// replica's engine is started at it, each start an effect whose end is an input
    /// ([`Restart::started`], [`Restart::failed`]). With no replica to start, the epoch is released
    /// and the recovery abandoned at once.
    pub(super) fn start_recovery(&mut self, spec: UpdateSpec, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_none(),
            spec.form is Recovery,
        ensures
            final(self).wf(),
            match spec.form {
                UpdateForm::Recovery { epoch, .. } => spec_updater_start_recovery(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                    epoch,
                ),
                _ => false,
            },
    {
        let ghost pre = self.spec_view();
        let number = spec.number;
        let (epoch, replicas, hosts) = match spec.form {
            UpdateForm::Recovery { epoch, replicas, hosts } => (epoch, replicas, hosts),
            _ => return,
        };
        self.trial_observing = false;
        let modules = clone_string(&spec.target_modules);
        records_insert(
            &mut self.records,
            epoch,
            EpochRecord {
                status: EpochStatus::Preparing,
                modules,
                previous: None,
                generation: None,
            },
        );
        self.emit(Output::EpochRecorded {
            epoch,
            status: EpochStatus::Preparing,
            generation: None,
            build: None,
        });
        let starts = clone_replicas(replicas.as_slice());
        self.active = Some(ActiveUpdate {
            number,
            digest: spec.digest,
            serving_epoch: spec.serving_epoch,
            group: spec.group,
            target_modules: spec.target_modules,
            has_package_source: spec.has_package_source,
            stage: Stage::Preparing,
            form: ActiveForm::Recovery(Box::new(Recovery {
                epoch,
                replicas,
                hosts,
                started: Vec::new(),
                failed: Vec::new(),
            })),
            nodes: Vec::new(),
            acknowledged: Vec::new(),
            back: false,
            failure: None,
            commit_asked: false,
            rollback_asked: None,
            trial_ns: spec.trial_ns,
            switch_began_ns: None,
            switched_in_ns: None,
            trial_began_ns: None,
            uncompared: Vec::new(),
            claim_failed: None,
            unserved: Vec::new(),
            on_target: Vec::new(),
            storage_kept: Vec::new(),
            publish_failed: Vec::new(),
            program: None,
        });
        self.emit(Output::StageEntered {
            update: number,
            stage: Stage::Preparing,
        });
        proof {
            self.lemma_wf_implies_spec_inv();
            assert(self.spec_view().records.contains_key(epoch));
            assert(self.spec_view().records[epoch].status == EpochStatus::Preparing);
        }
        let ghost started_view = self.spec_view();
        // Every replica starts at once: the starts are independent of one another.
        let mut pending: Vec<(Ticket, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < starts.len()
            invariant
                0 <= i <= starts@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.spec_view() == started_view,
                self.spec_recovering(),
                self.active.unwrap().stage == Stage::Preparing,
                match &self.active.unwrap().form {
                    ActiveForm::Recovery(r) => r.started@.len() == 0,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
                pending@.len() == i,
            decreases starts@.len() - i,
        {
            let ticket = self.issue();
            self.emit(Output::Restart(Restart {
                ticket,
                replica: starts[i].0,
                host: clone_string(&starts[i].1),
                epoch,
            }));
            pending.push((ticket, starts[i].0));
            i = i + 1;
        }
        if pending.len() > 0 {
            self.continuation = Some(Continuation::Restarts { pending });
            proof {
                self.lemma_wf_implies_spec_inv();
                assert(self.spec_view().records == started_view.records);
            }
        } else {
            self.recovery_settle(now_ns);
        }
    }

    /// The start `ticket` of replica `replica`'s engine ended as `outcome` states: an engine that
    /// started is adopted into supervision as serving the recovery's epoch, and one that did not
    /// leaves its replica serving nothing. Once every start ended, the recovery settles.
    pub(super) fn recovery_restart_done(&mut self, ticket: Ticket, replica: u64, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
            old(self).spec_recovering(),
        ensures
            final(self).wf(),
            spec_updater_recovery_done(old(self).spec_view(), final(self).spec_view()),
    {
        let ghost pre = self.spec_view();
        proof { self.lemma_wf_implies_spec_inv(); }
        let rest = match &self.continuation {
            Some(Continuation::Restarts { pending }) => Self::restarts_but(pending.as_slice(), ticket),
            _ => return,
        };
        let (rest, found) = rest;
        if !found {
            return;
        }
        let (epoch, group, host) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(r) => (r.epoch, clone_string(&u.group), Self::replica_host(r.replicas.as_slice(), replica)),
                _ => return,
            },
            None => return,
        };
        let started = match &outcome {
            Outcome::Started(launch) => Some(*launch),
            _ => None,
        };
        let reason = outcome_reason(outcome);
        let ghost stage = self.active.unwrap().stage;
        if let Some(mut u) = self.active.take() {
            u.form = match u.form {
                ActiveForm::Recovery(mut r) => {
                    match started {
                        Some(launch) => r.started.push((replica, launch)),
                        None => r.failed.push(fmt_restart_failed(replica, reason.as_str())),
                    }
                    ActiveForm::Recovery(r)
                }
                other => other,
            };
            if started.is_none() {
                u.unserved.push((replica, reason));
            }
            self.active = Some(u);
        }
        proof {
            assert(self.active.unwrap().stage == stage);
            assert(self.spec_recovering());
        }
        if let Some(launch) = started {
            // The engine the leader started serves the epoch: supervision reports and stops it
            // like the engines the updater starts itself.
            self.emit(Output::Adopt {
                host,
                group,
                rank: 0,
                launch,
                epoch: Some(epoch),
            });
        }
        if rest.len() > 0 {
            self.continuation = Some(Continuation::Restarts { pending: rest });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.continuation = None;
        proof { self.lemma_wf_implies_spec_inv(); }
        self.recovery_settle(now_ns);
    }

    /// Every start of the recovery ended. When a replica's engine started, the epoch is recorded
    /// serving, requests are routed to it, the recovery commits and every host publishes the
    /// epoch, each publication an effect whose end is an input; when none started, the epoch is
    /// released and the recovery abandoned. A start that failed is the recovery's failure.
    pub(super) fn recovery_settle(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).spec_recovering(),
            old(self).active.unwrap().stage == Stage::Preparing,
        ensures
            final(self).wf(),
            ({
                let u = old(self).spec_view().active.unwrap();
                let post = final(self).spec_view();
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().recovery
                    &&& post.active.unwrap().target_epoch == u.target_epoch
                    &&& post.active.unwrap().stage == Stage::Committed
                    &&& !post.active.unwrap().back
                    &&& post.continuation == SpecContinuation::Publications
                    &&& post.ended == old(self).spec_view().ended
                    &&& post.records.contains_key(u.target_epoch)
                    &&& post.records[u.target_epoch].status == EpochStatus::Serving
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.records.contains_key(u.target_epoch)
                    &&& ((post.ended == spec_ended_append(old(self).spec_view().ended, (u.number, Stage::Committed))
                            && post.records[u.target_epoch].status == EpochStatus::Serving)
                        || (post.ended == spec_ended_append(old(self).spec_view().ended, (u.number, Stage::Abandoned))
                            && post.records[u.target_epoch].status == EpochStatus::Released))
                }
            }),
            // With no replica started, the recovery is abandoned.
            match &old(self).active.unwrap().form {
                ActiveForm::Recovery(r) => r.started@.len() == 0 ==> {
                    &&& final(self).active.is_none()
                    &&& final(self).continuation.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).spec_view().records.contains_key(r.epoch)
                    &&& final(self).spec_view().records[r.epoch].status == EpochStatus::Released
                    &&& final(self).spec_view().ended == spec_ended_append(
                        old(self).spec_view().ended,
                        (old(self).spec_view().active.unwrap().number, Stage::Abandoned),
                    )
                },
                _ => true,
            },
    {
        let ghost u0 = self.spec_view().active.unwrap();
        let (epoch, started_any, failed, hosts, modules) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Recovery(r) => (
                    r.epoch,
                    r.started.len() > 0,
                    clone_string_vec(r.failed.as_slice()),
                    clone_string_vec(r.hosts.as_slice()),
                    clone_string(&u.target_modules),
                ),
                _ => return,
            },
            None => return,
        };
        if let Some(mut u) = self.active.take() {
            if failed.len() > 0 {
                u.failure = Some(Failure::new(FailureKind::SpawnFailed, join_strings(failed.as_slice())));
            } else if !started_any {
                u.failure = Some(Failure::new(
                    FailureKind::SpawnFailed,
                    "the recovery had no replica to start".to_owned(),
                ));
            }
            self.active = Some(u);
        }
        let status = if started_any { EpochStatus::Serving } else { EpochStatus::Released };
        records_insert(
            &mut self.records,
            epoch,
            EpochRecord {
                status,
                modules,
                previous: None,
                generation: None,
            },
        );
        self.emit(Output::EpochRecorded {
            epoch,
            status,
            generation: None,
            build: None,
        });
        proof {
            assert(self.spec_view().records.contains_key(epoch));
            assert(self.spec_view().records[epoch].status == status);
        }
        if !started_any {
            self.set_stage_and_emit(Stage::Abandoned);
            self.finish_if_ended(now_ns);
            return;
        }
        self.emit(Output::Route { epoch, share: WHOLE });
        proof { self.lemma_wf_implies_spec_inv(); }
        let ghost committed_view = self.spec_view();
        // Every host publishes the epoch at once: the publications are independent. The
        // recovery commits as they are asked for, and ends once each ended.
        let mut pending: Vec<Ticket> = Vec::new();
        let mut h: usize = 0;
        while h < hosts.len()
            invariant
                0 <= h <= hosts@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.spec_view() == committed_view,
                self.spec_recovering(),
                self.active.unwrap().stage == Stage::Preparing,
                pending@.len() == h,
            decreases hosts@.len() - h,
        {
            let ticket = self.issue();
            self.emit(Output::Publish(Publish {
                ticket,
                host: clone_string(&hosts[h]),
                epoch,
            }));
            pending.push(ticket);
            h = h + 1;
        }
        if pending.len() > 0 {
            self.continuation = Some(Continuation::Publications { pending });
            self.set_stage_and_emit(Stage::Committed);
            proof { self.lemma_wf_implies_spec_inv(); }
        } else {
            self.set_stage_and_emit(Stage::Committed);
            self.finish_if_ended(now_ns);
        }
    }

    /// The publication `ticket` of the committed recovery's epoch on `host` ended as `outcome`
    /// states: one that failed is reported. Once every publication ended, the recovery ends.
    pub(super) fn recovery_published(&mut self, ticket: Ticket, host: String, outcome: Outcome, now_ns: u64)
        requires
            old(self).wf(),
            old(self).spec_recovering(),
        ensures
            final(self).wf(),
            spec_updater_recovery_done(old(self).spec_view(), final(self).spec_view()),
    {
        proof { self.lemma_wf_implies_spec_inv(); }
        let (rest, found) = match &self.continuation {
            Some(Continuation::Publications { pending }) => Self::tickets_without(pending.as_slice(), ticket),
            _ => return,
        };
        if !found {
            return;
        }
        let failed = match &outcome {
            Outcome::Done => false,
            _ => true,
        };
        if failed {
            let reason = outcome_reason(outcome);
            if let Some(mut u) = self.active.take() {
                u.publish_failed.push(fmt_host_msg(host.as_str(), reason.as_str()));
                self.active = Some(u);
            }
        }
        if rest.len() > 0 {
            self.continuation = Some(Continuation::Publications { pending: rest });
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        self.continuation = None;
        self.finish_if_ended(now_ns);
    }

    /// The restarts `pending` but `ticket`'s, and whether `ticket` was among them.
    pub(super) fn restarts_but(pending: &[(Ticket, u64)], ticket: Ticket) -> (res: (Vec<(Ticket, u64)>, bool))
        ensures
            res.0@.len() <= pending@.len(),
            !res.1 ==> res.0@.len() == pending@.len(),
    {
        let mut rest: Vec<(Ticket, u64)> = Vec::new();
        let mut found = false;
        let mut i: usize = 0;
        while i < pending.len()
            invariant
                0 <= i <= pending@.len(),
                rest@.len() <= i,
                !found ==> rest@.len() == i,
            decreases pending@.len() - i,
        {
            if pending[i].0 == ticket {
                found = true;
            } else {
                rest.push(pending[i]);
            }
            i = i + 1;
        }
        (rest, found)
    }

    /// The tickets `pending` but `ticket`, and whether `ticket` was among them.
    pub(super) fn tickets_without(pending: &[Ticket], ticket: Ticket) -> (res: (Vec<Ticket>, bool))
        ensures
            res.0@.len() <= pending@.len(),
    {
        let mut rest: Vec<Ticket> = Vec::new();
        let mut found = false;
        let mut i: usize = 0;
        while i < pending.len()
            invariant
                0 <= i <= pending@.len(),
                rest@.len() <= i,
            decreases pending@.len() - i,
        {
            if pending[i] == ticket {
                found = true;
            } else {
                rest.push(pending[i]);
            }
            i = i + 1;
        }
        (rest, found)
    }

    /// Whether `ticket` is a publication of the committed recovery in flight.
    pub(super) fn publishes(&self, ticket: Ticket) -> bool {
        match &self.continuation {
            Some(Continuation::Publications { pending }) => {
                let mut i: usize = 0;
                while i < pending.len()
                    invariant
                        0 <= i <= pending@.len(),
                    decreases pending@.len() - i,
                {
                    if pending[i] == ticket {
                        return true;
                    }
                    i = i + 1;
                }
                false
            }
            _ => false,
        }
    }

    /// The host of replica `replica`'s engine among the recovery's `replicas`.
    pub(super) fn replica_host(replicas: &[(u64, String)], replica: u64) -> String {
        let mut i: usize = 0;
        while i < replicas.len()
            invariant
                0 <= i <= replicas@.len(),
            decreases replicas@.len() - i,
        {
            if replicas[i].0 == replica {
                return clone_string(&replicas[i].1);
            }
            i = i + 1;
        }
        String::new()
    }

    pub(super) fn prepared(u: &ActiveUpdate) -> (res: bool)
        ensures
            res ==> match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(t) => t.targets@.len() > 0,
                ActiveForm::Recovery(_) => false,
            },
    {
        match &u.form {
            ActiveForm::Generation => u.acknowledged.len() == u.nodes.len(),
            ActiveForm::Epoch(t) => !t.targets.is_empty() && t.parked.len() == t.targets.len(),
            // A recovery does not prepare: its replicas start directly at its epoch.
            ActiveForm::Recovery(_) => false,
        }
    }
}

} // verus!
