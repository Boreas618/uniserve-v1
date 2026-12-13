//! Retentions ([`Input::Retain`]): stopping the engines a retention names and keeping the
//! weights on their hosts once each engine is proven ended.

// The transitions' imports, the updater's types and its specification.
use super::*;

verus! {

impl Updater {
    /// Whether `ticket` is a stop or a retention of the retention in flight.
    pub(super) fn retains(&self, ticket: EffectId) -> bool {
        let mut found = false;
        if let Some(retention) = &self.retention {
            let mut i: usize = 0;
            while i < retention.stopping.len()
                invariant
                    0 <= i <= retention.stopping@.len(),
                decreases retention.stopping@.len() - i,
            {
                if retention.stopping[i].0 == ticket {
                    found = true;
                }
                i = i + 1;
            }
            let mut k: usize = 0;
            while k < retention.keeping.len()
                invariant
                    0 <= k <= retention.keeping@.len(),
                decreases retention.keeping@.len() - k,
            {
                if retention.keeping[k] == ticket {
                    found = true;
                }
                k = k + 1;
            }
        }
        found
    }

    /// Every host of `hosts` with every epoch of `epochs`.
    pub(super) fn host_epochs(hosts: &[String], epochs: &[u64]) -> Vec<(String, u64)> {
        let mut pairs: Vec<(String, u64)> = Vec::new();
        let mut h: usize = 0;
        while h < hosts.len()
            invariant
                0 <= h <= hosts@.len(),
            decreases hosts@.len() - h,
        {
            let mut e: usize = 0;
            while e < epochs.len()
                invariant
                    0 <= e <= epochs@.len(),
                    h < hosts@.len(),
                decreases epochs@.len() - e,
            {
                pairs.push((clone_string(&hosts[h]), epochs[e]));
                e = e + 1;
            }
            h = h + 1;
        }
        pairs
    }

    /// Takes a retention ([`Input::Retain`]): every engine of `engines` that is not among
    /// `ended` is stopped, and the hosts keep the weights once each was proven ended. A
    /// retention while another, or a retirement, is in flight is refused.
    pub(super) fn retain(&mut self, engines: Vec<(String, u64)>, ended: Vec<u64>, epochs: Vec<u64>, hosts: Vec<String>)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
    {
        if self.retention.is_some() || self.retire.claims.is_some() {
            let mut reason = String::new();
            reason.push_str("another retention or a retirement is in flight");
            self.emit(Output::Retained {
                epochs,
                kept: false,
                reason,
            });
            return;
        }
        let mut stopping: Vec<(EffectId, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < engines.len()
            invariant
                0 <= i <= engines@.len(),
                Self::step_wf(*old(self), *self),
                self.spec_view() == old(self).spec_view(),
            decreases engines@.len() - i,
        {
            let launch = engines[i].1;
            if !u64_vec_contains(ended.as_slice(), launch) {
                let ticket = self.issue();
                self.emit(Output::Stop(Stop {
                    ticket,
                    group: clone_string(&engines[i].0),
                    launch,
                }));
                stopping.push((ticket, launch));
            }
            i = i + 1;
        }
        self.retention = Some(Retention {
            epochs,
            hosts,
            stopping,
            unproven: Vec::new(),
            began: false,
            keeping: Vec::new(),
            failed: Vec::new(),
        });
        self.retention_progress();
    }

    /// Moves the retention in flight on: once no stop is in flight, the hosts keep the weights
    /// when every engine was proven ended, and the retention ends otherwise; once no retention
    /// is in flight either, it ends.
    pub(super) fn retention_progress(&mut self)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
    {
        let mut retention = match self.retention.take() {
            Some(retention) => retention,
            None => return,
        };
        if retention.stopping.len() > 0 || retention.keeping.len() > 0 {
            self.retention = Some(retention);
            return;
        }
        if !retention.began {
            if retention.unproven.len() > 0 {
                self.emit(Output::Retained {
                    epochs: retention.epochs,
                    kept: false,
                    reason: fmt_retention_unproven(retention.unproven.as_slice()),
                });
                return;
            }
            retention.began = true;
            let pairs = Self::host_epochs(retention.hosts.as_slice(), retention.epochs.as_slice());
            let mut i: usize = 0;
            while i < pairs.len()
                invariant
                    0 <= i <= pairs@.len(),
                    Self::step_wf(*old(self), *self),
                    self.spec_view() == old(self).spec_view(),
                decreases pairs@.len() - i,
            {
                let ticket = self.issue();
                self.emit(Output::KeepWeights(KeepWeights {
                    ticket,
                    host: clone_string(&pairs[i].0),
                    epoch: pairs[i].1,
                }));
                retention.keeping.push(ticket);
                i = i + 1;
            }
            if retention.keeping.len() > 0 {
                self.retention = Some(retention);
                return;
            }
        }
        let kept = retention.failed.len() == 0;
        let reason = join_strings(retention.failed.as_slice());
        self.emit(Output::Retained {
            epochs: retention.epochs,
            kept,
            reason,
        });
    }

    /// The stop `ticket` of the retention's engine of `launch` ended as `outcome` states: one
    /// whose end is not proven keeps the epochs' weights from being kept.
    pub(super) fn retention_stopped(&mut self, ticket: EffectId, launch: u64, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
    {
        let proven = match &outcome {
            Outcome::Done => true,
            _ => false,
        };
        let reason = outcome_reason(outcome);
        if let Some(mut retention) = self.retention.take() {
            let (rest, _) = filter_ticket_pairs(retention.stopping.as_slice(), ticket);
            retention.stopping = rest;
            if !proven {
                retention.unproven.push(fmt_stop_unproven(launch, reason.as_str()));
            }
            self.retention = Some(retention);
        }
        self.retention_progress();
    }

    /// The retention `ticket` on `host` ended as `outcome` states. A `Kept` reply carrying a
    /// non-empty `refused` reason is recorded as a failure rather than silently discarded.
    pub(super) fn retention_kept(&mut self, ticket: EffectId, host: String, outcome: Outcome)
        requires
            old(self).wf(),
        ensures
            Self::step_wf(*old(self), *final(self)),
            final(self).spec_view() == old(self).spec_view(),
    {
        let failed = match &outcome {
            Outcome::Done => false,
            Outcome::Kept { refused, .. } => !refused.as_str().is_empty(),
            _ => true,
        };
        let reason = outcome_reason(outcome);
        if let Some(mut retention) = self.retention.take() {
            let (rest, _) = filter_u64(retention.keeping.as_slice(), ticket);
            retention.keeping = rest;
            if failed {
                retention.failed.push(fmt_host_msg(host.as_str(), reason.as_str()));
            }
            self.retention = Some(retention);
        }
        self.retention_progress();
    }
}

} // verus!
