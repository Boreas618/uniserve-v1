//! Reading the ledger, and the inputs a loan's holder, its reaper and a revocation give: the
//! constructors a backend calls to answer an output, each consuming what it answers.

// The machine's types and tables.
use super::*;

// ---------------------------------------------------------------------------
// Reading the ledger, and answering a loan
// ---------------------------------------------------------------------------

impl Ledger {
    /// The authoritative record of `resource`, if it exists.
    pub fn record(&self, resource: ObjectId) -> Option<Auth> {
        self.resources.get(&resource).copied()
    }

    /// The fragment of `resource` lent to loan `generation`, if it is live.
    pub fn fragment(&self, generation: Generation, resource: ObjectId) -> Option<Fragment> {
        self.fragments.get(&(generation, resource)).copied()
    }

    /// The quota `quota`, if it exists.
    pub fn quota(&self, quota: QuotaId) -> Option<Quota> {
        self.quotas.get(&quota).copied()
    }

    /// Whether loan `generation` is live: lent and not yet ended.
    pub fn is_live(&self, generation: Generation) -> bool {
        self.loans.contains_key(&generation)
    }

    /// The implementations covered at mount point `point`, the deepest first.
    pub fn covered(&self, point: ObjectId) -> Vec<u64> {
        let depth = self.record(point).map_or(0, |rec| rec.depth);
        (0..depth)
            .filter_map(|i| self.covered.get(&(point, i)).copied())
            .collect()
    }

    /// Every resource with its record.
    pub fn resources(&self) -> impl Iterator<Item = (ObjectId, Auth)> + '_ {
        self.resources.iter().map(|(r, rec)| (*r, *rec))
    }

    /// Every live fragment.
    pub fn fragments(&self) -> impl Iterator<Item = Fragment> + '_ {
        self.fragments.iter().map(|(_, f)| *f)
    }

    /// Every quota.
    pub fn quotas(&self) -> impl Iterator<Item = (QuotaId, Quota)> + '_ {
        self.quotas.iter().map(|(q, quota)| (*q, *quota))
    }

    /// The live loans' generations with their holder, term and resources.
    pub fn loans(&self) -> impl Iterator<Item = (Generation, Holder, Term, &[ObjectId])> + '_ {
        self.loans
            .iter()
            .map(|(g, l)| (*g, l.holder, l.term, l.resources.as_slice()))
    }

    /// How many inputs the ledger refused.
    pub fn refusals(&self) -> u64 {
        self.refusals
    }
}

impl Loan {
    /// The loan's generation: its name on the ledger, never given to another loan.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    pub fn holder(&self) -> Holder {
        self.holder
    }

    pub fn term(&self) -> Term {
        self.term
    }

    /// The resources lent, each with the access lent.
    pub fn items(&self) -> &[(ObjectId, Access)] {
        &self.items
    }

    /// Asks to act on `resource` with `access` through this loan: the ledger allows it only if
    /// the loan holds a fragment of `resource` that permits `access`.
    pub fn authorize(&self, resource: ObjectId, access: Access) -> Input {
        Input::Act(Action {
            holder: self.holder,
            generation: self.generation,
            resource,
            access,
        })
    }

    /// The borrower returns every fragment: a call returned, a completion was reported, an
    /// implementation was unmounted.
    pub fn returned(self) -> Input {
        Input::Return(Return {
            generation: self.generation,
        })
    }

    /// A decision's answer as numbers (for an answer that crossed a module boundary as indices
    /// and was converted back): each pick `(candidate, target)` assigns a candidate whose
    /// assignment this loan may rearrange to a resource this loan was lent. The ledger accepts it
    /// only if it is built from this loan's candidates.
    pub fn rearranged(self, picks: Vec<(ObjectId, ObjectId)>) -> Input {
        Input::Rearrange(Rearrangement {
            generation: self.generation,
            picks,
        })
    }

    /// Lends this decision loan's resources to `choose` as the [`Candidates`] of one decision,
    /// and gives back its answer as the decision's rearrangement: each target with the candidates
    /// assigned to it.
    ///
    /// `choose` is generic over the decision's brand, so every pick it returns is one of this
    /// loan's candidates and names it once ([`crate::decision`]): its answer is built from the
    /// lent candidates by construction, which is what Theorem 1 requires of a plugin. The ledger
    /// still checks that each assigned candidate is one whose assignment the loan may rearrange.
    pub fn rearrange<F>(self, choose: F) -> Input
    where
        F: for<'s> FnOnce(
            Candidates<'s, (ObjectId, Access)>,
        ) -> Vec<(
            Pick<'s, (ObjectId, Access)>,
            Vec<Pick<'s, (ObjectId, Access)>>,
        )>,
    {
        let views = self.items.clone();
        let picks = Brand::new(|brand| {
            let answer = choose(brand.lease(views.clone()));
            let mut picks = Vec::new();
            for (target, assigned) in answer {
                let target = views[brand.integer(target)].0;
                for candidate in assigned {
                    picks.push((views[brand.integer(candidate)].0, target));
                }
            }
            picks
        });
        self.rearranged(picks)
    }
}

impl Reaper {
    /// The generation of the loan watched.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    pub fn term(&self) -> Term {
        self.term
    }

    /// The local process that held the loan exited with `status` (from `waitpid`): evidence of
    /// its end, which only its supervisor observes.
    pub fn exited(self, status: i32) -> Input {
        Input::End(Evidence {
            generation: self.generation,
            status: Some(status),
        })
    }

    /// The plugin call that held the loan ended without an answer: it trapped, ran out of its
    /// instruction budget or passed its wall-clock bound, which the runtime that runs it observes.
    pub fn expired(self) -> Input {
        Input::Expire(Expiry {
            generation: self.generation,
        })
    }

    /// The borrower passed its time bound. This is a report, not evidence: the watch stays, and
    /// the ledger answers with a [`Revocation`].
    pub fn suspected(&self) -> Input {
        Input::TimedOut(Timeout {
            generation: self.generation,
        })
    }
}

impl Revocation {
    /// The generation of the loan whose borrower is fenced.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    /// The borrower's access was revoked (a remote host's memory registration, writes relayed
    /// under the loan's generation): its late writes have no effect, which is evidence of its end.
    pub fn revoked(self) -> Input {
        Input::End(Evidence {
            generation: self.generation,
            status: None,
        })
    }
}

impl Evidence {
    pub fn generation(&self) -> Generation {
        self.generation
    }

    /// The exit status, for evidence from a local process.
    pub fn status(&self) -> Option<i32> {
        self.status
    }
}

impl Action {
    pub fn holder(&self) -> Holder {
        self.holder
    }

    pub fn generation(&self) -> Generation {
        self.generation
    }

    pub fn resource(&self) -> ObjectId {
        self.resource
    }

    pub fn access(&self) -> Access {
        self.access
    }
}
