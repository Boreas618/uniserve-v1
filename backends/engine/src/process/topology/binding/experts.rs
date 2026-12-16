//! Expert redistribution and LoRA adapter binding for [`WeightBinding`].

use std::collections::BTreeSet;

use super::*;
use platform::Background;
use weights::WeightLoader as _;

impl WeightBinding {
    /// Pairs the weights of a load of `target`, another expert order of the served checkpoint,
    /// with the ones that serve, on every rank of this process, moving no byte: the model's load
    /// runs over storage on the meta device, which states the weights it reaches without reading
    /// a payload, and a stack may hold the same parts in another order.
    ///
    /// # Errors
    ///
    /// When the target cannot be the served model: the sentence names its first difference.
    fn pair_here(&self, background: &Background, target: Target) -> Result<Replacement> {
        let mut ranks = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            let (model, weights, serving) = (
                Arc::clone(&rank.model),
                Arc::clone(&rank.weights),
                lock(&rank.serving).clone(),
            );

            let meta = MetaWeights::new();
            model
                .load(background, &target, &meta)
                .map_err(Error::Invalid)?;
            let order = meta.into_order();

            let pairs = paired(&serving, &order).map_err(|difference| {
                Error::Invalid(format!(
                    "{} loads other tensors than the served model: {difference}",
                    target.checkpoint.display()
                ))
            })?;

            // A replacement of a weight of its own takes an allocation of its length, and one of
            // a packed weight its share of an allocation.
            let mut bytes: u64 = 0;
            for (serving, _) in &pairs {
                bytes = bytes.saturating_add(weights.replacement_bytes(background, serving)?);
            }
            ranks.push(Share {
                pairs,
                order,
                bytes,
            });
        }

        Ok(Replacement {
            target,
            ranks,
            loaded: false,
        })
    }

    /// Publishes what `replacement` changes on every rank of this process, each rank on a thread
    /// of its own: the batches go on reading the weights that serve.
    ///
    /// # Errors
    ///
    /// When a rank's load fails: everything this load published is released, and the ranks serve
    /// on as they did.
    fn load_here(
        &self,
        background: &Background,
        mut replacement: Replacement,
    ) -> Result<Replacement> {
        let target = replacement.target.clone();

        // One rank's share of the load, copied out so no serving lock is held while the loads run.
        type Inputs = (Arc<dyn ModelLoad>, Arc<WeightStore>, Vec<(WeightKey, bool)>);
        let inputs: Vec<Inputs> = self
            .ranks
            .iter()
            .map(|rank| {
                (
                    Arc::clone(&rank.model),
                    Arc::clone(&rank.weights),
                    lock(&rank.serving).clone(),
                )
            })
            .collect();
        replacement.loaded = true;

        // The ranks derive what copies give them from one copy manifest of the host, which they
        // meet to compute ([`crate::storage::derive::host`]).
        let shares = crate::storage::derive::host::HostPlan::shares(inputs.len());
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let orders: Vec<Result<Vec<(WeightKey, bool)>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = inputs
                .iter()
                .zip(shares)
                .enumerate()
                .map(|(member, ((model, weights, serving), share))| {
                    let target = &target;
                    let slot_ctx = slot_ctx.clone();
                    background.spawn_in(scope, move |background| {
                        let _ctx = slot_ctx.enter();
                        reload(
                            background,
                            model.as_ref(),
                            weights,
                            serving,
                            target,
                            (member, share),
                        )
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(Error::Invariant("a rank's weight load panicked".into()))
                    })
                })
                .collect()
        });

        let mut failure = None;
        for (share, order) in replacement.ranks.iter().zip(orders) {
            match order {
                // The pairing and the load are one code path over one checkpoint, so a difference
                // here is a checkpoint that changed between them.
                Ok(order) if order == share.order => {}
                Ok(_) => {
                    failure.get_or_insert_with(|| {
                        format!(
                            "{} changed while it loaded: its weights are not the ones paired",
                            target.checkpoint.display()
                        )
                    });
                }
                Err(error) => {
                    failure.get_or_insert(error.to_string());
                }
            }
        }

        if let Some(failure) = failure {
            self.discard_here(background, replacement);
            return Err(Error::Invalid(format!(
                "the weights of {} did not load: {failure}",
                target.checkpoint.display()
            )));
        }
        Ok(replacement)
    }

    /// Ends a replacement of this process's ranks that will not serve: what its load published
    /// goes back, and the ranks serve on.
    fn discard_here(&self, background: &Background, replacement: Replacement) {
        if !replacement.loaded {
            return;
        }

        for (rank, share) in self.ranks.iter().zip(&replacement.ranks) {
            let weights = Arc::clone(&rank.weights);
            let published: Vec<WeightKey> =
                share.pairs.iter().map(|(_, new)| new.clone()).collect();

            if let Err(error) = weights.forget(background, &published) {
                tracing::warn!(%error, "an abandoned weight load's storage was not released");
            }
        }
    }

    /// The reports of a change of every rank's weights: this process's (`here`) and each peer's
    /// (`responds`), in rank order. A peer that changed part of the way leaves the deployment's
    /// weights no one order's, which poisons this binding as a rank of its own would.
    fn reported(
        &self,
        here: Result<Vec<WeightsUpdated>>,
        responses: Vec<(u32, PendingResponse)>,
    ) -> Result<Vec<WeightsUpdated>> {
        let there = collect_replies(responses, |reply| match reply {
            OperatedReply::WeightsUpdated(reports) => Ok(reports),
            other => Err(other),
        });
        if let Err(error) = &there {
            lock(&self.models.poisoned).get_or_insert_with(|| error.to_string());
        } else if let Err(error) = &here
            && !self.mesh.is_empty()
        {
            // Local commit failed while at least one peer committed the new expert order.
            lock(&self.models.poisoned).get_or_insert_with(|| error.to_string());
        }
        let (mut reports, peers) = both(here, there)?;
        reports.extend(peers.into_iter().flatten());
        Ok(reports)
    }

    /// Maps `replacement`'s weights at the addresses of the ones they replace, on every rank's
    /// worker between two of its jobs, has the runners recompute what they derive from them,
    /// and returns each rank's report.
    fn rebind(&self, replacement: Replacement) -> Result<Vec<WeightsUpdated>> {
        let Replacement { target, ranks, .. } = replacement;

        // What a runner derives from its weights is computed in its graph pool, which a suspended
        // rank has unmapped: the restore recomputes it.
        let suspended = self.graphs_suspended.load(Ordering::Acquire);
        if suspended {
            self.derived_stale.store(true, Ordering::Release);
        }

        let moved = self.each_quiesced("putting the new weights in place", |index, rank| {
            let weights = Arc::clone(&rank.weights);
            let pairs = ranks
                .get(index)
                .map(|share| share.pairs.clone())
                .unwrap_or_default();

            Box::new(
                move |background: &Background,
                      quiet: Option<&platform::Quiet>,
                      runners: &mut [Box<dyn Runner>]| {
                    // The worker runs this between two jobs; the observation states that the device
                    // ran every use the rank gave it, which the region permission map asks of each
                    // weight mapping it replaces.
                    let moved = match quiet {
                        Some(quiet) if quiet.device() == weights.device() => {
                            weights.rebind(background, &pairs, quiet)?
                        }
                        _ => {
                            let quiet = platform::quiesce(background, weights.device())?;
                            weights.rebind(background, &pairs, &quiet)?
                        }
                    };
                    // The graphs read the weights at the addresses that were mapped again.
                    crate::profiling::storage_remapped();

                    if !suspended {
                        for runner in runners.iter_mut() {
                            runner.weights_changed()?;
                        }
                    }
                    Ok(moved)
                },
            )
        });
        let moved = match moved {
            Ok(moved) => moved,
            Err(error) => {
                *lock(&self.models.poisoned) = Some(error.to_string());
                return Err(error);
            }
        };

        for (rank, share) in self.ranks.iter().zip(ranks) {
            *lock(&rank.serving) = share.order;
        }

        let mut reports = Vec::with_capacity(moved.len());
        for (rank, moved) in self.ranks.iter().zip(moved) {
            reports.push(WeightsUpdated {
                group: rank.client.scope_group(),
                rank: rank.client.scope_rank(),
                moved,
            });
        }

        *lock(&self.models.target) = target;
        Ok(reports)
    }

    /// Pairs a redistribution of the routed experts: checks `orders`, states what each rank needs,
    /// and holds the replacement until its copies start.
    ///
    /// # Errors
    ///
    /// When an order is no permutation of its layer's experts, or names no routed layer; nothing
    /// changed.
    pub(crate) fn prepare_experts(
        &self,
        background: &Background,
        orders: &BTreeMap<String, Vec<u32>>,
    ) -> Result<Vec<ExpertAllocation>> {
        let mut experts = lock(&self.models.experts);
        if experts.is_some() {
            return Err(Error::State("an expert redistribution is already prepared"));
        }

        let layers = {
            let rank = self
                .ranks
                .first()
                .ok_or(Error::State("no rank is served"))?;
            rank.model.expert_layers()
        };
        let redundant = self.target().redundant_experts;
        for (layer, order) in orders {
            let Some(count) = layers.get(layer) else {
                return Err(Error::Invalid(format!(
                    "{layer:?} is not a routed expert layer"
                )));
            };
            let expected = (*count as usize).saturating_add(redundant as usize);
            let distinct: BTreeSet<u32> = order.iter().copied().collect();
            if order.len() != expected
                || distinct.len() != *count as usize
                || distinct.iter().any(|expert| expert >= count)
            {
                return Err(Error::Invalid(format!(
                    "the order of {layer} must cover all {count} experts in {expected} physical \
                     slots"
                )));
            }
        }

        let mut target = self.target();
        target.experts.extend(orders.clone());
        let replacement = self.pair_here(background, target)?;

        let mut reports = Vec::with_capacity(self.ranks.len());
        for (rank, share) in self.ranks.iter().zip(&replacement.ranks) {
            reports.push(ExpertAllocation {
                orders: orders.clone(),
                gpu: rank.device_uuid()?,
                bytes: share.bytes,
            });
        }

        *experts = Some(Experts::Paired(replacement));
        Ok(reports)
    }

    /// Runs the copies of the prepared redistribution beside the serving batches, on the calling
    /// operation's thread, and returns once they completed: the new weights then wait for the
    /// common boundary of their commit.
    ///
    /// # Errors
    ///
    /// When no redistribution is prepared or it started already; when a rank's copies failed,
    /// or an abort came while they ran: the redistribution is over, its storage released, and the
    /// routing did not change.
    pub(crate) fn start_experts(&self, background: &Background) -> Result<()> {
        let replacement = {
            let mut experts = lock(&self.models.experts);
            match experts.take() {
                Some(Experts::Paired(replacement)) => {
                    *experts = Some(Experts::Copying { aborted: false });
                    replacement
                }
                other => {
                    *experts = other;
                    return Err(Error::State("no expert redistribution waits to start"));
                }
            }
        };

        let copied = self.load_here(background, replacement);

        let mut experts = lock(&self.models.experts);
        let aborted = matches!(*experts, Some(Experts::Copying { aborted: true }));
        let started = match copied {
            Ok(replacement) if aborted => {
                self.discard_here(background, replacement);
                *experts = None;
                Err(Error::State("the expert redistribution was aborted"))
            }
            Ok(replacement) => {
                *experts = Some(Experts::Ready(replacement));
                Ok(())
            }
            Err(error) => {
                *experts = None;
                Err(error)
            }
        };
        drop(experts);
        self.models.experts_copied.notify_all();
        started
    }

    /// Ends a redistribution that will not commit: the incoming storage goes, and the routing and
    /// the weights that serve are untouched. Copies that run are told to end, and waited for: they
    /// own their storage until they end.
    ///
    /// # Errors
    ///
    /// When the copies' thread panicked while it held the redistribution's state.
    pub(crate) fn abort_experts(&self, background: &Background) -> Result<()> {
        let mut experts = lock(&self.models.experts);
        match experts.take() {
            Some(Experts::Paired(replacement) | Experts::Ready(replacement)) => {
                drop(experts);
                self.discard_here(background, replacement);
            }
            Some(Experts::Copying { .. }) => {
                *experts = Some(Experts::Copying { aborted: true });
                let _ended = self
                    .models
                    .experts_copied
                    .wait_while(experts, |experts| {
                        matches!(experts, Some(Experts::Copying { .. }))
                    })
                    .map_err(|_| Error::Invariant("the expert copies panicked".into()))?;
            }
            None => {}
        }

        Ok(())
    }

    /// Puts the finished redistribution in place on every rank, the peers' included, each of
    /// which made its own, and returns each rank's report, in rank order. The caller has paused
    /// every scheduler, so the new order serves from one common boundary.
    ///
    /// # Errors
    ///
    /// As [`Self::commit_experts_here`], on any rank.
    pub(crate) fn commit_experts(
        &self,
        background: &Background,
        order: &BTreeMap<String, Vec<u32>>,
    ) -> Result<Vec<WeightsUpdated>> {
        let responses = self.ask_peers(None, || DataOperation::CommitExperts {
            order: order.clone(),
        })?;
        let here = self.commit_experts_here(background, order);
        self.reported(here, responses)
    }

    /// Puts the finished redistribution of this process's ranks in place and returns each rank's
    /// report.
    ///
    /// # Errors
    ///
    /// When its copies have not completed, or `order` is not the one they were made for; when a
    /// rank's mappings change part of the way, which poisons the epoch.
    pub(super) fn commit_experts_here(
        &self,
        background: &Background,
        order: &BTreeMap<String, Vec<u32>>,
    ) -> Result<Vec<WeightsUpdated>> {
        let state = lock(&self.models.experts).take();
        let replacement = match state {
            Some(Experts::Ready(replacement)) => replacement,
            other => {
                *lock(&self.models.experts) = other;
                return Err(Error::State("the expert copies have not completed"));
            }
        };

        if replacement.target.experts != *order {
            self.discard_here(background, replacement);
            return Err(Error::Interface(
                "the committed order is not the one the copies were made for".into(),
            ));
        }
        self.rebind(replacement)
    }

    /// Publishes the LoRA adapter `payload` names into its slot, on every rank.
    ///
    /// `path` is a PEFT adapter directory, as vLLM's `load_lora_adapter` names one, and its
    /// tensors are its [`PEFT_ADAPTER_FILE`]. They take the path every weight takes: the Storage
    /// Server retains them under a key of their file and the rank maps them read-only, so a second
    /// engine of the deployment loading the same file shares them, and an unload returns them.
    ///
    /// # Errors
    ///
    /// When the payload names no path or slot, or the directory holds no adapter file; nothing
    /// stays loaded.
    pub(crate) fn load_adapter(
        &self,
        background: &Background,
        slot: u32,
        path: &std::path::Path,
    ) -> Result<Vec<AdapterReport>> {
        if path.as_os_str().is_empty() {
            return Err(Error::Invalid("an adapter's load names no path".into()));
        }
        let checkpoint = weights::Checkpoint::open_file(&path.join(PEFT_ADAPTER_FILE))
            .map_err(|error| rejected("reading the adapter", error))?;
        if checkpoint.is_empty() {
            return Err(Error::Invalid(format!(
                "{} holds no adapter tensors",
                path.display()
            )));
        }
        let names: Vec<String> = checkpoint.names().map(str::to_owned).collect();

        let mut adapters = Vec::with_capacity(self.ranks.len());
        let mut responses = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            let (client, device) = (Arc::clone(&rank.client), rank.device);

            let loaded = WeightStore::new(client, device)
                .and_then(|store| Self::load_adapter_on(background, &checkpoint, &names, store));
            match loaded {
                Ok(adapter) => {
                    responses.push(AdapterReport {
                        slot,
                        tensors: Some(u32::try_from(adapter.tensors.len()).unwrap_or(u32::MAX)),
                    });
                    adapters.push(adapter);
                }
                Err(error) => {
                    Self::unload(background, slot, adapters);
                    return Err(error);
                }
            }
        }

        tracing::info!(
            slot,
            path = %path.display(),
            tensors = names.len(),
            "loaded an adapter's tensors"
        );
        if let Some(replaced) = lock(&self.models.adapters).insert(slot, adapters) {
            Self::unload(background, slot, replaced);
        }
        Ok(responses)
    }

    /// Loads the tensors `names` of the adapter `checkpoint` through `store`, one rank's. A load
    /// that fails releases what it published.
    fn load_adapter_on(
        background: &Background,
        checkpoint: &weights::Checkpoint,
        names: &[String],
        store: WeightStore,
    ) -> Result<Adapter> {
        let mut tensors = BTreeMap::new();
        let loaded = (|| -> Result<()> {
            let bound = store.bound(background);
            let loader = weights::CheckpointLoader::new(checkpoint, &bound, None);
            for name in names {
                let shape = checkpoint
                    .tensor(name)
                    .ok_or_else(|| Error::Invariant(format!("no tensor {name}")))?
                    .shape
                    .clone();
                let source = weights::WeightSource::Region {
                    tensor: name.clone(),
                    start: 0,
                    shape: shape.clone(),
                };

                let tensor = loader.load(
                    name,
                    &source,
                    weights::Layout::ROW_MAJOR,
                    &shape,
                    None,
                    false,
                )?;
                tensors.insert(name.clone(), tensor);
            }
            Ok(())
        })();

        // A load that failed publishes none of the allocations it packed: its weights are
        // forgotten.
        let finished = loaded.and_then(|()| store.finish(background));
        match finished {
            Ok(order) => Ok(Adapter {
                keys: order.into_iter().map(|(key, _)| key).collect(),
                tensors,
                store,
            }),
            Err(error) => {
                drop(tensors);
                let keys: Vec<WeightKey> =
                    store.abandon().into_iter().map(|(key, _)| key).collect();
                if let Err(cleanup) = store.forget(background, &keys) {
                    tracing::warn!(%cleanup, "a partial adapter load's storage was not released");
                }
                Err(error)
            }
        }
    }

    /// Releases every rank's tensors of the adapter in `slot`.
    fn unload(background: &Background, slot: u32, adapters: Vec<Adapter>) {
        for adapter in adapters {
            let Adapter {
                store,
                keys,
                tensors,
            } = adapter;

            // Nothing reads the tensors once they are dropped, and the mappings they lie over go
            // with the store.
            drop(tensors);
            if let Err(error) = store.forget(background, &keys) {
                tracing::warn!(%error, slot, "an adapter's storage was not released");
            }
        }
    }

    /// Releases the adapter of `slot`, on every rank.
    pub(crate) fn unload_adapter(&self, background: &Background, slot: u32) -> Vec<AdapterReport> {
        // A slot with no adapter is a load that failed part of the way, which the daemon cleans
        // up after: nothing is held, and nothing is owed.
        let adapters = lock(&self.models.adapters).remove(&slot);
        if let Some(adapters) = adapters {
            Self::unload(background, slot, adapters);
        }

        self.ranks
            .iter()
            .map(|_| AdapterReport {
                slot,
                tensors: None,
            })
            .collect()
    }
}

pub(crate) use crate::storage::weights::WeightsUpdated;
