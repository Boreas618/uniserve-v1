//! The model a kernel generation of other drafts or of another deployment module serves its
//! shapes with (`docs/admin.md`, "Updates"): the serving checkpoint loaded again beside the
//! weights that serve, at the generation's drafts, with its drafter loaded for drafts above zero
//! or released for none, or opened in the generation's module.
//!
//! A rank's model loads its drafter only when the deployment speculates
//! (`ops::family::Parallelism::drafter`), and a model whose layers keep a recurrent state lays
//! its state out for the drafts (`ops::family::Parallelism::draft_tokens`: a window's draft rows,
//! a stepwise field's slots, a ring's groups). A generation of other drafts therefore loads the
//! model again for them, through the rank's own store: every weight the rank maps already is
//! returned as it is, and only the drafter's weights are published, when it starts speculating.
//! The
//! load runs twice, as an expert redistribution's does ([`crate::storage::reload`]): first over
//! meta weights, which states what the shapes are measured with and the device bytes the
//! drafter's weights take beside what serves ([`WeightBinding::meta_models`]), then on the
//! device once the room is made ([`WeightBinding::load_models`]).
//!
//! The generation's commit makes the loaded model's weights the ones the rank serves and ends
//! the retention of the weights only the replaced model read: the drafter's, when its drafts
//! stop speculating ([`WeightBinding::commit_models`]). A rollback or a discard ends the
//! retention of the weights the load added ([`WeightBinding::release_models`]). Either runs once
//! the workers released the shape whose model read them, so no kernel reads a released weight.

use std::collections::HashSet;
use std::sync::Arc;

use crate::runner::model::Model;
use service::lock;
use weights::WeightKey;

use super::mesh::collect_replies;
use super::{Target, WeightBinding};
use crate::executor::messages::{DataOperation, OperatedReply};
use crate::runner::GraphOptions;
use crate::worker::{Error, Result, Worker};
use platform::Background;
use weights::MetaWeights;

/// The model a kernel generation serves a rank's shapes with, loaded over meta weights, the
/// device bytes the weights its load adds to the rank's take
/// ([`crate::storage::weights::WeightStore::added_bytes`]), and every kernel launch recorded during
/// `Model::open` under the generation's kernel sources ([`WeightBinding::meta_models`]).
pub(crate) type MetaModel = (Model, u64, std::collections::BTreeSet<ops::LaunchRecord>);

/// The weights a model of other modules reads that the ranks do not serve
/// ([`WeightBinding::added_weights`]): what a change of the modules adds to the epoch's weights.
/// Modules that read none compute over the serving weights, so a kernel generation can take
/// them; modules that read any change the weights the epoch serves (another checkpoint mapping,
/// another layout of a weight, another derived table), which a new epoch loads beside the serving
/// one.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct AddedWeights {
    /// The weights, each counted on every rank that reads it.
    pub(crate) weights: u64,
    /// The device bytes those weights take, summed over the ranks, as each rank's store
    /// allocates them ([`crate::storage::weights::WeightStore::added_bytes`]).
    pub(crate) bytes: u64,
    /// The first such weight's checkpoint tensor (or the class that computes it) and its layout,
    /// which names the change in a report; `None` when there is none.
    pub(crate) first: Option<String>,
}

impl AddedWeights {
    /// These weights with `other`'s, of other ranks, after them.
    fn join(mut self, other: Self) -> Self {
        self.weights = self.weights.saturating_add(other.weights);
        self.bytes = self.bytes.saturating_add(other.bytes);
        if self.first.is_none() {
            self.first = other.first;
        }
        self
    }
}

/// How a report names `key`: its first checkpoint tensor, or the class that computed it, with
/// the layout of its retained bytes. The key's full form names every tensor and file it holds,
/// which for a stacked weight runs to hundreds of kilobytes.
fn weight_name(key: &WeightKey) -> String {
    let source = match (key.tensors.first(), key.provenance.as_ref()) {
        (Some(tensor), _) => tensor.clone(),
        (None, Some(provenance)) => format!("a table computed by {}", provenance.producer),
        (None, None) => "a table without a source".to_owned(),
    };
    format!("{source} in layout {}", key.layout)
}

/// A candidate model one rank loaded for a kernel generation: its weights in its load's order,
/// and those of them the rank's serving model does not read, which the load published.
pub(super) struct LoadedCandidate {
    /// The rank's index among the binding's ranks.
    rank: usize,
    order: Vec<(WeightKey, bool)>,
    added: Vec<WeightKey>,
}

/// The models of one kernel generation on this process's ranks ([`WeightBinding::load_models`]).
pub(super) struct Drafting {
    generation: u64,
    target: Target,
    ranks: Vec<LoadedCandidate>,
}

impl WeightBinding {
    /// Whether a kernel generation of `options` serves its shapes with a model other than the
    /// serving one: its drafts differ from the serving ones, which load or release the drafter
    /// and lay the model's recurrent state out, its acceptance rule does, which the model reads
    /// when it opens, it names another drafter released as a checkpoint of its own, whose
    /// weights the load publishes beside the serving ones, or it names another deployment
    /// module or other built-in packages, whose model computes another forward (module
    /// documentation).
    fn loads_model(&self, options: &GraphOptions) -> bool {
        let target = lock(&self.models.target);
        target.drafts != options.drafts
            || target.rejection_sampling != options.rejection_sampling
            || target.drafter != options.drafter
            || target.package != options.package
            || target.builtins != options.builtins
    }

    /// The target the ranks serve, at the drafts, the acceptance rule, the drafter and the
    /// modules of `options`.
    fn drafting(&self, options: &GraphOptions) -> Target {
        Target {
            drafts: options.drafts,
            rejection_sampling: options.rejection_sampling,
            drafter: options.drafter.clone(),
            package: options.package.clone(),
            builtins: Arc::clone(&options.builtins),
            ..self.target()
        }
    }

    /// The index of the rank whose worker is `worker`, among the binding's ranks.
    fn rank_of(&self, worker: &Arc<Worker>) -> Option<usize> {
        self.ranks.iter().position(|rank| {
            rank.worker
                .upgrade()
                .is_some_and(|held| Arc::ptr_eq(&held, worker))
        })
    }

    /// For each of `workers`, in their order, the model a kernel generation of `options` serves
    /// its shapes with, loaded over meta weights, the device bytes the weights its load adds to
    /// the rank's take ([`crate::storage::weights::WeightStore::added_bytes`]), and every kernel
    /// launch `Model::open` recorded under `kernels` (when provided) so staging compiles new or
    /// updated open-time kernels before device load; `None` for a worker of no text rank of this
    /// process, and for every worker when the generation serves the serving model
    /// ([`Self::loads_model`]).
    ///
    /// # Errors
    ///
    /// The model's refusal of the drafts: a checkpoint that carries no drafter, or a split
    /// that loads none.
    pub(crate) fn meta_models(
        &self,
        background: &Background,
        workers: &[Arc<Worker>],
        options: &GraphOptions,
        kernels: Option<&[Arc<ops::Generation>]>,
    ) -> Result<Vec<Option<MetaModel>>> {
        if !self.loads_model(options) {
            return Ok(vec![None; workers.len()]);
        }
        if let Some(kernels) = kernels
            && kernels.len() != workers.len()
        {
            return Err(Error::State(
                "each worker requires its own kernel generation for meta model load",
            ));
        }
        let target = self.drafting(options);

        workers
            .iter()
            .enumerate()
            .map(|(worker_index, worker)| {
                let Some(index) = self.rank_of(worker) else {
                    return Ok(None);
                };
                let (model, weights, serving) = {
                    let rank = &self.ranks[index];
                    let serving: HashSet<WeightKey> = lock(&rank.serving)
                        .iter()
                        .map(|(key, _)| key.clone())
                        .collect();
                    (Arc::clone(&rank.model), Arc::clone(&rank.weights), serving)
                };

                let meta = MetaWeights::new();
                // When the caller supplies a generation carrying the update's kernel sources,
                // install a recording meta context so `Model::open` keys its kernels against those
                // sources rather than falling back to the base generation in `package::load`.
                let meta_ctx = kernels.map(|generations| {
                    let ctx = ops::Context::meta(None);
                    ctx.set_kernels(Arc::clone(&generations[worker_index]));
                    ctx.record_launches();
                    ctx
                });
                self.count_open();
                let loaded = {
                    let _guard = meta_ctx.as_ref().map(ops::Context::enter);
                    model
                        .model(background, &target, &meta)
                        .map_err(Error::Invalid)?
                };
                let open_keys: std::collections::BTreeSet<ops::LaunchRecord> = match meta_ctx {
                    Some(ctx) => ctx
                        .take_launches()
                        .into_iter()
                        .map(|record| record.key_only())
                        .collect(),
                    None => loaded
                        .text()
                        .map(|package| package.open_keys().clone())
                        .unwrap_or_default(),
                };
                // A writable table lives in the loading process alone and is allocated fresh for
                // every load, so it counts beside weights not already retained on the rank.
                let added: Vec<(WeightKey, bool, u64)> = meta
                    .into_loads()
                    .into_iter()
                    .filter(|(key, writable, _)| *writable || !serving.contains(key))
                    .collect();
                Ok(Some((loaded, weights.added_bytes(&added), open_keys)))
            })
            .collect()
    }

    /// Loads, on each rank of this process whose worker is one of `workers`, the model kernel
    /// generation `generation` of `options` serves its shapes with, through the rank's store
    /// beside the weights that serve, every rank on a thread of its own with `kernels` installed
    /// in a launching device context so `Model::open` executes its initialization kernels on GPU,
    /// and returns each worker's, in their order (`None` as [`Self::meta_models`] states it). The
    /// generation's commit or its release ends what the loads published.
    ///
    /// # Errors
    ///
    /// Another generation's models held, or a rank's load that failed: what the loads before it
    /// published is released, and the ranks serve as they did.
    pub(crate) fn load_models(
        &self,
        background: &Background,
        workers: &[Arc<Worker>],
        generation: u64,
        options: &GraphOptions,
        kernels: &[Arc<ops::Generation>],
    ) -> Result<Vec<Option<Model>>> {
        if !self.loads_model(options) {
            return Ok(vec![None; workers.len()]);
        }
        if kernels.len() != workers.len() {
            return Err(Error::State(
                "each worker requires its own kernel generation for device model load",
            ));
        }
        let mut held = lock(&self.models.drafting);
        if let Some(drafting) = held.as_ref() {
            return Err(Error::State(if drafting.generation == generation {
                "the generation's models are loaded already"
            } else {
                "another generation's models are held"
            }));
        }
        let target = self.drafting(options);

        let mut drafting = Drafting {
            generation,
            target: target.clone(),
            ranks: Vec::new(),
        };
        // Every rank loads through its own store at once: a load maps the weights its rank
        // serves as they are and computes the model's tables, and no rank waits for another's.
        let indices: Vec<Option<(usize, Arc<ops::Generation>)>> = workers
            .iter()
            .zip(kernels)
            .map(|(worker, kernels)| {
                self.rank_of(worker)
                    .map(|index| (index, Arc::clone(kernels)))
            })
            .collect();
        let target = &target;
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let loads: Vec<Option<Result<(Model, LoadedCandidate)>>> = std::thread::scope(|scope| {
            let loading: Vec<_> = indices
                .into_iter()
                .map(|entry| {
                    entry.map(|(index, rank_kernels)| {
                        let slot_ctx = slot_ctx.clone();
                        background.spawn_in(scope, move |background| {
                            let _ctx = slot_ctx.enter();
                            self.load_rank(background, index, target, rank_kernels)
                        })
                    })
                })
                .collect();
            loading
                .into_iter()
                .map(|load| {
                    load.map(|load| {
                        load.join().unwrap_or_else(|_| {
                            Err(Error::State(
                                "a rank's load of the generation's model panicked",
                            ))
                        })
                    })
                })
                .collect()
        });

        let mut models = Vec::with_capacity(workers.len());
        let mut failure = None;
        for load in loads {
            match load {
                None => models.push(None),
                Some(Ok((model, loaded))) => {
                    models.push(Some(model));
                    drafting.ranks.push(loaded);
                }
                Some(Err(error)) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if let Some(error) = failure {
            if let Err(released) = self.forget_added(background, &drafting) {
                tracing::warn!(%released, generation, "a failed load's weights were not released");
            }
            return Err(error);
        }

        *held = Some(drafting);
        Ok(models)
    }

    /// One rank's load of `target` through its store ([`Self::load_models`]).
    fn load_rank(
        &self,
        background: &Background,
        index: usize,
        target: &Target,
        kernels: Arc<ops::Generation>,
    ) -> Result<(Model, LoadedCandidate)> {
        let (device, model, weights, serving) = {
            let rank = &self.ranks[index];
            let serving: HashSet<WeightKey> = lock(&rank.serving)
                .iter()
                .filter(|(_, writable)| !*writable)
                .map(|(key, _)| key.clone())
                .collect();
            (
                rank.device,
                Arc::clone(&rank.model),
                Arc::clone(&rank.weights),
                serving,
            )
        };

        // Enter the rank's CUDA primary context and a launching `ops::Context` on this load
        // thread, matching initial rank load (`process/ranks/load.rs`). Without a device context,
        // `package::load_with_format` falls back to `ops::Context::meta(None)` and skips GPU
        // initialization kernels launched inside `Model::open` (such as `InvFreq`, `Cast`, and
        // `PackScales`), leaving newly allocated writable tables all-zero.
        let context = platform::PrimaryContext::retain(device)
            .map_err(|error| Error::transport_source("retaining the device's context", error))?;
        let _current = context
            .enter()
            .map_err(|error| Error::transport_source("entering the device's context", error))?;
        let load_stream = platform::Stream::with_least_priority(device)
            .map_err(|error| Error::transport_source("creating weight-load stream", error))?;
        let load_ctx = ops::Context::new(
            device.0 as usize,
            load_stream.clone(),
            kernels,
            platform::Lease::empty(),
        );

        self.count_open();
        let opened = {
            let _load_guard = load_ctx.enter();
            let result = model
                .model(background, target, &weights.bound(background))
                .map_err(Error::Invalid);
            // Synchronize `load_stream` unconditionally before `weights.finish()` (which reads
            // tables back for launch-fingerprint equating) or `weights.abandon()` (which drops
            // `loading_tables`), so no GPU initialization write races with readback or free.
            let synced = load_stream.synchronize().map_err(|error| {
                Error::transport_source("synchronizing device weight initialization", error)
            });
            result.and_then(|model| synced.map(|()| model))
        };
        let loaded = opened.and_then(|model| Ok((model, weights.finish(background)?)));
        let (model, order) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                // What the load published at the Storage Server that the rank did not serve.
                let added: Vec<WeightKey> = weights
                    .abandon()
                    .into_iter()
                    .filter(|(key, writable)| !*writable && !serving.contains(key))
                    .map(|(key, _)| key)
                    .collect();
                if let Err(released) = weights.forget(background, &added) {
                    tracing::warn!(%released, "a failed load's weights were not released");
                }
                return Err(error);
            }
        };

        let added = order
            .iter()
            .filter(|(key, writable)| !*writable && !serving.contains(key))
            .map(|(key, _)| key.clone())
            .collect();
        Ok((
            model,
            LoadedCandidate {
                rank: index,
                order,
                added,
            },
        ))
    }

    /// Kernel generation `generation` committed: each rank serves the weights of the model it
    /// loaded for it from here on, and the retention of the weights only the model it replaced
    /// read ends. Nothing is held for a generation that loaded no model. The workers released
    /// the replaced shapes before this runs.
    ///
    /// # Errors
    ///
    /// The first rank's store that refused to end a retention; every rank serves its new weights
    /// all the same.
    pub(crate) fn commit_models(&self, background: &Background, generation: u64) -> Result<()> {
        let drafting = {
            let mut held = lock(&self.models.drafting);
            match held.take() {
                Some(drafting) if drafting.generation == generation => drafting,
                other => {
                    *held = other;
                    return Ok(());
                }
            }
        };

        let mut first = Ok(());
        for loaded in drafting.ranks {
            let (weights, released) = {
                let rank = &self.ranks[loaded.rank];
                let kept: HashSet<&WeightKey> = loaded
                    .order
                    .iter()
                    .filter(|(_, writable)| !*writable)
                    .map(|(key, _)| key)
                    .collect();
                let mut serving = lock(&rank.serving);
                let released: Vec<WeightKey> = serving
                    .iter()
                    .filter(|(key, writable)| !*writable && !kept.contains(key))
                    .map(|(key, _)| key.clone())
                    .collect();
                *serving = loaded.order;
                (Arc::clone(&rank.weights), released)
            };
            weights.commit_tables();
            let result = weights.forget(background, &released);
            if first.is_ok() {
                first = result;
            }
        }
        *lock(&self.models.target) = drafting.target;
        first
    }

    /// Gives back the models kernel generation `generation` loaded, which never served or whose
    /// rollback the workers completed: the retention of every weight their loads added ends.
    ///
    /// # Errors
    ///
    /// The first rank's store that refused to end a retention.
    pub(crate) fn release_models(&self, background: &Background, generation: u64) -> Result<()> {
        let drafting = {
            let mut held = lock(&self.models.drafting);
            match held.take() {
                Some(drafting) if drafting.generation == generation => drafting,
                other => {
                    *held = other;
                    return Ok(());
                }
            }
        };
        self.forget_added(background, &drafting)
    }

    /// Gives back the models a kernel generation before `generation` loaded, which a peer's
    /// process could not give back as its rollback was told since its ranks still served them.
    ///
    /// # Errors
    ///
    /// As [`Self::release_models`].
    pub(crate) fn release_models_before(
        &self,
        background: &Background,
        generation: u64,
    ) -> Result<()> {
        let earlier = lock(&self.models.drafting)
            .as_ref()
            .map(|drafting| drafting.generation)
            .filter(|held| *held < generation);
        match earlier {
            Some(held) => self.release_models(background, held),
            None => Ok(()),
        }
    }

    /// The weights the model computed by the built-in packages `builtins` and the deployment's
    /// `package` reads, on every rank of the epoch, that the rank does not serve: this process's
    /// ranks ([`Self::added_here`]) and every peer's, which installs the modules `built` this
    /// process built of the packages and answers for its own ranks. The model is the serving
    /// one in all but its modules (the checkpoint, the experts' order, the drafts, the acceptance
    /// rule and the drafter the ranks serve), so what it adds is what the modules change of the
    /// epoch's weights.
    ///
    /// # Errors
    ///
    /// A module this process cannot read the device slice of, a rank whose model the modules do
    /// not load, or a peer that fails or cannot be reached: the answer is the whole epoch's or
    /// none.
    pub(crate) fn added_weights(
        &self,
        background: &Background,
        modules: (&proto::config::Package, Option<&proto::config::Package>),
        built: &(crate::modules::Built, Option<crate::modules::Built>),
    ) -> Result<AddedWeights> {
        // The peers are asked first, so they open their ranks' models while this process opens
        // its own.
        let responses = self.ask_peers(None, || DataOperation::AddedWeights {
            builtins: modules.0.clone(),
            package: modules.1.cloned(),
            built: Box::new(built.clone()),
        })?;
        let here = self.added_here(background, modules);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::AddedWeights(added) => Ok(added),
            other => Err(other),
        });
        Ok(peers?.into_iter().fold(here?, AddedWeights::join))
    }

    /// [`Self::added_weights`] on this process's ranks alone, the modules' device slices read from
    /// this process's modules of them, which it built or installed.
    ///
    /// Modules whose device slices are the serving modules' compute the serving model
    /// (`crate::modules::computes_alike`), whose load reads exactly the weights the ranks serve:
    /// nothing is opened for them. Otherwise every rank opens the model over meta weights, which
    /// reads no weight's bytes ([`MetaWeights`]), each on a thread of its own, and states the
    /// weights the load reaches that the rank does not serve. A table the model writes after its
    /// load is its own load's and no weight of the epoch, so it is not counted.
    pub(super) fn added_here(
        &self,
        background: &Background,
        (builtins, package): (&proto::config::Package, Option<&proto::config::Package>),
    ) -> Result<AddedWeights> {
        let serving = self.target();
        if crate::modules::computes_alike(
            (&serving.builtins, serving.package.as_deref()),
            (builtins, package),
        )? {
            return Ok(AddedWeights::default());
        }
        let target = Target {
            builtins: Arc::new(builtins.clone()),
            package: package.cloned().map(Arc::new),
            ..serving
        };

        let target = &target;
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let ranks: Vec<Result<AddedWeights>> = std::thread::scope(|scope| {
            let opening: Vec<_> = self
                .ranks
                .iter()
                .filter(|rank| rank.worker.upgrade().is_some())
                .map(|rank| {
                    let slot_ctx = slot_ctx.clone();
                    background.spawn_in(scope, move |background| {
                        let _ctx = slot_ctx.enter();
                        Self::added_by(background, rank, target)
                    })
                })
                .collect();
            opening
                .into_iter()
                .map(|open| {
                    open.join().unwrap_or_else(|_| {
                        Err(Error::State(
                            "a rank's meta open of the modules' model panicked",
                        ))
                    })
                })
                .collect()
        });
        let added = ranks
            .into_iter()
            .try_fold(AddedWeights::default(), |added, rank| {
                Ok::<_, Error>(added.join(rank?))
            })?;
        // Each host of the epoch states its own ranks' part, which an operator reads beside the
        // leader's decision to tell which host's ranks the modules change.
        tracing::info!(
            ranks = self.ranks.len(),
            weights = added.weights,
            bytes = added.bytes,
            first = added.first.as_deref().unwrap_or_default(),
            "opened the model of other modules on the meta device: the weights this process's \
             ranks would read that they do not serve"
        );
        Ok(added)
    }

    /// The weights `rank`'s model of `target` reads that the rank does not serve
    /// ([`Self::added_here`]).
    fn added_by(
        background: &Background,
        rank: &super::BoundRank,
        target: &Target,
    ) -> Result<AddedWeights> {
        let serving: HashSet<WeightKey> = lock(&rank.serving)
            .iter()
            .filter(|(_, writable)| !*writable)
            .map(|(key, _)| key.clone())
            .collect();

        // The model opens under the target's kernel sources: a module may name kernel files the
        // serving generation does not hold, which its open resolves even on the meta device.
        // The generation is the rank's serving one with those sources, as a kernel generation's
        // preparation keys its open.
        let serving_kernels =
            rank.worker()?
                .call("reading the generation the rank serves", |_, runners| {
                    runners
                        .first()
                        .map(|runner| runner.graphs().kernels())
                        .ok_or(Error::State("the rank holds no runner"))
                })?;
        let sources = crate::modules::sources(
            &target.builtins,
            target.package.as_deref(),
            Some(serving_kernels.sources()),
        )?;
        let kernels = serving_kernels
            .next(serving_kernels.number())
            .with_sources(Arc::new(sources));
        let context = ops::Context::meta(None);
        context.set_kernels(Arc::new(kernels));

        let meta = MetaWeights::new();
        {
            let _entered = context.enter();
            rank.model
                .model(background, target, &meta)
                .map_err(Error::Invalid)?;
        }

        // A key the load reaches twice (two modules sharing a weight) is one weight.
        let mut seen = HashSet::new();
        let added: Vec<(WeightKey, bool, u64)> = meta
            .into_loads()
            .into_iter()
            .filter(|(key, writable, _)| !*writable && !serving.contains(key))
            .filter(|(key, _, _)| seen.insert(key.clone()))
            .collect();
        Ok(AddedWeights {
            weights: added.len() as u64,
            bytes: rank.weights.added_bytes(&added),
            first: added.first().map(|(key, _, _)| weight_name(key)),
        })
    }

    /// Ends the retention of every weight `drafting`'s loads added, rank by rank.
    fn forget_added(&self, background: &Background, drafting: &Drafting) -> Result<()> {
        let mut first = Ok(());
        for loaded in &drafting.ranks {
            let weights = Arc::clone(&self.ranks[loaded.rank].weights);
            weights.release_tables();
            let result = weights.forget(background, &loaded.added);
            if first.is_ok() {
                first = result;
            }
        }
        first
    }
}

#[cfg(test)]
mod tests;
