//! The model a kernel generation of other drafts or of another deployment module serves its
//! shapes with (`docs/admin.md`, "Updates"): the serving checkpoint loaded again beside the
//! weights that serve, at the generation's drafts, with its drafter loaded for drafts above zero
//! or released for none, or opened in the generation's module.
//!
//! A rank's model loads its drafter only when the deployment speculates
//! (`nn::family::TextSplit::drafter`), and a model whose layers keep a recurrent state lays
//! its state out for the drafts (`nn::family::TextSplit::draft_tokens`: a window's draft rows,
//! a stepwise field's slots, a ring's groups). A generation of other drafts therefore loads the
//! model again for them, through the rank's own store: every weight the rank maps already is
//! returned as it is, and only the drafter's weights are published, when it starts speculating.
//! The
//! load runs twice, as an expert redistribution's does ([`crate::memory::reload`]): first over
//! meta weights, which states what the shapes are measured with and the device bytes the
//! drafter's weights take beside what serves ([`WeightBinding::meta_models`]), then on the
//! device once the room is made ([`WeightBinding::load_models`]).
//!
//! The generation's commit makes the loaded model's weights the ones the rank serves and ends
//! the retention of the weights only the replaced model read: the drafter's, when its drafts
//! stop speculating ([`WeightBinding::commit_models`]). A rollback or a discard ends the
//! retention of the weights the load added ([`WeightBinding::release_models`]). Either runs once
//! the workers released the shape whose model read them, so no kernel reads a released weight. A
//! peer's process learns of the commit or the rollback before its ranks, which the scheduler node
//! commits or rolls back, released the kept shape: it gives the weights back at its next
//! preparation, once its ranks ended the update ([`WeightBinding::commit_on_peer`],
//! [`WeightBinding::release_models_before`]).

use std::collections::HashSet;
use std::sync::Arc;

use crate::runner::model::Model;
use nn::WeightKey;
use service::lock;

use super::{Target, WeightBinding};
use crate::memory::reload::MetaWeights;
use crate::memory::weights::WeightStore;
use crate::runner::GraphOptions;
use crate::worker::{Error, Result, Worker};

/// The model a kernel generation serves a rank's shapes with, loaded over meta weights, the
/// device bytes the weights its load adds to the rank's take
/// ([`crate::memory::weights::WeightStore::added_bytes`]), and every kernel launch recorded during
/// `Model::open` under the generation's kernel sources ([`WeightBinding::meta_models`]).
pub(crate) type MetaModel = (Model, u64, crate::modules::kernels::Keys);

/// The weights a commit of a kernel generation gives back: each rank's store, with the weights
/// only the model the generation replaced read.
pub(super) type Replaced = Vec<(Arc<WeightStore>, Vec<WeightKey>)>;

/// A model one rank loaded for a kernel generation: its weights in its load's order, and those
/// of them the rank's serving model does not read, which the load published.
pub(super) struct Loaded {
    /// The rank's index among the binding's ranks.
    rank: usize,
    order: Vec<(WeightKey, bool)>,
    added: Vec<WeightKey>,
}

/// The models of one kernel generation on this process's ranks ([`WeightBinding::load_models`]).
pub(super) struct Drafting {
    generation: u64,
    target: Target,
    ranks: Vec<Loaded>,
}

impl Drafting {
    /// The kernel generation the models were loaded for.
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }
}

impl WeightBinding {
    /// Whether a kernel generation of `options` serves its shapes with a model other than the
    /// serving one: its drafts differ from the serving ones, which load or release the drafter
    /// and lay the model's recurrent state out, its acceptance rule does, which the model reads
    /// when it opens, or it names another deployment module or other built-in packages, whose
    /// model computes another forward (module documentation).
    fn loads_model(&self, options: &GraphOptions) -> bool {
        let target = lock(&self.target);
        target.drafts != options.drafts
            || target.rejection_sampling != options.rejection_sampling
            || target.package != options.package
            || target.builtins != options.builtins
    }

    /// The target the ranks serve, at the drafts, the acceptance rule and the modules of
    /// `options`.
    fn drafting(&self, options: &GraphOptions) -> Target {
        Target {
            drafts: options.drafts,
            rejection_sampling: options.rejection_sampling,
            package: options.package.clone(),
            builtins: options.builtins.clone(),
            ..self.target()
        }
    }

    /// The index of the rank whose worker is `worker`, among the binding's ranks.
    fn rank_of(&self, worker: &Arc<Worker>) -> Option<usize> {
        self.ranks.iter().position(|rank| {
            lock(rank)
                .worker
                .upgrade()
                .is_some_and(|held| Arc::ptr_eq(&held, worker))
        })
    }

    /// For each of `workers`, in their order, the model a kernel generation of `options` serves
    /// its shapes with, loaded over meta weights, the device bytes the weights its load adds to
    /// the rank's take ([`crate::memory::weights::WeightStore::added_bytes`]), and every kernel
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
                    let rank = lock(&self.ranks[index]);
                    let serving: HashSet<WeightKey> =
                        rank.serving.iter().map(|(key, _)| key.clone()).collect();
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
                let loaded = {
                    let _guard = meta_ctx.as_ref().map(ops::Context::enter);
                    model.model(&target, &meta).map_err(Error::Invalid)?
                };
                let open_keys: crate::modules::kernels::Keys = match meta_ctx {
                    Some(ctx) => ctx
                        .take_launches()
                        .into_iter()
                        .map(|(operator, key, ..)| (operator, key))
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
        let mut held = lock(&self.models);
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
        let loads: Vec<Option<Result<(Model, Loaded)>>> = std::thread::scope(|scope| {
            let loading: Vec<_> = indices
                .into_iter()
                .map(|entry| {
                    entry.map(|(index, rank_kernels)| {
                        scope.spawn(move || self.load_rank(index, target, rank_kernels))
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
            if let Err(released) = self.forget_added(&drafting) {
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
        index: usize,
        target: &Target,
        kernels: Arc<ops::Generation>,
    ) -> Result<(Model, Loaded)> {
        let (device, model, weights, serving) = {
            let rank = lock(&self.ranks[index]);
            let serving: HashSet<WeightKey> = rank
                .serving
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
        let load_stream = platform::Stream::new(device)
            .map_err(|error| Error::transport_source("creating weight-load stream", error))?;
        let load_ctx = ops::Context::new(
            device.0 as usize,
            load_stream.clone(),
            kernels,
            platform::DeviceRange::new(platform::DevicePtr::from_address(0), 0),
        );

        let opened = {
            let _load_guard = load_ctx.enter();
            let result = model
                .model(target, weights.as_ref())
                .map_err(Error::Invalid);
            // Synchronize `load_stream` unconditionally before `weights.finish()` (which reads
            // tables back for launch-fingerprint equating) or `weights.abandon()` (which drops
            // `loading_tables`), so no GPU initialization write races with readback or free.
            let synced = load_stream.synchronize().map_err(|error| {
                Error::transport_source("synchronizing device weight initialization", error)
            });
            result.and_then(|model| synced.map(|()| model))
        };
        let loaded = opened.and_then(|model| Ok((model, weights.finish()?)));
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
                if let Err(released) = weights.forget(&added) {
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
            Loaded {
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
    pub(crate) fn commit_models(&self, generation: u64) -> Result<()> {
        forget_each(self.serve_models(generation))
    }

    /// Kernel generation `generation` committed on a peer's process: each rank serves the
    /// weights of the model it loaded for it from here on, as [`Self::commit_models`] has it, and
    /// the weights only the model it replaced read stay retained. The peer's ranks replay the
    /// kept generation's graphs, which read them, until the scheduler node's commit reaches
    /// them, which nothing orders before this; they are given back with the models of the
    /// generations before a later one, at its preparation ([`Self::release_models_before`]).
    pub(super) fn adopt_models(&self, generation: u64) {
        let replaced = self.serve_models(generation);
        if !replaced.is_empty() {
            lock(&self.replaced).push((generation, replaced));
        }
    }

    /// Has each rank serve the weights of the model it loaded for generation `generation`, and
    /// returns, for each rank, its store and the weights only the model it replaced read: what
    /// the commit gives back. Nothing for a generation that loaded no model.
    fn serve_models(&self, generation: u64) -> Replaced {
        let drafting = {
            let mut held = lock(&self.models);
            match held.take() {
                Some(drafting) if drafting.generation == generation => drafting,
                other => {
                    *held = other;
                    return Vec::new();
                }
            }
        };

        let mut replaced = Vec::with_capacity(drafting.ranks.len());
        for loaded in drafting.ranks {
            let (weights, released) = {
                let mut rank = lock(&self.ranks[loaded.rank]);
                let kept: HashSet<&WeightKey> = loaded
                    .order
                    .iter()
                    .filter(|(_, writable)| !*writable)
                    .map(|(key, _)| key)
                    .collect();
                let released: Vec<WeightKey> = rank
                    .serving
                    .iter()
                    .filter(|(key, writable)| !*writable && !kept.contains(key))
                    .map(|(key, _)| key.clone())
                    .collect();
                rank.serving = loaded.order;
                (Arc::clone(&rank.weights), released)
            };
            // The writable tables the kept graphs read are held by those graphs
            // (`Graph::_retained`), so the store lets go of the replaced ones at once.
            weights.commit_tables();
            replaced.push((weights, released));
        }
        *lock(&self.target) = drafting.target;
        replaced
    }

    /// Gives back the models kernel generation `generation` loaded, which never served or whose
    /// rollback the workers completed: the retention of every weight their loads added ends.
    ///
    /// # Errors
    ///
    /// The first rank's store that refused to end a retention.
    pub(crate) fn release_models(&self, generation: u64) -> Result<()> {
        let drafting = {
            let mut held = lock(&self.models);
            match held.take() {
                Some(drafting) if drafting.generation == generation => drafting,
                other => {
                    *held = other;
                    return Ok(());
                }
            }
        };
        self.forget_added(&drafting)
    }

    /// Gives back the models a kernel generation before `generation` loaded, which a peer's
    /// process could not give back as its rollback was told since its ranks still served them,
    /// and the weights the commit of such a generation replaced on a peer's process
    /// ([`Self::adopt_models`]), which its ranks read until the scheduler node's commit reached
    /// them.
    ///
    /// # Errors
    ///
    /// As [`Self::release_models`]; every earlier generation's weights are given back all the
    /// same.
    pub(crate) fn release_models_before(&self, generation: u64) -> Result<()> {
        let replaced: Vec<_> = {
            let mut held = lock(&self.replaced);
            let (earlier, later) = std::mem::take(&mut *held)
                .into_iter()
                .partition(|(number, _)| *number < generation);
            *held = later;
            earlier
        };
        let replaced = forget_each(replaced.into_iter().flat_map(|(_, stores)| stores));

        let earlier = lock(&self.models)
            .as_ref()
            .map(|drafting| drafting.generation)
            .filter(|held| *held < generation);
        let rolled_back = match earlier {
            Some(held) => self.release_models(held),
            None => Ok(()),
        };
        replaced.and(rolled_back)
    }

    /// Ends the retention of every weight `drafting`'s loads added, rank by rank.
    fn forget_added(&self, drafting: &Drafting) -> Result<()> {
        let mut first = Ok(());
        for loaded in &drafting.ranks {
            let weights = Arc::clone(&lock(&self.ranks[loaded.rank]).weights);
            weights.release_tables();
            let result = weights.forget(&loaded.added);
            if first.is_ok() {
                first = result;
            }
        }
        first
    }
}

/// Ends the retention of the weights each store of `replaced` names, store by store, and returns
/// the first refusal once every store was asked.
fn forget_each(
    replaced: impl IntoIterator<Item = (Arc<WeightStore>, Vec<WeightKey>)>,
) -> Result<()> {
    let mut first = Ok(());
    for (weights, released) in replaced {
        let result = weights.forget(&released);
        if first.is_ok() {
            first = result;
        }
    }
    first
}

#[cfg(test)]
mod tests;
