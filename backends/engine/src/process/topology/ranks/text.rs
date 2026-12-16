//! The runner of a text rank: one causal language model over the rank's cache, its recurrent
//! state's blocks included.
//!
//! A rank builds its runner twice from the same config. First over a cache that holds no device
//! (`KvStorage::meta`) and graphs that hold none (`Graphs::meta`): its
//! profile run, the rank's one profile pass, states the region and input bytes the
//! division sizes the rank's pools by, every kernel the rank launches and each bucket's launch
//! table. Then over the device's owners, in the region of the graph pool the division mapped, as
//! the runner the rank's worker serves with, which takes the profile pass's tables
//! (`Graphs::adopt_profiles`) and profiles nothing again. Both runners
//! are wired alike: the cache issues each batch's page work through the hook of
//! `crate::runner::step::plan::page_work`, the worker group's split is set on the graphs,
//! and a member of an expert union joins it before its buckets are profiled.
//!
//! A rank whose model has a vision tower and whose group prefills ([`encodes`]) also encodes the
//! images of the requests it prefills: its runner holds a content staging
//! (`step::ModelRunner::set_content`), into which, before a prefill's forward and on the batch's stream,
//! it encodes each image block the batch carries at the block's token rows, and from which the
//! forward reads them (`crate::runner::step::stage`). Both runners hold it, so the profile run
//! states the encode's kernels and the staging's bytes. The tower is whole on every rank of a
//! tensor group, so each rank encodes the whole output into its own staging.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use crate::runner::graphs::{Graphs, Profiles};
use crate::runner::step::plan::Member;
use crate::runner::step::stage::ContentState;
use crate::runner::step::{self, StepConfig};
use crate::storage::pool::{CacheLayout, KvStorage};
use anyhow::{Context as _, Result};
use ops::Generation;
use platform::Stream;
use proto::config::WorkerGroupRole;

use super::model::{ModelRunner, member};
use crate::batch::Capacity;
use crate::storage::capacity::CapacityPlanner;
use platform::Background;

impl ModelRunner {
    /// The runner of `model` under `config`, over the rank's `cache` and computing
    /// in `graphs`, which replay on `stream` (`None` for graphs that serve no device, namely
    /// `Graphs::meta` and `Graphs::load_planning`): the profiled runner of step 7, the
    /// load-planning runner of step 10a and the serving runner of step 22.
    ///
    /// The runner issues its page work through the cache, its forwards split over its worker
    /// group's communicator `group` at this rank's position, a serving runner (`stream.is_some()`)
    /// counts its routed layers' expert load (`Graphs::set_expert_load`), and `union_member` makes
    /// it the rank's member of the node's expert union: only a serving runner creates the
    /// transport with `kernels` on `stream`; a profiled or load-planning runner joins over the
    /// member's meta regions without allocating device memory or communicating.
    ///
    /// # Errors
    ///
    /// What the runner, the graphs or the union refuse.
    #[expect(
        clippy::too_many_arguments,
        reason = "the runner is joined to five owners: the model, its graphs and stream, the cache, \
                  the worker group's communicator and the expert union"
    )]
    pub(crate) fn runner(
        &self,
        background: &Background,
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: &Arc<Mutex<KvStorage>>,
        groups: (Option<Arc<ops::Group>>, Option<Arc<ops::Group>>),
        union_member: Option<Member>,
        kernels: &Generation,
    ) -> Result<step::ModelRunner> {
        let (group, experts_group) = groups;
        // A serving runner counts the tokens each routed layer's experts take. The ranks of a
        // tensor group route the same tokens, so its first rank counts them for the group;
        // pipeline stages and sequence members route tokens or layers of their own and each
        // counts its own. Read routed layers directly from the already-opened `model` rather than
        // reopening the checkpoint and instantiating a throwaway meta model.
        let expert_layers = if stream.is_some() && self.text_split()?.tensor.index == 0 {
            model.expert_layers()
        } else {
            BTreeMap::new()
        };

        let mut runner =
            step::ModelRunner::over_cache(background, model, config, graphs, stream.clone(), cache)
                .context("building the rank's causal runner")?;

        // Bind the worker group's axis (`Axis::Tensor`), plus `Axis::Experts` when this rank
        // belongs to a whole-model expert union so models can address both axes' communicators and
        // symmetric heaps (`collective::symmetric`, `collective::launch_along`). The meta contexts
        // take the splits alone: a profile run issues no collective, while still observing every
        // axis's symmetric heap capability.
        let (rank, ranks) = member(self.member.position as usize, self.world_size);
        if let (Some(experts_group), Some(union_ranks)) = (experts_group, self.union) {
            crate::runner::Forward::graphs(&runner).set_axes(vec![
                ops::Member::new(group, rank, ranks),
                ops::Member::new(
                    Some(experts_group),
                    u64::from(self.member.union_rank),
                    u64::from(union_ranks),
                ),
            ])?;
            runner.set_default_axes(vec![hlse::mesh::Axis::Tensor, hlse::mesh::Axis::Experts]);
        } else {
            crate::runner::Forward::graphs(&runner).set_group(group, rank, ranks)?;
        }

        if !expert_layers.is_empty() {
            crate::runner::Forward::graphs(&runner)
                .set_expert_load(background, &expert_layers)
                .context("allocating the rank's expert load")?;
        }

        if let Some(mut union_member) = union_member {
            if let Some(stream) = &stream {
                union_member
                    .create_transport(background, kernels, stream)
                    .context("creating the expert union's transport")?;
            }
            runner
                .join_union(union_member)
                .context("joining the node's expert union")?;
        }
        Ok(runner)
    }
}

impl ModelRunner {
    /// Whether this rank encodes the images of the requests it prefills (module documentation):
    /// `model` has a vision tower whose images the engine admits ([`ModelRunner::image_rows`])
    /// and the rank's group prefills ([`encodes`]).
    ///
    /// # Errors
    ///
    /// A rank whose group the deployment does not state.
    pub(crate) fn encodes_images(&self, model: &crate::package::PackageModel) -> Result<bool> {
        let groups = &self.engine_config().parallel.worker_groups;
        let group = groups
            .iter()
            .find(|group| group.id.0 == self.group())
            .with_context(|| format!("the deployment states no group {}", self.group()))?;

        Ok(self.image_rows(model) > 0 && encodes(group.role))
    }

    /// The most rows of an image `model`'s vision tower encodes on this rank: the tower's
    /// largest image, within the rows of a block the engine admits, which are the generation
    /// limits the launch states lowered to what the groups capture (`crate::process::start`'s
    /// `lowered`): an image's grid within the widest prefill bucket, which writes its block
    /// whole, and its features within the feature bytes. Every text group captures this rank's
    /// buckets. Zero for a model without a vision tower or a launch that admits no image.
    pub(crate) fn image_rows(&self, model: &crate::package::PackageModel) -> u32 {
        if model.content_context().is_none() {
            return 0;
        }
        let limits = &self.engine_config().model.generation_limits;
        let widest = self
            .buckets
            .iter()
            .filter(|bucket| bucket.is_prefill())
            .map(|bucket| bucket.tokens)
            .max()
            .unwrap_or(0);
        let row = u64::from(ContentState::row_bytes(model)).max(1);
        let features = u32::try_from(limits.max_vision_feature_bytes / row).unwrap_or(u32::MAX);

        limits.max_vit_grid_tokens.min(widest).min(features)
    }
}

/// Whether a text group of `role` encodes content inputs: a model group does; an expert group
/// encodes none.
pub(crate) fn encodes(role: WorkerGroupRole) -> bool {
    role == WorkerGroupRole::Model
}

/// Runs the rank's one profile pass over `runner` and the instances `beside` it, each an instance
/// of the rank's runner computing over a meta model, owners and graphs of its own: every bucket
/// the runner states, the ones it runs eagerly included, is profiled once, the buckets dealt to
/// the instances in turn in the runner's order (largest first), each instance on a thread of its
/// own, so the pass takes the time of one instance's share rather than of every bucket. Every
/// forward of a bucket is the same on each instance, so the pass's result does not depend on how
/// the buckets were dealt. `runner`'s graphs take what the others found
/// ([`crate::runner::graphs::Graphs::adopt_profiles`]), and the pass's result is returned, which
/// the rank's serving runner takes. The region and input bytes the rank's pools are
/// sized by and the kernels its graphs launch are then `runner`'s graphs'.
///
/// # Errors
///
/// What a forward refuses, or a thread that cannot start or that panicked.
/// Profiles every bucket of `runner` across `runner` and `beside` in parallel and returns the
/// merged [`Profiles`] together with all deferred symmetric buffer reservations so the caller can
/// materialize demand-sized multi-host fabric arenas before committing them in canonical order.
pub(crate) fn profile(
    runner: &step::ModelRunner,
    beside: Vec<step::ModelRunner>,
) -> Result<(Profiles, Vec<ops::collective::DeferredSymmetric>)> {
    let graphs = crate::runner::Forward::graphs(runner);
    let buckets: Vec<crate::runner::buckets::Bucket> = crate::runner::Forward::buckets(runner)
        .into_iter()
        .chain(crate::runner::Forward::eager_buckets(runner))
        .collect();
    let count = beside.len() + 1;
    let share = |index: usize| -> Vec<crate::runner::buckets::Bucket> {
        buckets.iter().skip(index).step_by(count).cloned().collect()
    };

    // The profiling forwards record the symmetric buffers they find without carving them, so every
    // host commits the discovered buffers in one canonical sorted `(name, reservation)` order
    // after joining.

    let slot_ctx = crate::process::control::host::EpochContext::current();
    let found = std::thread::scope(
        |scope| -> Result<Vec<(Profiles, Vec<ops::collective::DeferredSymmetric>)>> {
            let mut threads = Vec::with_capacity(beside.len());
            for (index, instance) in beside.into_iter().enumerate() {
                let share = share(index + 1);
                let thread =
                    slot_ctx
                        .spawn_scoped_named(
                            scope,
                            format!("rank-profile-{}", index + 1),
                            move || {
                                let graphs = crate::runner::Forward::graphs(&instance);
                                graphs.profile_buckets(&instance, &share)?;
                                Ok::<
                                    (Profiles, Vec<ops::collective::DeferredSymmetric>),
                                    crate::error::Error,
                                >((
                                    graphs.profiles(),
                                    graphs.take_deferred_profile_symmetric(),
                                ))
                            },
                        )
                        .context("starting a thread of the rank's profile pass")?;
                threads.push(thread);
            }

            let own = graphs.profile_buckets(runner, &share(0));
            let mut found = Vec::with_capacity(threads.len());
            for thread in threads {
                let result = thread
                    .join()
                    .map_err(|_| anyhow::anyhow!("a thread of the rank's profile pass panicked"))?
                    .context("profiling the rank's runner")?;
                found.push(result);
            }
            own.context("profiling the rank's runner")?;
            Ok(found)
        },
    );

    let own_deferred = graphs.take_deferred_profile_symmetric();
    let found = found?;

    let mut deferred = own_deferred;
    for (profiles, thread_deferred) in found {
        graphs.adopt_profiles(&profiles);
        deferred.extend(thread_deferred);
    }
    Ok((graphs.profiles(), deferred))
}

/// Every kernel `runner` launches: its graphs' profiled launches.
pub(crate) fn keys(runner: &step::ModelRunner) -> BTreeSet<ops::LaunchRecord> {
    crate::runner::Forward::graphs(runner).keys()
}

impl ModelRunner {
    /// The capacity of a text rank whose runner is of `config` over a cache of `layout`: the
    /// phases its buckets serve, each held by every request slot at once (a token phase's
    /// stage is the slots), the shapes it captured that a batch states, the cache groups in
    /// class order with their page `seeds` and the deployment's cache configuration, and the
    /// model's limits, control tokens and the token history `text_model` reads. A text rank
    /// denoises nothing.
    ///
    /// A rank that encodes images of at most `rows` rows with the vision tower of `text_model`,
    /// given as `images: Some(rows)` (`None` on a rank that encodes none,
    /// `ModelRunner::encodes_images`), also serves their encodings, which its prefills compute,
    /// and states the bytes of a row of their encoder outputs (`Capacity::feature_bytes`).
    ///
    /// Every rank of a group states the same: its config and layout are the deployment's.
    ///
    /// # Errors
    ///
    /// A queue depth or a bucket of no rows, which bounds no window of calls; a tower that sizes
    /// no image.
    pub(crate) fn capacity(
        &self,
        config: &StepConfig,
        text_model: &crate::package::PackageModel,
        layout: &CacheLayout,
        seeds: Vec<storage::Key>,
        images: Option<u32>,
    ) -> Result<Capacity> {
        let mut functions = BTreeMap::new();
        for function in &config.functions {
            functions.insert(function.clone(), config.slots.max(1));
        }

        // The shapes a batch is formed against: auxiliary join buckets serve no scheduled call.
        let buckets: Vec<_> = config
            .buckets
            .iter()
            .filter(|bucket| !bucket.mode.is_join())
            .map(|bucket| bucket.shape())
            .collect();

        // A rank that encodes images serves its vision encoder within its prefills, which compute
        // each image block's encoder output before their forward: the function names what the
        // group computes, and no batch of its own carries it.
        let mut encoders = BTreeMap::new();
        let mut feature_bytes = 0;
        if images.is_some()
            && let Some(function) = ContentState::function_name(text_model)
        {
            functions.insert(function.clone(), config.slots.max(1));
            encoders.insert(proto::request::ImageEncoder::Vision, function);
            feature_bytes = ContentState::row_bytes(text_model);
        }

        // A token step's rows bound the calls a batch holds; a media runner's calls are
        // host-mode buckets of a row each.
        let calls = match config.buckets.bounds() {
            (0, _) => config
                .buckets
                .iter()
                .map(|bucket| bucket.rows)
                .max()
                .unwrap_or(0),
            (calls, _) => calls,
        };
        let window = CapacityPlanner::call_window(self.queue_depth()?, calls as usize)
            .context("bounding the calls of a request the group holds unresolved")?;
        let model = &self.engine_config().model;

        Ok(Capacity {
            functions,
            slots: config.slots,
            kv_cache: Some(self.engine_config().kv_cache.clone()),
            cache_groups: layout.cache_groups(),
            seeds,
            buckets: buckets.into(),
            max_model_len: model.max_model_len,
            bos_token_id: model.bos,
            eos_token_ids: model.eos.clone(),
            token_history: text_model
                .token_history()
                .map_or(0, |history| history.width),
            feature_bytes,
            // The group's encoder identity is stated from its ranks' weights by
            // the rank start (`crate::process::ranks::capacities`).
            encoder_identity: String::new(),
            call_window: u32::try_from(window).unwrap_or(u32::MAX),
            encoders,
        })
    }
}
