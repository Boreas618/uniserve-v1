//! The runner of a text rank: one causal language model over the rank's cache, its recurrent
//! state's blocks included.
//!
//! A rank builds its runner twice from the same config. First over a cache that holds no device
//! (`KvCacheMemory::meta`) and graphs that hold none (`Graphs::meta`): its
//! profile run, the rank's one profile pass, states the region, shadow region and input bytes the
//! division sizes the rank's pools by, every kernel the rank launches and each bucket's launch
//! table. Then over the device's owners, in the region of the graph pool the division mapped, as
//! the runner the rank's worker serves with, which takes the profile pass's tables
//! (`Graphs::adopt_profiles`) and profiles nothing again. Both runners
//! are wired alike: the cache issues each batch's page work through the hook of
//! `crate::runner::step::wiring::page_work`, the worker group's split is set on the graphs,
//! and a member of an expert union joins it before its buckets are profiled.
//!
//! A rank whose model has a vision tower and whose group prefills ([`encodes`]) also encodes the
//! images of the requests it prefills: its vision runner (`RunnerId(1)`) writes each image's
//! encoder output into the rank's region of encoder outputs, and its causal runner, lent a
//! feature buffer (`StepRunner::set_features`), copies the output of every image block of a
//! prefill into it before the replay. Both read and
//! write that region through one media memory of the rank (`BufferMemory`), and both are
//! profiled with it, the meta runners over a media memory that holds no device. The tower is
//! whole on every rank of a tensor group, so each rank encodes the whole output into its own
//! region, at the units the session gives every rank of the group alike.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::memory::pool::{CacheLayout, KvCacheMemory};
use crate::runner::graphs::{Graphs, Profiles};
use crate::runner::step::content::ContentState;
use crate::runner::step::experts::Member;
use crate::runner::step::{StepConfig, StepRunner};
use anyhow::{Context as _, Result};
use ops::Generation;
use platform::Stream;
use proto::config::WorkerGroupRole;

use super::model::{ModelRunner, member};
use crate::batch::Capacity;
use crate::memory::division::call_window;

/// The kernels a rank's runner and owners launch, as `(operator, key)`: what the engine resolves
/// the rank's serving generation for.
pub(crate) use crate::modules::kernels::Keys;

impl ModelRunner {
    /// The runner of `model` under `config`, over the rank's `cache` and computing
    /// in `graphs`, which replay on `stream` (`None` for graphs that hold no device): the profiled
    /// runner of step 7 and the serving runner of step 22.
    ///
    /// The runner issues its page work through the cache, its forwards split over its worker
    /// group's communicator `group` at this rank's position, a runner on a device counts its
    /// routed layers' expert load (`Graphs::set_expert_load`), and `union_member` makes it the
    /// rank's member of the node's expert union: on a device its transport is created first, with
    /// `kernels`, on the stream the runner's worker issues on.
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
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: &Arc<Mutex<KvCacheMemory>>,
        group: Option<Arc<ops::Group>>,
        union_member: Option<Member>,
        kernels: &Generation,
    ) -> Result<StepRunner> {
        let mut runner = StepRunner::over_cache(model, config, graphs, stream.clone(), cache)
            .context("building the rank's causal runner")?;

        // The group's one axis is its whole width: a member's split is its position in the
        // group's member order. The meta contexts take the split alone: a profile run issues no
        // collective.
        let (rank, ranks) = member(self.member.position as usize, self.world_size);
        crate::runner::Forward::graphs(&runner).set_group(group, rank, ranks)?;

        // A serving runner counts the tokens each routed layer's experts take. The ranks of a
        // tensor group route the same tokens, so its first rank counts them for the group;
        // pipeline stages and sequence members route tokens or layers of their own and each
        // counts its own.
        if stream.is_some() && self.text_split()?.tensor.rank() == 0 {
            let layers = self.expert_layers();
            if !layers.is_empty() {
                crate::runner::Forward::graphs(&runner)
                    .set_expert_load(&layers)
                    .context("allocating the rank's expert load")?;
            }
        }

        if let Some(mut union_member) = union_member {
            if let Some(stream) = &stream {
                union_member
                    .create_transport(kernels, stream)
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

/// The class of encoder outputs in the session of a text deployment whose arena is laid out as
/// `layout`: the one after the arena's classes, before the product classes, where the scheduler
/// finds it.
///
/// # Errors
///
/// More classes than a session numbers.
pub(crate) fn encoder_class(layout: &CacheLayout) -> Result<u8> {
    u8::try_from(layout.classes.len()).context("more classes than a session numbers")
}

/// Digest of the content-keyed context fields declared by `model`, used as the storage class
/// tensor descriptor (`storage::runtime::Class::tensors`).
pub(crate) fn feature_tensors(model: &crate::package::PackageModel) -> [u8; 32] {
    let mut tensors = storage::key::Digest::new(b"evoserve.content-fields");
    if let Some(ctx) = model.content_context() {
        tensors.text(&ctx.name);
        tensors.number(ctx.decl.bytes_per_position);
        if let Some(fields) = ctx.fields.first() {
            for field in fields {
                tensors.text(&field.name);
                tensors.text(ops::abi::name(field.dtype));
                for &dim in &field.dims {
                    tensors.number(dim as u64);
                }
            }
        }
    }
    tensors.finish()
}

/// Runs the rank's one profile pass over `runner` and the instances `beside` it, each an instance
/// of the rank's runner computing over a meta model, owners and graphs of its own: every bucket
/// the runner states, the ones it runs eagerly included, is profiled once, the buckets dealt to
/// the instances in turn in the runner's order (largest first), each instance on a thread of its
/// own, so the pass takes the time of one instance's share rather than of every bucket. Every
/// forward of a bucket is the same on each instance, so the pass's result does not depend on how
/// the buckets were dealt. `runner`'s graphs take what the others found
/// ([`crate::runner::graphs::Graphs::adopt_profiles`]), and the pass's result is returned, which
/// the rank's serving runner takes. The region, shadow and input bytes the rank's pools are
/// sized by and the kernels its graphs launch are then `runner`'s graphs'.
///
/// # Errors
///
/// What a forward refuses, or a thread that cannot start or that panicked.
pub(crate) fn profile(runner: &StepRunner, beside: Vec<StepRunner>) -> Result<Profiles> {
    let graphs = crate::runner::Forward::graphs(runner);
    let buckets: Vec<crate::runner::buckets::Bucket> = crate::runner::Forward::buckets(runner)
        .into_iter()
        .chain(crate::runner::Forward::eager_buckets(runner))
        .collect();
    let count = beside.len() + 1;
    let share = |index: usize| -> Vec<crate::runner::buckets::Bucket> {
        buckets.iter().skip(index).step_by(count).cloned().collect()
    };

    let found = std::thread::scope(|scope| -> Result<Vec<Profiles>> {
        let mut threads = Vec::with_capacity(beside.len());
        for (index, instance) in beside.into_iter().enumerate() {
            let share = share(index + 1);
            let thread = std::thread::Builder::new()
                .name(format!("rank-profile-{}", index + 1))
                .spawn_scoped(scope, move || {
                    let graphs = crate::runner::Forward::graphs(&instance);
                    graphs.profile_buckets(&instance, &share)?;
                    Ok::<Profiles, crate::error::Error>(graphs.profiles())
                })
                .context("starting a thread of the rank's profile pass")?;
            threads.push(thread);
        }

        let own = graphs.profile_buckets(runner, &share(0));
        let mut found = Vec::with_capacity(threads.len());
        for thread in threads {
            let profiles = thread
                .join()
                .map_err(|_| anyhow::anyhow!("a thread of the rank's profile pass panicked"))?
                .context("profiling the rank's runner")?;
            found.push(profiles);
        }
        own.context("profiling the rank's runner")?;
        Ok(found)
    })?;

    for profiles in &found {
        graphs.adopt_profiles(profiles);
    }
    Ok(graphs.profiles())
}

/// Every kernel `runner` launches: its graphs' profiled launches.
///
/// # Errors
///
/// None at present; the result keeps the callers' form.
pub(crate) fn keys(runner: &StepRunner) -> Result<Keys> {
    Ok(crate::runner::Forward::graphs(runner).keys())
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
    /// `ModelRunner::encodes_images`), also serves their encodings, held by every request slot,
    /// in the shapes its vision runner captures, and states the bytes of a row of their encoder
    /// outputs (`Capacity::feature_bytes`).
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
        let mut buckets: Vec<_> = config
            .buckets
            .iter()
            .filter(|bucket| !bucket.mode.join)
            .map(|bucket| bucket.shape())
            .collect();

        let mut encoders = BTreeMap::new();
        let mut feature_bytes = 0;
        if images.is_some()
            && let Some(function) = ContentState::function_name(text_model)
        {
            functions.insert(function.clone(), config.slots.max(1));
            encoders.insert(proto::request::ImageEncoder::Vision, function.clone());
            buckets.push(crate::batch::Shape::host_tokens(
                function,
                config.slots.max(1),
                0,
            ));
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
        let window = call_window(self.queue_depth()?, calls as usize)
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
