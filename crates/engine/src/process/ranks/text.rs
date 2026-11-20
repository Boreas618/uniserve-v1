//! The runner of a text rank: one causal language model over the rank's cache, its recurrent
//! state's blocks included (`specs/engine-worker-port.md` §1.1, steps 7 and 21-22).
//!
//! A rank builds its runner twice from the same config. First over a cache that holds no device
//! (`KvCacheMemory::meta`) and graphs that hold none (`Graphs::meta`): its
//! profile run states the region, shadow region and input bytes the division sizes the rank's pools
//! by, and every kernel the rank launches. Then over the device's owners, in the region of the
//! graph pool the division mapped, as the runner the rank's worker serves with. Both runners
//! are wired alike: the cache issues each batch's page work through the hook of
//! `crate::runner::causal_lm::wiring::page_work`, the worker group's split is set on the graphs,
//! and a member of an expert union joins it before its buckets are profiled.
//!
//! A rank whose model has a vision tower and whose group prefills ([`encodes`]) also encodes the
//! images of the requests it prefills: its vision runner (`RunnerId(1)`) writes each image's
//! encoder output into the rank's region of encoder outputs, and its causal runner, lent a
//! feature buffer (`CausalLmRunner::set_features`), copies the output of every image block of a
//! prefill into it before the replay (`specs/engine-worker-port.md` §1.1, §2.2). Both read and
//! write that region through one media memory of the rank (`BufferMemory`), and both are
//! profiled with it, the meta runners over a media memory that holds no device. The tower is
//! whole on every rank of a tensor group, so each rank encodes the whole output into its own
//! region, at the units the session gives every rank of the group alike.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use crate::batch::Stage;
use crate::memory::buffers::BufferMemory;
use crate::memory::cache::{CacheLayout, KvCacheMemory};
use crate::runner::causal_lm::experts::Member;
use crate::runner::causal_lm::{CausalLmConfig, CausalLmRunner};
use crate::runner::graphs::Graphs;
use crate::runner::model::TextModel;
use crate::runner::vision::VisionRunner;
use anyhow::{Context as _, Result};
use ops::Generation;
use platform::Stream;
use proto::config::WorkerGroupRole;

use super::model::{ModelRunner, split};
use crate::batch::capacity::variants;
use crate::batch::{Capacity, Phase};
use crate::memory::division::call_window;

/// The kernels a rank's runner and owners launch, as `(operator, key)`: what the engine resolves
/// the rank's serving generation for.
pub(crate) use crate::modules::kernels::Keys;

impl ModelRunner {
    /// The runner of `model` under `config`, over the rank's `cache` and computing
    /// in `graphs`, which replay on `stream` (`None` for graphs that hold no device), profiled
    /// (steps 7 and 22).
    ///
    /// The runner issues its page work through the cache, its forwards split over its worker
    /// group's communicator `group` at this rank's position, a runner on a device counts its
    /// routed layers' expert load (`Graphs::set_expert_load`), and `member` makes it the rank's
    /// member of the node's
    /// expert union: on a device its transport is created first, with `kernels`, on the stream
    /// the runner's worker issues on.
    ///
    /// # Errors
    ///
    /// What the runner, the graphs, the union or a forward of the profile run refuse.
    #[expect(
        clippy::too_many_arguments,
        reason = "the runner is joined to five owners: the model, its graphs and stream, the cache, \
                  the worker group's communicator and the expert union"
    )]
    pub(crate) fn runner(
        &self,
        model: Arc<dyn TextModel>,
        config: CausalLmConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: &Arc<Mutex<KvCacheMemory>>,
        group: Option<Arc<ops::Group>>,
        member: Option<Member>,
        kernels: &Generation,
    ) -> Result<CausalLmRunner> {
        let mut runner = CausalLmRunner::over_cache(model, config, graphs, stream.clone(), cache)
            .context("building the rank's causal runner")?;

        // The group's one axis is its whole width: a rank's split is its position among the
        // group's ranks. The meta contexts take the split alone: a profile run issues no
        // collective.
        let (rank, ranks) = split(self.mapping.position as usize, self.world_size);
        crate::runner::Forward::graphs(&runner).set_group(group, rank, ranks)?;

        // A serving runner counts the tokens each routed layer's experts take. The ranks of a
        // tensor group route the same tokens, so its first rank counts them for the group;
        // pipeline stages and sequence members route tokens or layers of their own and each
        // counts its own.
        if stream.is_some() && self.text_placement()?.tensor.rank() == 0 {
            let layers = self.expert_layers();
            if !layers.is_empty() {
                crate::runner::Forward::graphs(&runner)
                    .set_expert_load(&layers)
                    .context("allocating the rank's expert load")?;
            }
        }

        if let Some(mut member) = member {
            if let Some(stream) = &stream {
                member
                    .create_transport(kernels, stream)
                    .context("creating the expert union's transport")?;
            }
            runner
                .join_union(member)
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
    pub(crate) fn encodes_images(&self, model: &dyn TextModel) -> Result<bool> {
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
    pub(crate) fn image_rows(&self, model: &dyn TextModel) -> u32 {
        let Some(vision) = model.images() else {
            return 0;
        };
        let limits = &self.engine_config().model.generation_limits;
        let widest = self
            .buckets
            .iter()
            .filter(|bucket| bucket.variant.stage() == Stage::Prefill)
            .map(|bucket| bucket.tokens)
            .max()
            .unwrap_or(0);
        let row = u64::from(VisionRunner::feature_bytes(model)).max(1);
        let features = u32::try_from(limits.max_vision_feature_bytes / row).unwrap_or(u32::MAX);

        vision
            .max_image_rows()
            .min(limits.max_vit_grid_tokens)
            .min(widest)
            .min(features)
    }
}

/// Whether a text group of `role` encodes images, given a model with a vision tower: a model
/// group does, since a token request's image encodings are placed on the group of its prefill,
/// which reads them (`crate::scheduler`'s placement). An expert group encodes none.
pub(crate) fn encodes(role: WorkerGroupRole) -> bool {
    role == WorkerGroupRole::Model
}

/// The class of encoder outputs in the session of a text deployment whose cache is laid out as
/// `layout`: the one after the cache groups, before the product classes, where the scheduler
/// finds it.
///
/// # Errors
///
/// More cache groups than a session numbers classes.
pub(crate) fn encoder_class(layout: &CacheLayout) -> Result<u8> {
    u8::try_from(layout.group_count()).context("more cache groups than a session numbers classes")
}

/// The digest of the tensors an encoder output of `model`'s vision tower holds, which its class
/// states (`storage::runtime::Class::tensors`): rows of features of the model's width in its
/// activation type, then their rotary coordinates (`crate::runner::vision`).
pub(crate) fn feature_tensors(model: &dyn TextModel) -> [u8; 32] {
    let axes = model.images().map_or(0, |vision| vision.position_axes());

    let mut tensors = storage::key::Digest::new(b"uniserve.vision-features");
    tensors.text(proto::request::ImageEncoder::Vision.output());
    tensors.text(ops::abi::name(model.dtype()));
    tensors.number(u64::from(model.hidden()));
    tensors.number(u64::from(axes));
    tensors.finish()
}

/// The vision runner of `model` encoding images of at most `rows` rows
/// ([`ModelRunner::image_rows`]) over `graphs`, which replay on `stream` (`None` for graphs that
/// hold no device), writing the encoder outputs of class `class` into `memory`, the rank's media
/// memory, and sharing an image's conversion over `threads` threads, profiled (steps 7 and 22):
/// the forward of each grid it captures, which states its region and input bytes and the kernels
/// every grid of at most `rows` rows launches.
///
/// # Errors
///
/// What the runner refuses of the model or its graphs, or a forward of the profile run.
pub(crate) fn vision_runner(
    model: Arc<dyn TextModel>,
    graphs: Graphs,
    stream: Option<Stream>,
    memory: Arc<BufferMemory>,
    (class, rows): (u8, u32),
    threads: NonZeroUsize,
) -> Result<VisionRunner> {
    let runner = VisionRunner::new(model, graphs, stream, memory, (class, rows), threads)
        .context("building the rank's vision runner")?;
    crate::runner::Forward::graphs(&runner)
        .profile_run(&runner)
        .context("profiling the rank's vision runner")?;
    Ok(runner)
}

/// Runs `runner`'s profile run: the forward of every bucket it states under the meta context, which
/// states its region, shadow and input bytes and the kernels its graphs launch.
///
/// # Errors
///
/// What a forward refuses.
pub(crate) fn profile(runner: &CausalLmRunner) -> Result<()> {
    let graphs = crate::runner::Forward::graphs(runner);
    graphs
        .profile_run(runner)
        .context("profiling the rank's causal runner")
}

/// Every kernel `runner` launches: its graphs' profiled launches.
///
/// # Errors
///
/// None at present; the result keeps the callers' form.
pub(crate) fn keys(runner: &CausalLmRunner) -> Result<Keys> {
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
        config: &CausalLmConfig,
        text_model: &dyn TextModel,
        layout: &CacheLayout,
        seeds: Vec<storage::Key>,
        images: Option<u32>,
    ) -> Result<Capacity> {
        let mut phases = 0;
        let mut rows = [0; Phase::COUNT];
        for phase in &config.phases {
            phases |= 1 << phase.index();
            rows[phase.index()] = config.slots.max(1);
        }

        // The shapes a batch is formed against: a drafter's bucket is issued behind the batch it
        // follows, and no batch states it.
        let mut buckets: Vec<_> = config
            .buckets
            .iter()
            .filter(|bucket| {
                Phase::ALL
                    .iter()
                    .any(|phase| variants(*phase).contains(&bucket.variant))
            })
            .map(|bucket| bucket.shape())
            .collect();

        // The image encodings, one image a batch: each bucket the vision runner captures holds
        // one.
        let mut feature_bytes = 0;
        if let Some(images) = images {
            let encode = Phase::VisionEncode.index();
            phases |= 1 << encode;
            rows[encode] = config.slots.max(1);
            let captured = VisionRunner::captured(text_model, images)?;
            buckets.extend(captured.iter().map(|bucket| bucket.shape()));
            feature_bytes = VisionRunner::feature_bytes(text_model);
        }

        let (calls, _) = config.buckets.bounds();
        let window = call_window(self.queue_depth()?, calls as usize)
            .context("bounding the calls of a request the group holds unresolved")?;
        let model = &self.engine_config().model;

        Ok(Capacity {
            phases,
            slots: config.slots,
            kv_cache: Some(self.engine_config().kv_cache.clone()),
            cache_groups: layout.cache_groups(),
            seeds,
            buckets,
            rows,
            max_model_len: model.max_model_len,
            denoise_steps: 0,
            bos_token_id: model.bos,
            eos_token_ids: model.eos.clone(),
            token_history: text_model
                .token_history()
                .map_or(0, |history| history.width),
            feature_bytes,
            // The group's encoder identity and latent seed are stated from its ranks' weights by
            // the rank start (`crate::process::ranks::capacities`).
            encoder_identity: String::new(),
            latent_seed: 0,
            media_bytes: Vec::new(),
            pipeline: None,
            call_window: u32::try_from(window).unwrap_or(u32::MAX),
        })
    }
}
