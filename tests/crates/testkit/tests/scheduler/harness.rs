//! The harness every area of the suite builds on: a deployment stated in a few parameters, the
//! scheduler over the fake executors of its groups and the in-process buffer pool, a step that
//! moves all three as the engine's loop would, and readers of what the scheduler reported.
//!
//! - [`Deployment`] states the worker groups (their roles and functions), the cache groups of the
//!   model, speculation, chat images, and the sizes of the session; [`Deployment::build`] opens the
//!   session at the buffer pool and builds the scheduler with the built-in schedule this tree
//!   builds, whose allocator answers the buffer pool's first question.
//! - [`Harness::step`] is one pass: the buffer pool's turn (it takes the requests the last pass
//!   wrote, and writes the completions that are due), every message of the scheduler's inbox
//!   applied (the outputs of the batches the workers ran, the requests they stamped), then the
//!   scheduler's step. The fake responds to a batch as it is submitted, from its own rule and the
//!   tokens a case scripts ([`Harness::sample`]); the response reaches the scheduler at the next
//!   pass, as real workers' would, and the copies queued on a group run with its next batch.
//!   Every pass ends with the fake's record of A1 to A4 empty.
//! - The pace of the buffer pool: [`InProcessPool::delay`] and [`InProcessPool::withhold`] on
//!   [`Harness::pool`], and [`Harness::reorder`] for completions reordered within a window.
//!
//! The session's layout, by region index: per group `g` its KV arena (`kv-g`) and its slot rows
//! (`slots-g`); the host latent pool of stored trajectories. Its classes, in order: one context
//! class per cache group of the model (class `c` is cache group `c`), each block one page of a
//! KV unit placed in its group's arena by the queue pair's allocator; and the stored
//! trajectories. An image's encoder output is no class: a prefill computes it.

use engine::batch::Generations;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, unbounded};
use engine::batch::Capacity;
use engine::batch::cache::ContextPolicy;
use engine::batch::{
    BatchOutput, CallOutput, CallStatus, ErrorCode, ScheduleOutput, Shape, StepMode,
};
use engine::scheduler::{Clock, GraphLimits, Message, ModelCheckpoint, Output, Scheduler};
use engine::storage::pool::layout::align_of;
use proto::config::{
    BlockConfig, KvCacheConfig, SchedulerConfig, Tuning, WorkerGroupConfig, WorkerGroupId,
    WorkerGroupRole, WorkerRank,
};
use proto::report::{ForwardStats, SchedulerStats, StreamTime};
use proto::request::{
    Event, FinishReason, GenerationFeatures, GenerationLimits, GenerationRequest, ImageEncoder,
    ImageEncoderInput, ImageInput, MigrationCause, RejectionKind, RequestId,
};
use service::lock;
use storage::Key;
use storage::runtime::{self, Class, Completion, Context, GroupId, Medium, OwnerId, Region};
use testkit::executor::output_of;
use testkit::text::scored;
use testkit::{FakeExecutor, InProcessPool};

/// The event window the harness states as the consumer of every request it submits, as a daemon
/// states its own in its welcome.
const EVENT_WINDOW: std::num::NonZeroU32 = std::num::NonZeroU32::new(64).unwrap();

/// The first two worker groups of a deployment, as the session numbers them.
pub(crate) const A: GroupId = GroupId(0);
pub(crate) const B: GroupId = GroupId(1);

/// The tokens of a block of a cache group the deployment does not size otherwise: small, so that
/// a request crosses blocks, and asks for more of them, within a few calls.
pub(crate) const BLOCK: u32 = 4;

/// The end-of-sequence token of every deployment of the harness.
pub(crate) const EOS: u32 = testkit::EOS;

/// The bytes of one token of a chat image's encoder output.
const FEATURE_BYTES: u32 = 64;

/// The beginning-of-sequence token of every deployment of the harness.
pub(crate) const BOS: u32 = 1;

/// The bytes of a unit of each kind of region. A KV unit is one page of a block, and one slab of
/// the built-in allocator (`allocators::slab::SLAB`), which cuts an arena into slabs of its bytes:
/// an arena of `n` units holds `n` blocks.
pub(crate) const KV_UNIT: u64 = allocators::slab::SLAB;
const LATENT_UNIT: u64 = 4096;

/// A deployment of one scheduler, stated in a few parameters; [`Deployment::build`] makes the
/// harness over it.
#[derive(Clone, Debug)]
pub(crate) struct Deployment {
    /// Per worker group, in session order from [`A`]: its role and the functions it serves.
    groups: Vec<(WorkerGroupRole, Vec<String>)>,
    /// The model's cache groups, class `c` being cache group `c`: kind and block size in tokens.
    cache: Vec<(ContextPolicy, u32)>,
    /// The drafts a verification carries; 0 for a deployment that does not speculate.
    drafts: u32,
    /// The KV units of each group's arena.
    kv_units: u32,
    /// Optional immutable partner arena units (`[kv-g, kv-g-ro]`) for dual-arena `"always"` tests.
    dual_ro_units: Option<u32>,
    /// The units each group's KV region may grow to, when more than [`Deployment::kv_units`]: the
    /// region's limit, which the first session to name it opens it with.
    kv_limit: u32,
    /// How long a lend's KV is kept for its importer (`kv_cache_config.lease`).
    lease: Duration,
    /// The TCP endpoint the Storage Server of the scheduler's host listens at, which its lends
    /// name (`SchedulerConfig::storage`); `None` for a server that listens on none.
    storage: Option<String>,
    /// The pages of one block of each appended cache group, a KV unit each (a model lays out a
    /// page per layer).
    pages: usize,
    /// The bytes of each page of a block: a KV unit, or a fraction of one, so that one unit (one
    /// part of the arena, the size its used pages are stated in) holds the pages of several
    /// blocks, as a model's large arena parts do.
    page_bytes: u64,
    /// The page each cache group's block takes, by group, in bytes where a case states one
    /// ([`Deployment::shapes`]); `page_bytes` for the rest.
    shapes: Vec<Option<u64>>,
    /// The units of the host latent pool.
    latent_units: u32,
    /// The units of the host KV tier, a block a unit; 0 for a deployment without one.
    host_units: u32,
    /// The request slots of each group.
    slots: u32,
    /// The rows of the largest captured bucket, and the tokens of the widest prefill bucket.
    rows: u32,
    tokens: u32,
    /// The prefill chunk the step values state.
    chunk: u32,
    /// Whether the step values state the step's token budget (the widest prefill bucket's
    /// tokens); otherwise the scheduler takes the widest captured bucket's.
    states_budget: bool,
    /// The bound of the waiting queue the step values state.
    queued: Option<usize>,
    queue_depth: usize,
    /// The deployment's module, whose schedule covers the built-in one; `None` for the built-in.
    schedule: Option<registry::Module>,
    /// The bytes of each ring of the queue pair.
    ring_bytes: usize,
    /// Blocks of the groups' configurations: per entry the group's index, the block's name and
    /// the block.
    blocks: Vec<(usize, String, BlockConfig)>,
    /// The ranks of the groups that have more than one: per entry the group's index and its
    /// ranks, all on this host.
    ranks: Vec<(usize, usize)>,
    /// Whether another engine's session (another replica's, of regions and groups of its own)
    /// opened on the buffer pool first, so that the pool numbers this session's regions past
    /// that one's.
    beside: bool,
    /// Whether the scheduler asks the suite's media model ([`MEDIA_ARCHITECTURE`]) what each
    /// request computes next, its groups serving that model's calls ([`Deployment::media`]).
    media: bool,
    /// The identity of the weights of the groups' vision encoder (`Capacity::encoder_identity`);
    /// empty unless a case states one.
    encoder_identity: String,
    /// The name of the weights every rank serves, which the page seed of each cache class is
    /// computed from (`Capacity::seeds`), as an engine's ranks key their pages by their weights.
    weights: &'static str,
    /// The numerics the scheduler starts with (`None`: `testkit::numerics()`).
    numerics: Option<engine::batch::Numerics>,
    /// Optional replica namespace suffix for device regions and memories (so two replicas opened
    /// via `Harness::beside` address separate device arenas/GPUs, mirroring same-host P/D).
    replica: Option<&'static str>,
    /// The class encoding digest (`storage::runtime::Class::encoding`) stated for each cache class.
    encoding: [u8; 32],
}

impl Deployment {
    /// A token deployment: group [`A`] of the `Model` role serving prefills and decodes, over a
    /// model of one full-attention cache group of [`BLOCK`] tokens; 256 KV units, 8 slots, buckets
    /// of 8 rows and 64 tokens, chunks of 64 tokens, queue depth 2.
    pub(crate) fn tokens() -> Self {
        Self {
            groups: vec![(
                WorkerGroupRole::Model,
                vec!["prefill".to_owned(), "decode".to_owned()],
            )],
            cache: vec![(ContextPolicy::append(), BLOCK)],
            drafts: 0,
            kv_units: 256,
            dual_ro_units: None,
            kv_limit: 0,
            lease: proto::config::DEFAULT_LEASE,
            storage: None,
            pages: 1,
            page_bytes: KV_UNIT,
            shapes: Vec::new(),
            latent_units: 1 << 12,
            host_units: 0,
            slots: 8,
            rows: 8,
            tokens: 64,
            chunk: 64,
            states_budget: true,
            queued: None,
            queue_depth: 2,
            schedule: None,
            ring_bytes: 1 << 16,
            blocks: Vec::new(),
            ranks: Vec::new(),
            beside: false,
            media: false,
            encoder_identity: String::new(),
            weights: "testkit-weights",
            numerics: None,
            replica: None,
            encoding: [0; 32],
        }
    }

    /// A deployment whose single group serves image encoding alone and holds no KV cache.
    pub(crate) fn no_kv() -> Self {
        Self {
            groups: vec![(WorkerGroupRole::Model, vec!["encode_image".to_owned()])],
            cache: Vec::new(),
            ..Self::tokens()
        }
    }

    /// A media deployment: group [`A`] serves the calls of the suite's media model
    /// ([`MEDIA_ARCHITECTURE`], registered by the suite's deployment module), `encode`, the
    /// `denoise` steps and `decode_video` (no token function's name, which the fake would
    /// sample), as a host-mode bucket of one row each, over a model whose one context is a
    /// request's overwritten latents; 8 slots, queue depth 2. The scheduler asks that model
    /// each media request's calls ([`Harness::submit_media`]).
    pub(crate) fn media() -> Self {
        Self {
            groups: vec![(
                WorkerGroupRole::Model,
                MEDIA_FUNCTIONS
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect(),
            )],
            cache: vec![(ContextPolicy::overwrite(), 1)],
            schedule: Some(crate::execution::schedule::ranked()),
            media: true,
            ..Self::tokens()
        }
    }

    /// `count` copies of group [`A`] under the one scheduler, each with the same roles and
    /// functions.
    pub(crate) fn copies(mut self, count: usize) -> Self {
        let first = self.groups[0].clone();
        self.groups = vec![first; count];
        self
    }

    /// The model's cache groups, each with its kind and block size in tokens: full attention,
    /// a sliding window, a recurrent state.
    pub(crate) fn cache(mut self, groups: &[(ContextPolicy, u32)]) -> Self {
        self.cache = groups.to_vec();
        self
    }

    /// A deployment that speculates: its token groups verify `drafts` drafts per call; the
    /// drafter proposes `drafts` tokens with every sampled one, and each verification accepts
    /// every draft it carried ([`Harness::sample`] still names what it samples).
    pub(crate) fn speculative(mut self, drafts: u32) -> Self {
        self.drafts = drafts;
        for (_, functions) in &mut self.groups {
            if functions.iter().any(|f| f == "decode") {
                functions.push("verify".to_owned());
            }
        }
        self
    }

    /// A speculating deployment's token groups as a speculating rank states them: verifications
    /// in place of decodes, since the rank captures verification buckets and no decode bucket.
    pub(crate) fn verifying(mut self) -> Self {
        for (_, functions) in &mut self.groups {
            functions.retain(|function| function != "decode");
        }
        self
    }

    /// Chat images: the groups that prefill also encode images ([`chat_image`]), each token of an
    /// encoder output taking [`FEATURE_BYTES`].
    pub(crate) fn images(mut self) -> Self {
        for (_, functions) in &mut self.groups {
            if functions.iter().any(|f| f == "prefill") {
                functions.push("encode_image".to_owned());
            }
        }
        self
    }

    /// The identity of the weights of the groups' vision encoder, which the keys of the blocks
    /// holding an image's rows cover.
    pub(crate) fn encoder_identity(mut self, identity: &str) -> Self {
        self.encoder_identity = identity.to_owned();
        self
    }

    /// A group of its own that serves image encodes alone: one more group, of the `Model` role,
    /// which serves no token function.
    pub(crate) fn encoder(mut self) -> Self {
        self.groups
            .push((WorkerGroupRole::Model, vec!["encode_image".to_owned()]));
        self
    }

    /// The KV units of each group's arena: the blocks it holds.
    /// Opens another replica's session on the buffer pool before this deployment's.
    pub(crate) fn beside_another_replica(mut self) -> Self {
        self.beside = true;
        self
    }

    /// Lends whose KV is kept for `lease` (`kv_cache_config.lease`).
    pub(crate) fn lease(mut self, lease: Duration) -> Self {
        self.lease = lease;
        self
    }

    /// A Storage Server of the scheduler's host that listens at the TCP endpoint `endpoint`,
    /// which every lend of the scheduler names.
    pub(crate) fn storage(mut self, endpoint: &str) -> Self {
        self.storage = Some(endpoint.to_owned());
        self
    }

    pub(crate) fn kv_units(mut self, units: u32) -> Self {
        self.kv_units = units;
        self
    }

    /// Configures each group's context classes with a paired immutable arena (`[kv-g, kv-g-ro]`)
    /// initially holding `ro_units` units.
    pub(crate) fn dual_arena(mut self, ro_units: u32) -> Self {
        self.dual_ro_units = Some(ro_units);
        self
    }

    /// The numerics the scheduler starts keying its blocks by (default: `testkit::numerics()`).
    pub(crate) fn numerics(mut self, numerics: engine::batch::Numerics) -> Self {
        self.numerics = Some(numerics);
        self
    }

    /// Namespaces device regions and device memory with `name` so a replica opened beside another
    /// on the same buffer pool addresses distinct arenas and GPUs (same-host P/D disaggregation).
    pub(crate) fn replica(mut self, name: &'static str) -> Self {
        self.replica = Some(name);
        self
    }

    /// States `encoding` as each cache class's representation digest (`Class::encoding`).
    pub(crate) fn encoding(mut self, encoding: [u8; 32]) -> Self {
        self.encoding = encoding;
        self
    }

    /// KV regions that may grow to `units`, past the arena's own units, as a target of the same
    /// layout grows the regions it shares into segments its own ranks map.
    pub(crate) fn kv_limit(mut self, units: u32) -> Self {
        self.kv_limit = units;
        self
    }

    /// Blocks of one page of `shapes[c]` bytes, at the alignment the engine states for them, for
    /// cache group `c`: a model whose cache groups lay out pages of different sizes, as an
    /// attention layer's keys and values and a recurrent layer's state matrix are.
    pub(crate) fn shapes(mut self, shapes: &[u64]) -> Self {
        self.shapes = shapes.iter().copied().map(Some).collect();
        self
    }

    /// Blocks of `pages` pages, a KV unit each, as a model of that many layers lays them out.
    pub(crate) fn pages(mut self, pages: usize) -> Self {
        self.pages = pages;
        self
    }

    /// Block pages of `bytes` each, a fraction of a KV unit, so that one part of an arena holds
    /// the pages of several blocks.
    pub(crate) fn page_bytes(mut self, bytes: u64) -> Self {
        self.page_bytes = bytes;
        self
    }

    /// A host KV tier of `units` blocks (`host`), which every appended cache group's blocks may
    /// be copied to.
    pub(crate) fn host(mut self, units: u32) -> Self {
        self.host_units = units;
        self
    }

    /// Ranks that serve the weights named `weights`, whose pages are keyed by them.
    pub(crate) fn weights(mut self, weights: &'static str) -> Self {
        self.weights = weights;
        self
    }

    /// The request slots of each group, which bound the running requests.
    pub(crate) fn slots(mut self, slots: u32) -> Self {
        self.slots = slots;
        self
    }

    /// Buckets of `rows` rows and `tokens` prefill tokens, which bound a step's calls and tokens.
    pub(crate) fn batch(mut self, rows: u32, tokens: u32) -> Self {
        self.rows = rows;
        self.tokens = tokens;
        self
    }

    /// The prefill chunk the step values state.
    pub(crate) fn chunk(mut self, tokens: u32) -> Self {
        self.chunk = tokens;
        self
    }

    /// Step values that state no step token budget: the scheduler budgets each step by its
    /// configuration's, the widest prefill bucket's tokens.
    pub(crate) fn unstated_budget(mut self) -> Self {
        self.states_budget = false;
        self
    }

    /// The bound of the waiting queue the step values state.
    pub(crate) fn max_queued(mut self, requests: usize) -> Self {
        self.queued = Some(requests);
        self
    }

    /// The batches each group holds in flight.
    pub(crate) fn queue_depth(mut self, depth: usize) -> Self {
        self.queue_depth = depth;
        self
    }

    /// The deployment's module `module` registers the schedule every step calls.
    pub(crate) fn schedule(mut self, module: registry::Module) -> Self {
        self.schedule = Some(module);
        self
    }

    /// The bytes of each ring of the queue pair (a power of two of at least 64).
    pub(crate) fn ring_bytes(mut self, bytes: usize) -> Self {
        self.ring_bytes = bytes;
        self
    }

    /// Opens the session at a new in-process buffer pool, builds the scheduler over the fake
    /// executors of its groups with the built-in schedule, and steps until the scheduler's
    /// allocator answered the question the buffer pool asks it at its first turn.
    ///
    /// # Panics
    ///
    /// When the buffer pool refuses the layout or the scheduler refuses the deployment.
    pub(crate) fn build(self) -> Harness {
        let pool = InProcessPool::new(self.ring_bytes);
        self.open(pool, 1)
    }

    /// Opens the session of engine epoch `epoch` at `pool`, builds the scheduler as
    /// [`Deployment::build`] does, and steps until its allocator answered the pool's first
    /// question.
    fn open(self, mut pool: InProcessPool, epoch: u64) -> Harness {
        // The scheduler's records go to the case's output, filtered by `RUST_LOG`. With
        // `engine::scheduler::steps=debug` they are its step trace, which
        // `tools/verification/scheduler/scripts/steps.py` checks against the scheduler's model.
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_ansi(false)
            .with_test_writer()
            .try_init();

        let mut layout = self.layout();
        layout.epoch = epoch;
        let ids: Vec<GroupId> = (0..self.groups.len()).map(group_id).collect();

        let (inbox, messages) = unbounded();
        let fake = FakeExecutor::new(&ids, self.written(), inbox).with_history(self.history());
        let fake = match self.class_of(|kind| kind.is_overwrite()) {
            Some(class) => fake.with_checkpoints(class, BLOCK),
            None => fake,
        };
        let rule = Arc::new(Mutex::new(Rule::default()));
        let responding = Arc::clone(&rule);
        let fake = fake.with_output(Arc::new(move |batch: &ScheduleOutput| {
            respond(&responding, batch)
        }));

        // Another replica's session first: regions of other names and groups of other ids,
        // whose executor no case reads.
        if self.beside {
            let mut other = layout.clone();
            for region in &mut other.regions {
                region.name.push_str(" of another replica");
                region.space.push_str(" of another replica");
            }
            let offset = |id: GroupId| GroupId(id.0 + 32);
            for group in &mut other.groups {
                group.id = offset(group.id);
                group.memory.push_str(" of another replica");
            }
            for groups in &mut other.schedulers {
                for id in groups.iter_mut() {
                    *id = offset(*id);
                }
            }
            let other_ids: Vec<GroupId> = ids.iter().map(|id| offset(*id)).collect();
            let (other_inbox, _) = unbounded();
            let other_fake = FakeExecutor::new(&other_ids, self.written(), other_inbox);
            pool.open(&other, vec![other_fake])
                .unwrap_or_else(|refusal| {
                    panic!("the buffer pool refuses the other layout: {refusal}")
                });
        }
        let (opened, mut ends) = pool
            .open(&layout, vec![fake.clone()])
            .unwrap_or_else(|refusal| panic!("the buffer pool refuses the layout: {refusal}"));

        let groups: Vec<(WorkerGroupConfig, Capacity)> = (0..self.groups.len())
            .map(|index| (self.config(index), self.capacity(index)))
            .collect();
        let (output, outputs) = unbounded();
        let tuning = Arc::new(ArcSwap::from_pointee(self.tuning()));
        let mut scheduler = Scheduler::new(
            self.scheduler_config(),
            limits(),
            &layout,
            &opened,
            0,
            ends.remove(0),
            groups,
            (
                builtins().clone(),
                self.schedule.clone(),
                self.numerics.unwrap_or_else(testkit::numerics),
            ),
            Box::new(fake.clone()),
            output,
            Arc::new(Generations::default()),
            Arc::clone(&tuning),
        )
        .unwrap_or_else(|refusal| panic!("the scheduler refuses the deployment: {refusal}"));
        if self.media {
            scheduler
                .serve_model(media_model())
                .unwrap_or_else(|refusal| panic!("the scheduler opens no media model: {refusal}"));
        }

        // The scheduler reads its bounds on the harness's time, a fixed step per step, so its
        // decisions do not depend on how fast the host runs the case.
        let clock = Clock::driven();
        scheduler.set_clock(clock.clone());
        let mut harness = Harness {
            scheduler,
            clock,
            tuning,
            pool,
            fake,
            inbox: messages,
            outputs,
            record: Vec::new(),
            rule,
            submitted: Vec::new(),
            window: None,
            steps: 0,
            epoch,
            arenas: (0..self.groups.len())
                .map(|index| (self.region_name("kv", index), self.kv_units))
                .collect(),
            ring_bytes: self.ring_bytes,
            parked: None,
        };
        // The buffer pool asks the queue pair's allocator at its first turn, the scheduler answers
        // at its first step, and the pool takes the answer at its second turn: every case starts
        // with the question answered.
        harness.step();
        harness.step();
        harness
    }

    /// Namespaced device region or memory name for group `index`.
    fn region_name(&self, prefix: &str, index: usize) -> String {
        match self.replica {
            Some(replica) => format!("{prefix}-{replica}-{index}"),
            None => format!("{prefix}-{index}"),
        }
    }

    /// The session's layout ([`Harness`]'s module documentation states it).
    fn layout(&self) -> runtime::Open {
        let region = |name: String, tier, unit_bytes, reserved: u32, units: u32| Region {
            space: name.clone(),
            name,
            tier,
            unit_bytes,
            part_bytes: unit_bytes,
            reserved,
            units,
            limit: reserved + units,
            segments: Vec::new(),
            memory: String::new(),
        };
        let mut regions = Vec::new();
        let mut group_regions: Vec<(u8, u8, Option<u8>)> = Vec::with_capacity(self.groups.len());
        for group_index in 0..self.groups.len() {
            let kv_idx = index(regions.len());
            let mut kv = region(
                self.region_name("kv", group_index),
                Medium::Device,
                KV_UNIT,
                // A page's offset counts from the arena's first byte: an arena reserves no unit.
                0,
                self.kv_units,
            );
            kv.limit = kv.limit.max(self.kv_limit);
            regions.push(kv);
            let slots_idx = index(regions.len());
            regions.push(region(
                self.region_name("slots", group_index),
                Medium::Device,
                1,
                1,
                self.slots,
            ));
            let ro_idx = self.dual_ro_units.map(|ro_units| {
                let r = index(regions.len());
                let mut ro = region(
                    format!("{}-ro", self.region_name("kv", group_index)),
                    Medium::Device,
                    KV_UNIT,
                    0,
                    ro_units,
                );
                ro.limit = ro.limit.max(self.kv_limit);
                regions.push(ro);
                r
            });
            group_regions.push((kv_idx, slots_idx, ro_idx));
        }
        let latents = index(regions.len());
        regions.push(region(
            "latents".into(),
            Medium::Host,
            LATENT_UNIT,
            0,
            self.latent_units,
        ));
        // The host KV tier: a block of an appended cache group takes one of its units.
        let host = (self.host_units > 0).then(|| {
            let host = index(regions.len());
            regions.push(region(
                "host".into(),
                Medium::Host,
                KV_UNIT,
                0,
                self.host_units,
            ));
            host
        });

        // Each cache group is a context class whose block is one page of a KV unit, placed in its
        // group's arena by the queue pair's allocator: a KV region of `kv_units` units holds
        // that many blocks. A sized block (a trajectory) states its units when it is asked for.
        let mut classes: Vec<Class> = self
            .cache
            .iter()
            .enumerate()
            .map(|(group, (policy, positions))| Class {
                units: 0,
                host: host
                    .filter(|_| !policy.is_overwrite())
                    .map(|host| (host, 1)),
                tensors: [0; 32],
                encoding: self.encoding,
                context: Some(if policy.is_overwrite() {
                    Context::Overwritten
                } else {
                    Context::Appended {
                        positions: *positions,
                    }
                }),
                // Each page at the alignment the engine states for its bytes.
                pages: match self.shapes.get(group).copied().flatten() {
                    Some(bytes) => vec![(bytes, align_of(bytes))],
                    None => vec![(self.page_bytes, align_of(self.page_bytes)); self.pages],
                },
            })
            .collect();
        let sized = |host| Class {
            units: 0,
            host,
            tensors: [0; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        };
        // The trajectory class.
        classes.push(sized(Some((latents, 0))));
        let trajectory = index(classes.len() - 1);

        let groups = (0..self.groups.len())
            .map(|at| {
                let (kv, slots, ro) = group_regions[at];
                let per_class = (0..classes.len()).map(|class| {
                    if class < self.cache.len() {
                        match ro {
                            Some(ro) => vec![kv, ro],
                            None => vec![kv],
                        }
                    } else {
                        Vec::new()
                    }
                });
                runtime::Group {
                    id: group_id(at),
                    memory: self.region_name("gpu", at),
                    slots,
                    regions: per_class.collect(),
                    receives: Vec::new(),
                    parts: Vec::new(),
                }
            })
            .collect();

        runtime::Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions,
            classes,
            trajectory,
            groups,
            schedulers: vec![(0..self.groups.len()).map(group_id).collect()],
        }
    }

    /// The classes a prefill, decode or verification row writes at the block of each of its cache
    /// positions, with their block sizes: every cache group but a recurrent state, whose
    /// checkpoints rows name.
    fn written(&self) -> Vec<(u8, u32)> {
        let classes = (0..).zip(&self.cache);
        let written = classes.filter(|(_, (kind, _))| !kind.is_overwrite());
        written.map(|(class, (_, block))| (class, *block)).collect()
    }

    /// The classes whose every earlier position a token row reads: the full-history appended
    /// ones, each with its block's tokens.
    fn history(&self) -> Vec<(u8, u32)> {
        let classes = (0..).zip(&self.cache);
        let full = classes.filter(|(_, (kind, _))| kind.is_full_history());
        full.map(|(class, (_, block))| (class, *block)).collect()
    }

    /// The class of the first cache group of a kind.
    fn class_of(&self, kind: impl Fn(&ContextPolicy) -> bool) -> Option<u8> {
        let found = self.cache.iter().position(|(of, _)| kind(of))?;
        u8::try_from(found).ok()
    }

    /// Group `index`'s configuration: its ranks on this host, one unless stated
    /// ([`Deployment::ranks`]), with the deployment's queue depth and the blocks stated for it
    /// ([`Deployment::block`]).
    fn config(&self, index: usize) -> WorkerGroupConfig {
        let ranks = self
            .ranks
            .iter()
            .rev()
            .find(|(group, _)| *group == index)
            .map_or(1, |&(_, count)| count);
        let rank = WorkerRank {
            host: "localhost".to_owned(),
            device: "cpu".parse().unwrap(),
        };
        WorkerGroupConfig {
            id: WorkerGroupId(format!("group-{index}")),
            role: self.groups[index].0,
            copies: 1,
            ranks: vec![rank; ranks],
            blocks: self
                .blocks
                .iter()
                .filter(|(group, ..)| *group == index)
                .map(|(_, name, block)| (name.clone(), block.clone()))
                .collect(),
            queue_depth: self.queue_depth,
            mem_fraction_static: None,
        }
    }

    /// What group `index`'s workers state: its functions, its slots, the model's cache groups
    /// for a group that runs token calls, a bucket of the deployment's rows for each function it
    /// serves (and its tokens for prefills), and for a group that encodes the deployment's
    /// encoder identity. A group of a model that keeps a recurrent state serves no refill, as its
    /// ranks state none: a refill would evaluate positions behind its slot's own from a state the
    /// runner has none of.
    fn capacity(&self, index: usize) -> Capacity {
        let functions: Vec<String> = self.groups[index].1.clone();
        let serves = |name: &str| functions.iter().any(|function| function == name);
        let tokens = ["prefill", "decode", "verify"].into_iter().any(serves);

        let mut buckets = Vec::new();
        let mut encoders = BTreeMap::new();
        if serves("prefill") {
            buckets.push(Shape::step(
                "prefill",
                StepMode::PREFILL_OUTPUT,
                self.rows,
                self.tokens,
            ));
        }
        if serves("decode") {
            buckets.push(Shape::step(
                "decode",
                StepMode::DECODE_SAMPLED,
                self.rows,
                self.rows,
            ));
        }
        if serves("verify") {
            let tokens = self.rows * (1 + self.drafts);
            buckets.push(Shape::step(
                "verify",
                StepMode::DECODE_SAMPLED,
                self.rows,
                tokens,
            ));
        }
        // A group that encodes images computes them within its prefills: its vision encoder
        // states no bucket of its own.
        if serves("encode_image") {
            encoders.insert(
                proto::request::ImageEncoder::Vision,
                "encode_image".to_owned(),
            );
        }
        if self.media {
            for function in &functions {
                buckets.push(Shape::step(function.clone(), StepMode::HOST, 1, 0));
            }
        }
        if serves("encode_latent") {
            encoders.insert(
                proto::request::ImageEncoder::Latent,
                "encode_latent".to_owned(),
            );
            buckets.push(Shape::host_tokens("encode_latent", self.rows, self.tokens));
        }

        Capacity {
            functions: functions
                .iter()
                .map(|function| (function.clone(), self.slots))
                .collect(),
            slots: self.slots,
            kv_cache: (tokens || self.media).then(|| KvCacheConfig {
                block_size: self.block_size(),
                host_tier: false,
                ..KvCacheConfig::default()
            }),
            cache_groups: if tokens || self.media {
                self.cache.clone()
            } else {
                Vec::new()
            },
            seeds: if tokens || self.media {
                self.seeds()
            } else {
                Vec::new()
            },
            buckets: buckets.into(),
            max_model_len: 4096,
            bos_token_id: BOS,
            encoders,
            encoder_identity: if serves("encode_image") {
                self.encoder_identity.clone()
            } else {
                String::new()
            },
            eos_token_ids: vec![EOS],
            token_history: 0,
            feature_bytes: if serves("encode_image") {
                FEATURE_BYTES
            } else {
                0
            },
            call_window: 2,
        }
    }

    /// The page seed of each cache class: `storage::key::page_seed` of the class's page
    /// identity, the digest of the deployment's weights and the class, as an engine's ranks
    /// state them (`KvStorage::page_identities`).
    fn seeds(&self) -> Vec<storage::Key> {
        (0..self.cache.len())
            .map(|class| {
                let mut identity = storage::key::Digest::new(b"testkit-page-identity");
                identity.text(self.weights);
                identity.number(class as u64);
                storage::key::page_seed(&identity.key())
            })
            .collect()
    }

    /// What a kernel generation of this deployment's graphs bounds a serving scheduler to
    /// (`Message::SetGraphs`): each group's captured shapes and functions, the scheduler
    /// configuration, and the model the scheduler asks (the media model's, the one it was
    /// opened over), as a generation of another `num_draft_tokens` states them at its switch.
    pub(crate) fn graphs(&self) -> GraphLimits {
        let ids = 0..self.groups.len();
        GraphLimits {
            config: self.scheduler_config(),
            buckets: ids
                .clone()
                .map(|index| (group_id(index), self.capacity(index).buckets.to_vec()))
                .collect(),
            functions: ids
                .map(|index| (group_id(index), self.capacity(index).functions))
                .collect(),
            max_logprobs: limits().max_logprobs,
            model: self.media.then(|| ModelCheckpoint(media_model())),
        }
    }

    /// The deployment's block size: that of the cache group with the widest token rows; `None` for
    /// a model of no cache.
    fn block_size(&self) -> Option<NonZeroU32> {
        self.cache
            .iter()
            .map(|(_, block)| *block)
            .max()
            .and_then(NonZeroU32::new)
    }

    /// The scheduler's configuration: as many running requests as the groups hold slots for
    /// together in the function fewest slots serve, the step's limits of the buckets, and the
    /// deployment's block size, which the groups' capacities state too (as
    /// `SchedulerConfig::of` resolves it from the engine's configuration).
    fn scheduler_config(&self) -> SchedulerConfig {
        let mut served: HashMap<&str, u32> = HashMap::new();
        for (_, functions) in &self.groups {
            for function in functions {
                *served.entry(function.as_str()).or_default() += self.slots;
            }
        }
        let running = served.values().copied().min().unwrap_or(self.slots);
        SchedulerConfig {
            max_batch: NonZeroUsize::new(self.rows as usize).unwrap_or(NonZeroUsize::MIN),
            max_num_batched_tokens: self.tokens as usize,
            max_running_requests: running as usize,
            draft_tokens: self.drafts as usize,
            block_tokens: self
                .block_size()
                .map_or(proto::config::DEFAULT_BLOCK_SIZE, NonZeroU32::get),
            starvation_timeout: proto::config::DEFAULT_STARVATION_TIMEOUT,
            lease: self.lease,
            storage: self.storage.clone(),
            ..SchedulerConfig::default()
        }
    }

    /// The step values of the deployment: its chunk, step tokens (unless it leaves them to the
    /// widest captured bucket), calls and queue bound, of revision 0.
    fn tuning(&self) -> Tuning {
        Tuning {
            revision: 0,
            chunked_prefill_size: NonZeroUsize::new(self.chunk as usize),
            max_batch: NonZeroUsize::new(self.rows as usize).unwrap_or(NonZeroUsize::MIN),
            max_num_batched_tokens: self
                .states_budget
                .then(|| NonZeroUsize::new(self.tokens as usize))
                .flatten(),
            max_queued_requests: self.queued.and_then(NonZeroUsize::new),
            queue_depths: Default::default(),
            prefix_caching: true,
            host_tier: true,
            copy_budget: proto::config::DEFAULT_COPY_BUDGET,
            report_period: proto::config::DEFAULT_REPORT_PERIOD,
            watchdog_timeout: proto::config::DEFAULT_WATCHDOG_TIMEOUT,
            sanitizer: proto::config::SanitizerConfig::default(),
            nvtx_ranges: false,
            kernel_records: None,
            kv_events: Default::default(),
            // Each step takes the bound of its step values, so they state the deployment's.
            starvation_timeout: proto::config::DEFAULT_STARVATION_TIMEOUT,
            prefetch_min_tokens: proto::config::DEFAULT_PREFETCH_MIN_TOKENS,
            schedule_fuel: proto::config::DEFAULT_SCHEDULE_FUEL,
            prefetch_timeout_base: proto::config::DEFAULT_PREFETCH_TIMEOUT_BASE,
            prefetch_timeout_per_ki_token: proto::config::DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN,
            lease: self.lease,
            boundary_interval: proto::config::DEFAULT_BOUNDARY_INTERVAL,
            checkpoint_interval: proto::config::DEFAULT_CHECKPOINT_INTERVAL,
        }
    }
}

/// The built-in packages' module of the source tree, which every case's schedule is registered
/// over.
pub(crate) fn builtins() -> &'static registry::Module {
    registry::tree_builtins().expect("the built-in packages build")
}

/// The architecture of the suite's media model, which its deployment module registers
/// (`tests/deployment`): a media request's calls are `encode`, one `denoise` a step of its
/// record and `decode_video`.
pub(crate) const MEDIA_ARCHITECTURE: &str = "TestkitPlannedMedia";

/// The functions of the suite's media model's calls.
const MEDIA_FUNCTIONS: [&str; 3] = ["encode", "denoise", "decode_video"];

/// A configuration-only checkpoint of the suite's media model: a `config.json` that names its
/// architecture and nothing else, which the scheduler opens over no shard.
fn media_checkpoint() -> std::path::PathBuf {
    static ROOT: OnceLock<std::path::PathBuf> = OnceLock::new();

    ROOT.get_or_init(|| {
        let root = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("media-checkpoint");
        std::fs::create_dir_all(&root).expect("the checkpoint's directory is made");
        let config = format!("{{\"architectures\": [\"{MEDIA_ARCHITECTURE}\"]}}");
        std::fs::write(root.join("config.json"), config)
            .expect("the checkpoint's config is written");
        root
    })
    .clone()
}

/// The checkpoint of the suite's media model as its schedulers ask it: one opening, which every
/// scheduler's model and every generation's graphs name.
fn media_model() -> Arc<weights::Checkpoint> {
    static MODEL: OnceLock<Arc<weights::Checkpoint>> = OnceLock::new();

    Arc::clone(
        MODEL.get_or_init(|| Arc::new(weights::Checkpoint::config_only(&media_checkpoint()))),
    )
}

/// A media request of `steps` denoising steps, which writes no cache and reads none, as the
/// daemon submits a video request a model's processor lowered.
pub(crate) fn media_request(id: u64, steps: u32) -> proto::request::MediaRequest {
    proto::request::MediaRequest {
        request_id: RequestId(id),
        trace: 0,
        priority: 0,
        media: hlse::request::Media {
            width: 64,
            height: 64,
            frames: 8,
            fps: 8,
            seed: id,
            steps,
            units: 1,
            prompt: vec![1, 2, 3],
            ..hlse::request::Media::default()
        },
        cache: proto::request::CachePolicy::default(),
        containers: Vec::new(),
    }
}

/// The generation limits of every deployment: room for the images and scores a case asks for.
fn limits() -> GenerationLimits {
    GenerationLimits {
        features: GenerationFeatures::all(),
        max_vae_grid_tokens: 1 << 16,
        max_vit_grid_tokens: 1 << 16,
        max_latent_feature_bytes: 1 << 30,
        max_vision_feature_bytes: 1 << 30,
        encoder_cache_entries: 64,
        max_logprobs: 8,
    }
}

fn group_id(index: usize) -> GroupId {
    GroupId(index as u8)
}

fn index(at: usize) -> u8 {
    u8::try_from(at).unwrap()
}

/// What the fake's batches return beside its own rule (`testkit::executor::output_of`).
#[derive(Default)]
struct Rule {
    /// Per request, the tokens its sampling calls sample, in order; the fake's draw after them.
    text: HashMap<RequestId, VecDeque<u32>>,
    /// Per request, the failure every later call of it returns.
    failing: HashMap<RequestId, (ErrorCode, Option<String>)>,
    /// The microseconds of copy-stream time each batch's workers observe, when a case states
    /// them ([`Harness::observe_copies`]).
    copy_us: Option<u64>,
}

/// A batch's output: the fake's rule, with each call of a failing request failed, the tokens a
/// verification's row holds past its first accepted where the host staged them, and a scripted
/// token in place of the one the call samples.
fn respond(rule: &Mutex<Rule>, batch: &ScheduleOutput) -> Result<BatchOutput, engine::Error> {
    let mut output = output_of(batch, None);
    let mut rule = lock(rule);
    if let Some(us) = rule.copy_us {
        let copy = StreamTime {
            stream: "copy".to_owned(),
            state: "busy".to_owned(),
        };
        output.forward_stats = Some(ForwardStats {
            stream_us: BTreeMap::from([(copy, us)]),
            ..ForwardStats::default()
        });
    }
    let token = matches!(batch.function.as_ref(), "prefill" | "decode" | "verify");

    for (index, call) in output.calls.iter_mut().enumerate() {
        let Some(id) = batch.requests.get(index).copied() else {
            continue;
        };
        if let Some((code, message)) = rule.failing.get(&id).cloned() {
            *call = CallOutput {
                status: CallStatus::Error,
                error_code: Some(code),
                error_message: message,
                tokens: Vec::new(),
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                ..call.clone()
            };
            continue;
        }
        if !token || call.tokens.is_empty() {
            continue;
        }

        let mut tokens = if batch.function == "verify" {
            drafts_of(batch, index)
        } else {
            Vec::new()
        };
        let sampled = rule
            .text
            .get_mut(&id)
            .and_then(VecDeque::pop_front)
            .unwrap_or(call.tokens[0]);
        tokens.push(sampled);
        call.token_logprobs = tokens.iter().map(|token| scored(*token)).collect();
        call.tokens = tokens;
    }
    Ok(output)
}

/// The drafts call `index` of a verification carried: its input ids after its first.
fn drafts_of(batch: &ScheduleOutput, index: usize) -> Vec<u32> {
    let rows = &batch.columns.rows;
    let Some(call) = rows.calls.get(index) else {
        return Vec::new();
    };
    let offset = |row: u32| {
        let at = rows.query_offsets.get(row as usize).copied().unwrap_or(0);
        usize::try_from(at).unwrap_or(0)
    };
    let span = offset(call.rows.start)..offset(call.rows.end);
    let ids = batch.columns.input_ids.get(span).unwrap_or_default();
    ids.iter()
        .skip(1)
        .filter_map(|id| u32::try_from(*id).ok())
        .collect()
}

/// The harness's time of one step: a tenth of the scheduler's floor of a withheld placement's
/// bound (a millisecond), so a placement the pool gives a few turns late launches with its answer
/// and one it withholds for ten steps is set aside.
const STEP_TIME: Duration = Duration::from_micros(100);

/// The scheduler of a [`Deployment`], the fake executors of its groups, the buffer pool, and the
/// record of everything the scheduler reported.
pub(crate) struct Harness {
    pub(crate) scheduler: Scheduler,
    /// The time the scheduler reads its bounds on, advanced [`STEP_TIME`] each step.
    clock: Clock,
    /// The step values the scheduler reads at every step, as its engine shares them.
    tuning: Arc<ArcSwap<Tuning>>,
    pub(crate) pool: InProcessPool,
    pub(crate) fake: FakeExecutor,
    /// The scheduler's inbox, which the fake's outputs and stamped requests reach.
    inbox: Receiver<Message>,
    outputs: Receiver<Output>,
    /// Every output of the scheduler, in the order it was sent.
    record: Vec<Output>,
    rule: Arc<Mutex<Rule>>,
    /// Every request submitted, in order.
    submitted: Vec<RequestId>,
    /// The steps over which completions are held back and then written in reverse
    /// ([`Harness::reorder`]).
    window: Option<u64>,
    /// The steps taken.
    pub(crate) steps: u64,
    /// The engine epoch whose session the scheduler serves.
    epoch: u64,
    /// Each group's KV arena by name, with the units the epoch states of it: what its
    /// promotion resizes.
    arenas: Vec<(String, u32)>,
    /// The ring bytes of the session's queue pairs, which a parked epoch's stand-in pool takes.
    ring_bytes: usize,
    /// The epoch this one runs beside ([`Harness::beside`]), parked with its session open; it
    /// holds a stand-in pool while this one serves.
    parked: Option<Box<Harness>>,
}

impl Harness {
    /// The engine epoch that succeeds this one with `deployment`, as a change of the engine
    /// alone makes it: a session of the next epoch opened at the same buffer pool, whose regions
    /// of the same names it shares with this epoch's, with a scheduler of its own. This epoch's
    /// scheduler ends and its session closes once the successor's is open, as the serving
    /// engine's does when it drained, so the blocks it cached stay in the shared regions; the
    /// successor's promotion then resizes each group's KV arena to its units, which leases the
    /// arena's ledger to its queue pair.
    ///
    /// # Panics
    ///
    /// When this epoch has no session, or an arena's resize is not replied to.
    pub(crate) fn succeed(self, deployment: Deployment) -> Harness {
        let ended = self.epoch;
        let mut successor = deployment.open(self.pool, ended + 1);
        assert!(successor.pool.close(ended), "epoch {ended} had no session");
        successor.promote();
        successor
    }

    /// The engine epoch that runs beside this one with `deployment`, as an update's target
    /// does: a session of the next epoch opened at the same buffer pool, sharing the regions of
    /// the same names, promoted as [`Harness::succeed`] promotes it. This epoch is parked with
    /// its session open, its scheduler stepping no more until [`Harness::roll_back`].
    ///
    /// # Panics
    ///
    /// When an arena's resize is not replied to.
    pub(crate) fn beside(mut self, deployment: Deployment) -> Harness {
        let stand_in = InProcessPool::new(self.ring_bytes);
        let pool = std::mem::replace(&mut self.pool, stand_in);
        let mut target = deployment.open(pool, self.epoch + 1);
        target.promote();
        target.parked = Some(Box::new(self));
        target
    }

    /// The rollback of the epoch [`Harness::beside`] opened: its session closes, and the
    /// epoch it ran beside serves again, promoted once more (its arenas resized to its own
    /// units), with whatever it knew of the shared regions when it was parked.
    ///
    /// # Panics
    ///
    /// When this epoch runs beside none, or an arena's resize is not replied to.
    pub(crate) fn roll_back(mut self) -> Harness {
        let mut serving = *self.parked.take().expect("this epoch runs beside none");
        let stand_in = InProcessPool::new(self.ring_bytes);
        serving.pool = std::mem::replace(&mut self.pool, stand_in);
        assert!(
            serving.pool.close(self.epoch),
            "epoch {} had no session",
            self.epoch
        );
        serving.promote();
        serving
    }

    /// The promotion's resize of each group's KV arena to the units the epoch states, which
    /// leases the arena's ledger to this epoch's queue pair.
    fn promote(&mut self) {
        for (name, units) in self.arenas.clone() {
            self.resize(&name, units);
        }
    }

    /// One pass of the engine's loop over the scheduler: the buffer pool's turn, every message of
    /// the scheduler's inbox applied, then the scheduler's step; returns whether the step formed
    /// a batch. Ends with the scheduler's side of A1 to A4 checked
    /// (`tools/verification/README.md`, Composition).
    ///
    /// # Panics
    ///
    /// When the fake recorded a breach of A1 to A4, naming each.
    pub(crate) fn step(&mut self) -> bool {
        if let Some(window) = self.window
            && self.steps.is_multiple_of(window)
        {
            // The completions held over the window fall due together, in reverse.
            self.pool.release();
            self.pool.withhold(|_, _| true);
        }
        self.pool.turn().unwrap();
        while let Ok(message) = self.inbox.try_recv() {
            self.scheduler.apply(message);
        }
        self.clock.advance(STEP_TIME);
        let formed = self.scheduler.step();
        self.steps += 1;
        self.record.extend(self.outputs.try_iter());

        let violations = self.fake.violations();
        assert!(
            violations.is_empty(),
            "the scheduler broke A1 to A4 by step {}: {violations:#?}",
            self.steps
        );
        formed
    }

    /// One step on a device that runs each batch through the step after the one that formed it:
    /// the batches on the device before this step are responded to once it ends, so their outputs
    /// reach the scheduler at the next step, while the batches this step formed stay on the
    /// device until then. The case holds the fake's batches first ([`FakeExecutor::hold`]).
    /// Returns whether the step formed a batch.
    pub(crate) fn step_slow(&mut self) -> bool {
        let on_device = self.fake.held();
        let formed = self.step();
        self.fake.release(on_device);
        formed
    }

    /// Takes `steps` steps.
    pub(crate) fn run(&mut self, steps: u64) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Steps until `done` holds, at most `steps` steps; returns the steps taken.
    ///
    /// # Panics
    ///
    /// When `done` does not hold after `steps` steps.
    /// Advances the time the scheduler reads its bounds on by `by`, beside the steps' own.
    pub(crate) fn advance(&self, by: Duration) {
        self.clock.advance(by);
    }

    pub(crate) fn run_until(&mut self, steps: u64, mut done: impl FnMut(&mut Self) -> bool) -> u64 {
        for taken in 0..steps {
            if done(self) {
                return taken;
            }
            self.step();
        }
        assert!(
            done(self),
            "not reached in {steps} steps: {}",
            self.summary()
        );
        steps
    }

    /// What a failed case reports: per request submitted, its tokens and its last event; the
    /// requests the buffer pool owes responses to and withholds; the scheduler's failure.
    pub(crate) fn summary(&self) -> String {
        let mut lines = Vec::new();
        for id in &self.submitted {
            let events = self.events(*id);
            lines.push(format!(
                "request {}: {} tokens, last event {:?}",
                id.0,
                self.tokens(*id).len(),
                events.last()
            ));
        }
        let owed = self.pool.requests().iter().filter(|(_, id, request)| {
            responded_to(request)
                && !self
                    .pool
                    .completions()
                    .iter()
                    .any(|(_, responded, _)| responded == id)
        });
        let owed: Vec<String> = owed.map(|(_, _, request)| format!("{request:?}")).collect();
        lines.push(format!("owed by the buffer pool: {owed:#?}"));
        lines.push(format!("withheld: {}", self.pool.withheld()));
        lines.push(format!("failure: {:?}", self.failure()));
        lines.join("\n")
    }

    /// Steps until every request submitted has ended and the buffer pool holds nothing of any of
    /// them: no slot row and no private block. At most `steps` steps.
    ///
    /// # Panics
    ///
    /// As [`Harness::run_until`].
    pub(crate) fn settle(&mut self, steps: u64) -> u64 {
        self.run_until(steps, |harness| {
            harness
                .submitted
                .iter()
                .all(|id| harness.terminal(*id).is_some())
                && harness.held() == 0
        })
    }

    /// Submits a token request, as the daemon does (`Message::AddRequest`), under the event window
    /// the harness states as its consumer ([`EVENT_WINDOW`]).
    pub(crate) fn submit(&mut self, request: GenerationRequest) -> RequestId {
        self.add(request.into())
    }

    /// Submits a media request, as the daemon does a video request (`Message::AddRequest`), with
    /// no condition, under the harness's event window.
    pub(crate) fn submit_media(&mut self, request: proto::request::MediaRequest) -> RequestId {
        self.add(proto::request::Request::Media(Box::new(request)))
    }

    /// Hands the scheduler `request` as its warm-up request, as the engine does when admission
    /// opens (`Message::WarmUp`), under the harness's event window. The scheduler gives it its id.
    pub(crate) fn warm_up(&mut self, request: GenerationRequest) {
        self.apply(Message::WarmUp(Box::new(request), EVENT_WINDOW));
    }

    fn add(&mut self, request: proto::request::Request) -> RequestId {
        let id = request.request_id();
        self.submitted.push(id);
        self.apply(Message::AddRequest(request, EVENT_WINDOW, Vec::new()));
        id
    }

    /// Applies a message from the engine or the daemon between two steps, as the loop applies each
    /// one it takes (`Cancel`, `Acknowledge`, `Consumed`, `Pause`, `Drain`, ...), and records what
    /// the scheduler reported at once.
    /// Replaces the step values by `change` of them, as the engine's `Tune` does: the scheduler
    /// reads them from its next step on.
    pub(crate) fn tune(&mut self, change: impl FnOnce(&mut Tuning)) {
        let mut tuning = Tuning::clone(&self.tuning.load());
        change(&mut tuning);
        self.tuning.store(Arc::new(tuning));
    }

    pub(crate) fn apply(&mut self, message: Message) {
        self.scheduler.apply(message);
        self.record.extend(self.outputs.try_iter());
    }

    /// The tokens request `id`'s next sampling calls sample, one each, in order; after them the
    /// fake's draw. A verification samples the token after the drafts it accepts.
    pub(crate) fn sample(&self, id: RequestId, tokens: &[u32]) {
        let mut rule = lock(&self.rule);
        rule.text.entry(id).or_default().extend(tokens);
    }

    /// Every later batch's workers observe `us` microseconds of the copy stream's busy time, as
    /// a rank reports the host tier's copies it ran with the batch (`ForwardStats::stream_us`).
    pub(crate) fn observe_copies(&self, us: u64) {
        lock(&self.rule).copy_us = Some(us);
    }

    /// Fails every later call of request `id` with `code` and, for an input error, the message
    /// the rank states; `None` stops failing it.
    pub(crate) fn fail_calls(&self, id: RequestId, failure: Option<(ErrorCode, Option<String>)>) {
        let mut rule = lock(&self.rule);
        match failure {
            Some(failure) => rule.failing.insert(id, failure),
            None => rule.failing.remove(&id),
        };
    }

    /// Reorders the buffer pool's completions within windows of `steps` steps: every completion
    /// is withheld, and at the start of each window those withheld are written together, in the
    /// reverse of the order they were produced. `None` writes them as they fall due again. Takes
    /// the buffer pool's withholding over while it is set.
    pub(crate) fn reorder(&mut self, steps: Option<u64>) {
        self.window = steps.map(|steps| steps.max(1));
        self.pool.reorder(steps.is_some());
        match steps {
            Some(_) => self.pool.withhold(|_, _| true),
            None => self.pool.release(),
        }
    }

    /// The number the buffer pool gives the session's region `name` (`kv-0`, `slots-0`,
    /// `buffers`, `latents`), which `Message::Resize` names.
    pub(crate) fn region(&mut self, name: &str) -> u8 {
        self.pool.region_number(name).unwrap()
    }

    /// Grants this epoch's segment `ordinal` of `units` units from unit `first` to the session's
    /// region `name`, as the head does once the epoch's ranks created it for a region that grows
    /// past the segments it has.
    ///
    /// # Panics
    ///
    /// When the buffer pool refuses the segment.
    pub(crate) fn grant(&mut self, name: &str, ordinal: u32, first: u32, units: u32) {
        let region = self.region(name);
        let segment = storage::protocol::Segment {
            epoch: self.epoch,
            ordinal,
        };
        self.pool
            .grant_segments(region, first, &[(segment, units)])
            .unwrap_or_else(|refusal| panic!("the buffer pool refuses the segment: {refusal}"));
    }

    /// Resizes the session's region `name` to `units` as the engine does (`Message::Resize`),
    /// stepping until the reply, and returns the units the region reached.
    ///
    /// # Panics
    ///
    /// When no reply arrives within 20 steps.
    pub(crate) fn resize(&mut self, name: &str, units: u32) -> u32 {
        let region = self.region(name);
        let (reply, replied) = crossbeam_channel::bounded(1);
        self.apply(Message::Resize(region, units, reply));
        let mut reached = None;
        self.run_until(20, |_| {
            reached = replied.try_recv().ok();
            reached.is_some()
        });
        reached.unwrap_or_default()
    }

    /// Every output the scheduler sent, in order.
    pub(crate) fn outputs(&self) -> &[Output] {
        &self.record
    }

    /// Every event the scheduler sent, with its request, in the order it sent them.
    pub(crate) fn sent(&self) -> impl Iterator<Item = &(RequestId, Event)> {
        self.record.iter().flat_map(|output| match output {
            Output::Events(events) => events.as_slice(),
            _ => &[],
        })
    }

    /// The events the scheduler sent request `id`, in order.
    pub(crate) fn events(&self, id: RequestId) -> Vec<Event> {
        let of = |(to, event): &(RequestId, Event)| (*to == id).then(|| event.clone());
        self.sent().filter_map(of).collect()
    }

    /// The tokens the scheduler sent request `id` in each of its outputs that sent it any, in
    /// order: the units the engine writes to its daemon as one frame each.
    pub(crate) fn token_units(&self, id: RequestId) -> Vec<Vec<u32>> {
        self.record
            .iter()
            .filter_map(|output| match output {
                Output::Events(events) => Some(
                    events
                        .iter()
                        .filter_map(|(to, event)| match event {
                            Event::TextToken { id: token, .. } if *to == id => Some(*token),
                            _ => None,
                        })
                        .collect::<Vec<u32>>(),
                ),
                _ => None,
            })
            .filter(|tokens| !tokens.is_empty())
            .collect()
    }

    /// The tokens the scheduler sent request `id` (`Event::TextToken`), in order.
    pub(crate) fn tokens(&self, id: RequestId) -> Vec<u32> {
        let token = |event: Event| match event {
            Event::TextToken { id, .. } => Some(id),
            _ => None,
        };
        self.events(id).into_iter().filter_map(token).collect()
    }

    /// The event that ended request `id`'s last life: its last event when that is a `Finished`,
    /// a `Rejected` or a `Migratable`; `None` while it has not ended, a request resubmitted under
    /// its id after a `Migratable` included.
    pub(crate) fn terminal(&self, id: RequestId) -> Option<Event> {
        let last = self.events(id).pop()?;
        match last {
            Event::Finished { .. } | Event::Rejected { .. } | Event::Migratable { .. } => {
                Some(last)
            }
            _ => None,
        }
    }

    /// The error the scheduler stopped with (`Output::Failed`), as it reads.
    pub(crate) fn failure(&self) -> Option<String> {
        self.record.iter().find_map(|output| match output {
            Output::Failed(error) => Some(error.to_string()),
            _ => None,
        })
    }

    /// Every statistics report the scheduler sent (`Output::Stats`), in order.
    pub(crate) fn reports(&self) -> Vec<&SchedulerStats> {
        let reports = self.record.iter().filter_map(|output| match output {
            Output::Stats(stats) => Some(stats),
            _ => None,
        });
        reports.collect()
    }

    /// Takes steps, 100 ms apart, until the scheduler sent its next statistics report, which it
    /// sends once a second has passed since the last, and returns that report.
    ///
    /// # Panics
    ///
    /// When no report is sent within five seconds.
    pub(crate) fn next_report(&mut self) -> SchedulerStats {
        let sent = self.reports().len();
        let started = Instant::now();
        while self.reports().len() == sent {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "no report was sent"
            );
            std::thread::sleep(Duration::from_millis(100));
            self.step();
        }
        let reports = self.reports();
        reports[sent].clone()
    }

    /// The batches the scheduler passed to the executor, in order.
    pub(crate) fn batches(&self) -> Vec<ScheduleOutput> {
        self.fake.submitted()
    }

    /// The batches that carried a call of request `id`, in order.
    pub(crate) fn batches_of(&self, id: RequestId) -> Vec<ScheduleOutput> {
        let carries = |batch: &ScheduleOutput| batch.requests.contains(&id);
        self.batches().into_iter().filter(carries).collect()
    }

    /// The batches of `function` that carried a call of request `id`, in order.
    pub(crate) fn batches_of_function(&self, id: RequestId, function: &str) -> Vec<ScheduleOutput> {
        let batches = self.batches_of(id).into_iter();
        batches.filter(|batch| batch.function == function).collect()
    }

    /// The requests the buffer pool took, in order.
    pub(crate) fn taken(&self) -> Vec<runtime::Request> {
        let taken = self.pool.requests().iter();
        taken.map(|(_, _, request)| request.clone()).collect()
    }

    /// The completions the buffer pool wrote, each with the request it responds, in order.
    pub(crate) fn responses(&self) -> Vec<(runtime::Request, Completion)> {
        let requests: HashMap<u64, &runtime::Request> = self
            .pool
            .requests()
            .iter()
            .map(|(_, id, request)| (id.0, request))
            .collect();
        let responded = self.pool.completions().iter();
        responded
            .filter_map(|(_, id, completion)| {
                let request = requests.get(&id.0)?;
                Some(((*request).clone(), completion.clone()))
            })
            .collect()
    }

    /// The owner request `id` holds on `group`: the owner whose `Attached` named the slot of the
    /// request's last batch on the group. `None` before a batch of it ran there.
    pub(crate) fn owner(&self, id: RequestId, group: GroupId) -> Option<OwnerId> {
        let slot = self.batches_of(id).into_iter().rev().find_map(|batch| {
            let row = batch.requests.iter().position(|of| *of == id)?;
            (batch.group == group).then(|| {
                let token = batch.columns.rows.calls.get(row).map(|call| call.slot);
                token.or_else(|| batch.media.get(row).map(|media| media.slot))
            })?
        })?;
        self.fake
            .mapped()
            .into_iter()
            .rev()
            .find_map(|mapped| match mapped {
                (
                    of,
                    _,
                    _,
                    runtime::Request::Attach { owner, .. },
                    Completion::Attached { slot: at },
                ) if of == group && at == slot => Some(owner),
                _ => None,
            })
    }

    /// Sends `Message::Drain` for `MigrationCause::Drain`, as the engine drains its serving epoch
    /// to one of the same layout, with `deadline`, and returns the receiver of its reply.
    pub(crate) fn drain(&mut self, deadline: Instant) -> Receiver<()> {
        self.drain_to(deadline, false)
    }

    /// Sends `Message::Drain` for `MigrationCause::Drain` with `deadline`, as the engine drains
    /// its serving epoch to one of another layout when `shrink` (it gives its device memory
    /// back as its requests end), and returns the receiver of its reply.
    pub(crate) fn drain_to(&mut self, deadline: Instant, shrink: bool) -> Receiver<()> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        self.apply(Message::Drain(
            MigrationCause::Drain,
            Some(deadline),
            shrink,
            false,
            reply,
        ));
        replied
    }

    /// Sends `Message::Drain` for `MigrationCause::Drain`, as the engine drains its serving epoch
    /// to one that holds its pages in regions of its own: with `deadline`, giving the arenas'
    /// memory back, and lending the requests still running at the deadline for the deployment's
    /// lease ([`Deployment::lease`]). Returns the receiver of its reply.
    pub(crate) fn drain_lending(&mut self, deadline: Instant) -> Receiver<()> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        self.apply(Message::Drain(
            MigrationCause::Drain,
            Some(deadline),
            true,
            true,
            reply,
        ));
        replied
    }

    /// The keys of the `Commit`s of `owner` the buffer pool took, in order.
    pub(crate) fn committed(&self, owner: OwnerId) -> Vec<Key> {
        let commits = self
            .taken()
            .into_iter()
            .filter_map(|request| match request {
                runtime::Request::Commit { owner: of, key, .. } if of == owner => Some(key),
                _ => None,
            });
        commits.collect()
    }

    /// Whether request `id`'s life ended with `Finished` for `reason`.
    pub(crate) fn finished_with(&self, id: RequestId, reason: FinishReason) -> bool {
        matches!(self.terminal(id), Some(Event::Finished { reason: of, .. }) if of == reason)
    }

    /// Whether request `id` was rejected as invalid for a prompt no cache can hold, before any
    /// other event of its: it was never scheduled.
    pub(crate) fn rejected_for_capacity(&self, id: RequestId) -> bool {
        matches!(
            &self.events(id)[..],
            [Event::Rejected { kind: RejectionKind::Invalid, message }]
                if message == "request exceeds total KV capacity"
        )
    }

    /// The blocks the buffer pool holds for requests: slot rows and private blocks, in every
    /// region.
    pub(crate) fn held(&mut self) -> u32 {
        self.pool.held_blocks()
    }

    /// Attaches a temporary switch-time host region named `name` with `units` blocks to both the
    /// in-process buffer pool and the scheduler (`Message::AttachHost`), mirroring live
    /// switch-time host offload when steady-state `host_tier = false`.
    pub(crate) fn attach_switch_host(&mut self, name: &str, units: u32) -> u8 {
        let attach = storage::runtime::HostAttachment {
            region: Region {
                name: name.to_owned(),
                tier: Medium::Host,
                space: name.to_owned(),
                unit_bytes: KV_UNIT,
                part_bytes: KV_UNIT,
                reserved: 0,
                units,
                limit: units,
                segments: Vec::new(),
                memory: String::new(),
            },
            bindings: vec![(0, 1)],
            parts: vec![(GroupId(0), vec![(0, vec![("localhost".to_owned(), 0)])])],
        };
        let (number, _) = self
            .pool
            .attach_host(self.epoch, &attach)
            .expect("attach temporary switch host region");
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.apply(Message::AttachHost(vec![0], None, tx));
        rx.try_recv().expect("scheduler AttachHost replied");
        number
    }

    /// Detaches temporary switch-time host region `name` from the scheduler
    /// (`Message::DetachHost`, stepping the event-driven host-to-device reload state machine to
    /// completion) and from the in-process buffer pool (`detach_host`).
    pub(crate) fn detach_switch_host(&mut self, name: &str) -> bool {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.apply(Message::DetachHost(vec![0], tx));
        self.run_until(80, |_| !rx.is_empty());
        rx.try_recv().expect("scheduler DetachHost replied");
        let (retired, _) = self.pool.detach_host(self.epoch, name);
        retired
    }

    /// Authoritative unheld cached keys of `region` with pages reaching at or past `units`.
    pub(crate) fn tail_unheld_keys(&self, region: u8, units: u32) -> Vec<storage::Key> {
        self.pool
            .tail_unheld_keys(region, u64::from(units).saturating_mul(KV_UNIT))
    }
}

/// Whether the buffer pool responds to `request`: every request but a reply to what it asked
/// (`Answer`, `Moved`), which consumes its question or move and is responded to by nothing.
fn responded_to(request: &runtime::Request) -> bool {
    !matches!(
        request,
        runtime::Request::Reply { .. } | runtime::Request::Moved { .. }
    )
}

/// The span of request `id`'s row in token batch `batch`, in the batch's token columns: its
/// first token to its end. `None` when the batch carries no token row of it.
pub(crate) fn row_span(batch: &ScheduleOutput, id: RequestId) -> Option<Range<usize>> {
    let rows = &batch.columns.rows;
    let row = batch.requests.iter().position(|of| *of == id)?;
    let call = rows.calls.get(row)?;
    let offset = |at: u32| {
        let offset = rows.query_offsets.get(at as usize)?;
        usize::try_from(*offset).ok()
    };
    Some(offset(call.rows.start)?..offset(call.rows.end)?)
}

/// The cache positions request `id`'s row in token batch `batch` writes, `-1` where it writes
/// none; empty when the batch carries no token row of it.
pub(crate) fn row_positions(batch: &ScheduleOutput, id: RequestId) -> Vec<i32> {
    let positions = &batch.columns.rows.cache_positions;
    let span = row_span(batch, id).and_then(|span| positions.get(span));
    span.unwrap_or_default().to_vec()
}

/// The prompt of request `id` of `tokens` tokens: ids below the fake's sampled window, which no
/// other request's prompt of that length shares.
pub(crate) fn prompt(id: u64, tokens: u32) -> Vec<u32> {
    // Wrapping: a warm-up request's id lies at the top of the id space.
    (0..tokens)
        .map(|at| 10 + (id as u32).wrapping_mul(97).wrapping_add(at) % 900)
        .collect()
}

/// Token request `id` that may generate `max_tokens` tokens, whose prompt is request `of`'s
/// prompt of `prompt_tokens` tokens: it reads the blocks that request committed.
pub(crate) fn sharing(
    id: u64,
    of: u64,
    prompt_tokens: u32,
    max_tokens: usize,
) -> GenerationRequest {
    GenerationRequest {
        prompt_token_ids: prompt(of, prompt_tokens),
        ..token(id, prompt_tokens, max_tokens)
    }
}

/// Token request `id` of a prompt of `prompt_tokens` tokens ([`prompt`]) that may generate
/// `max_tokens` tokens, sampled greedily, with the default cache policy.
pub(crate) fn token(id: u64, prompt_tokens: u32, max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        trace: 0,
        request_id: RequestId(id),
        prompt_token_ids: prompt(id, prompt_tokens),
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: max_tokens,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    }
}

/// Chat request `id`: [`token`] with one image in the middle of its prompt, whose vision encoder
/// writes a block of `image_tokens` cache rows.
pub(crate) fn chat_image(
    id: u64,
    prompt_tokens: u32,
    image_tokens: u32,
    max_tokens: usize,
) -> GenerationRequest {
    let mut request = token(id, prompt_tokens, max_tokens);
    let mut digest = [0; 32];
    digest[..8].copy_from_slice(&id.to_le_bytes());
    request.multimodal_inputs.images = vec![ImageInput {
        digest,
        encoded: b"image".to_vec(),
        position: prompt_tokens / 2,
        num_positions: image_tokens,
        encoders: vec![ImageEncoderInput {
            encoder: ImageEncoder::Vision,
            num_cache_tokens: Some(image_tokens),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    }];
    request
}
