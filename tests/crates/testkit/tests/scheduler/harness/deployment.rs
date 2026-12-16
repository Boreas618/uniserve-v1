use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arc_swap::ArcSwap;
use crossbeam_channel::unbounded;
use engine::batch::{Capacity, Generations, ScheduleOutput, Shape, StepMode};
use engine::scheduler::{Clock, GraphLimits, ModelCheckpoint, Scheduler};
use engine::storage::pool::layout::align_of;
use hlse_core::contexts::ContextDecl;
use proto::config::{
    BlockConfig, KvCacheConfig, SchedulerConfig, Tuning, WorkerGroupConfig, WorkerGroupId,
    WorkerGroupRole, WorkerRank,
};
use storage::runtime::{self, Class, Context, GroupId, Medium, Region};
use testkit::{FakeExecutor, InProcessPool};

use super::fixtures::{
    MEDIA_FUNCTIONS, Rule, adaptive_model, group_id, index, limits, media_model, respond,
};
use super::{BLOCK, BOS, EOS, FEATURE_BYTES, Harness, KV_UNIT, LATENT_UNIT, builtins};

/// A deployment of one scheduler, stated in a few parameters; [`Deployment::build`] makes the
/// harness over it.
#[derive(Clone, Debug)]
pub(crate) struct Deployment {
    /// Per worker group, in session order from [`A`]: its role and the functions it serves.
    groups: Vec<(WorkerGroupRole, Vec<String>)>,
    /// The model's cache groups, class `c` being cache group `c`: kind and block size in tokens.
    cache: Vec<(ContextDecl, u32)>,
    /// The drafts a verification carries; 0 for a deployment that does not speculate.
    drafts: u32,
    /// The KV units of each group's arena.
    kv_units: u32,
    /// Optional immutable partner arena units (`[kv-g, kv-g-ro]`) for dual-arena `"always"` tests.
    dual_ro_units: Option<u32>,
    /// Whether each group's dual-arena writable half is the epoch's own region, named with the
    /// epoch ([`Deployment::private_writable`]), while its read-only half is shared by name.
    private_writable: bool,
    /// The units each group's KV region may grow to, when more than [`Deployment::kv_units`]: the
    /// region's limit, which the first session to name it opens it with.
    kv_limit: u32,
    /// How long a lend's KV is kept for its importer (`kv_cache_config.lease`); `None` for
    /// unbounded leases (`u64::MAX` in `BufferPool`).
    lease: Option<Duration>,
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
    /// Whether the session's Storage Server states a handoff transport
    /// (`storage_config.handoff_transports`); without one, no page crosses between regions.
    transports: bool,
    /// Whether the scheduler asks the suite's media model ([`MEDIA_ARCHITECTURE`]) what each
    /// request computes next, its groups serving that model's calls ([`Deployment::media`]).
    media: bool,
    /// Whether the scheduler asks the suite's adaptive variable-step token model
    /// (`TestkitAdaptiveToken`) what each request computes next.
    adaptive: bool,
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
    /// The devices every group's ranks address, when stated apart from the replica's name
    /// ([`Deployment::devices`]).
    devices: Option<&'static str>,
    /// The class encoding digest (`storage::runtime::Class::encoding`) stated for each cache class.
    encoding: [u8; 32],
    /// Periodic overwritten-context checkpoint interval (`None` defaults to `BLOCK`, matching
    /// `docs/configuration.md`'s default of matching `block_size`).
    checkpoint_interval: Option<u32>,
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
            cache: vec![(ContextDecl::append(), BLOCK)],
            drafts: 0,
            kv_units: 256,
            dual_ro_units: None,
            private_writable: false,
            kv_limit: 0,
            lease: Some(Duration::from_secs(30)),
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
            transports: true,
            media: false,
            adaptive: false,
            encoder_identity: String::new(),
            weights: "testkit-weights",
            numerics: None,
            replica: None,
            devices: None,
            encoding: [0; 32],
            checkpoint_interval: None,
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
            cache: vec![(ContextDecl::overwrite(), 1)],
            schedule: Some(crate::execution::schedule::ranked()),
            media: true,
            ..Self::tokens()
        }
    }

    /// A split-group media deployment where group `A` advertises only `encode` and group `B`
    /// advertises only `denoise` and `decode_video`: no single group covers a request's full call
    /// plan, so `Scheduler::media_plan` must refuse media arrivals cleanly.
    pub(crate) fn media_split() -> Self {
        Self {
            groups: vec![
                (WorkerGroupRole::Model, vec!["encode".to_owned()]),
                (
                    WorkerGroupRole::Model,
                    vec!["denoise".to_owned(), "decode_video".to_owned()],
                ),
            ],
            ..Self::media()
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
    pub(crate) fn cache(mut self, groups: &[(ContextDecl, u32)]) -> Self {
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

    /// A Storage Server that states no handoff transport (`storage_config.handoff_transports`
    /// empty): an import that must copy pages between regions has no way to.
    pub(crate) fn no_transports(mut self) -> Self {
        self.transports = false;
        self
    }

    /// Lends whose KV is kept for `lease` (`kv_cache_config.lease`).
    pub(crate) fn lease(mut self, lease: Duration) -> Self {
        self.lease = Some(lease);
        self
    }

    /// Lends with no configured lease timeout (`kv_cache_config.lease == None`), matching
    /// production `KvCacheConfig::default()` where lends persist until explicitly returned.
    pub(crate) fn no_lease(mut self) -> Self {
        self.lease = None;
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

    /// Names each group's dual-arena writable half after the epoch that opens it
    /// ([`Deployment::writable_name`]), so that the half is private to that epoch's session while
    /// the read-only half (`kv-g-ro`) stays shared by name, as the epochs of a same-layout update
    /// map them: the epoch that runs beside or succeeds another opens a writable half of its own.
    pub(crate) fn private_writable(mut self) -> Self {
        self.private_writable = true;
        self
    }

    /// The name of group `index`'s KV region in a session of epoch `epoch`: the group's KV arena,
    /// or with [`Deployment::private_writable`] its dual-arena writable half of that epoch.
    pub(crate) fn writable_name(&self, index: usize, epoch: u64) -> String {
        let name = self.region_name("kv", index);
        if self.private_writable {
            format!("{name}-e{epoch}")
        } else {
            name
        }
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

    /// Places every group's ranks on `devices`, whatever the replica's name: a replica whose
    /// regions are its own on the GPUs another replica addresses, as the target of an epoch
    /// update to another layout is, so that its pre-copy lists that replica's owners.
    pub(crate) fn devices(mut self, devices: &'static str) -> Self {
        self.devices = Some(devices);
        self
    }

    /// States `encoding` as each cache class's representation digest (`Class::encoding`).
    pub(crate) fn encoding(mut self, encoding: [u8; 32]) -> Self {
        self.encoding = encoding;
        self
    }

    /// Periodic overwritten-context checkpoint interval in token positions.
    pub(crate) fn checkpoint_interval(mut self, interval: u32) -> Self {
        self.checkpoint_interval = Some(interval.max(1));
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

    /// Opens the suite's variable-step token model (`TestkitAdaptiveToken`) for `Model::next`.
    pub(crate) fn adaptive_model(mut self) -> Self {
        self.adaptive = true;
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
    pub(super) fn open(self, mut pool: InProcessPool, epoch: u64) -> Harness {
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
        // An epoch's own writable halves, named after it; the read-only halves keep their names.
        for index in 0..self.groups.len() {
            let shared = self.region_name("kv", index);
            let own = self.writable_name(index, epoch);
            for region in &mut layout.regions {
                if region.name == shared {
                    region.name.clone_from(&own);
                    region.space.clone_from(&own);
                }
            }
        }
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
        let (mut opened, mut ends) = pool
            .open(&layout, vec![fake.clone()])
            .unwrap_or_else(|refusal| panic!("the buffer pool refuses the layout: {refusal}"));
        if !self.transports {
            opened.transports.clear();
        }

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
        if self.adaptive {
            scheduler
                .serve_model(adaptive_model())
                .unwrap_or_else(|refusal| {
                    panic!("the scheduler opens no adaptive model: {refusal}")
                });
        } else if self.media {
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
                .map(|index| (self.writable_name(index, epoch), self.kv_units))
                .collect(),
            ring_bytes: self.ring_bytes,
            parked: None,
            by_hand: HashSet::new(),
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
                    memory: match self.devices {
                        Some(devices) => format!("{devices}/{at}"),
                        None => self.region_name("gpu", at),
                    },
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
    fn class_of(&self, kind: impl Fn(&ContextDecl) -> bool) -> Option<u8> {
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
    /// opened over), as a generation of another `num_speculative_tokens` states them at its switch.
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
            starvation_timeout: Some(Duration::from_secs(30)),
            prefetch_timeout_base: Some(Duration::from_millis(500)),
            prefetch_timeout_per_ki_token: Some(Duration::from_millis(50)),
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
            copy_budget: None,
            report_period: Some(Duration::from_secs(1)),
            watchdog_timeout: Some(Duration::from_secs(30)),
            sanitizer: proto::config::SanitizerConfig::default(),
            nvtx_ranges: false,
            kernel_records: None,
            kv_events: Default::default(),
            // Each step takes the bound of its step values, so they state the deployment's.
            starvation_timeout: Some(Duration::from_secs(30)),
            prefetch_min_tokens: None,
            balance_abs_threshold: proto::config::DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: proto::config::DEFAULT_BALANCE_REL_THRESHOLD,
            schedule_fuel: proto::config::DEFAULT_SCHEDULE_FUEL,
            prefetch_timeout_base: Some(Duration::from_millis(500)),
            prefetch_timeout_per_ki_token: Some(Duration::from_millis(50)),
            lease: self.lease,
            boundary_interval: proto::config::DEFAULT_BOUNDARY_INTERVAL,
            checkpoint_interval: std::num::NonZeroU32::new(
                self.checkpoint_interval.unwrap_or(BLOCK),
            )
            .unwrap_or(proto::config::DEFAULT_CHECKPOINT_INTERVAL),
        }
    }
}
