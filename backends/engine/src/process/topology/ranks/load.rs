//! Rank loading, collective setup, and `ModelRunner` construction.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context as _, Result, bail};
use ops::Generation;
use ops::family::ExpertOrder;
use platform::{DeviceId, Stream};
use proto::config::EngineArgs;
use sha2::{Digest as _, Sha256};
use weights::WeightKey;

use super::memory::{Peaks, fewest_units};
use super::model::{Collective, Member, ModelRunner, graph_buckets_with_modules, members};
use super::text::{keys, profile};
use crate::batch::ScheduleOutput;
use crate::parallel::{HostGroup, Rendezvous};
use crate::runner::graphs::{Graphs, LoadPlan, Profiles};
use crate::runner::media::MediaRunner;
use crate::runner::step::plan::JoinHook;
use crate::runner::step::stage::ContentState;
use crate::runner::step::{self, StepConfig};
use crate::storage::client::StorageClient;
use crate::storage::graph_pool::GraphPool;
use crate::storage::pool::{CacheLayout, KvStorage};
use crate::storage::weights::WeightStore;
use crate::storage::weights::convert::Converter;
use crate::worker::Worker;
use weights::MetaWeights;

/// Cached immutable output of profiling one token-step serving/meta rank on the meta device.
///
/// Keyed by a SHA-256 digest of every input that determines bucket profiles, kernel keys, peak
/// region bytes, and deferred symmetric buffer specs (`engine_config`, mesh `Member`, `slots`,
/// `buckets`, `widest`, `CacheLayout`, `ExpertOrder`, `meta.open_keys()`, `has_symmetric`,
/// `has_content`, `inputs`). Symmetric reservations are stored as heap-independent
/// `(name, Reservation)` descriptors and rebound to the loading epoch's own `SymmetricHeap`.
#[derive(Clone)]
struct CachedRankProfile {
    profiles: Profiles,
    keys: BTreeSet<ops::LaunchRecord>,
    peaks: Peaks,
    has_content: bool,
    symmetric_specs: Vec<(String, platform::nccl::Reservation)>,
}

static RANK_PROFILE_CACHE: OnceLock<Mutex<HashMap<[u8; 32], CachedRankProfile>>> = OnceLock::new();

fn rank_profile_cache() -> &'static Mutex<HashMap<[u8; 32], CachedRankProfile>> {
    RANK_PROFILE_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn rank_profile_cache_key(
    model_runner: &ModelRunner,
    meta: &crate::package::PackageModel,
    layout: &CacheLayout,
    experts: &ExpertOrder,
    has_symmetric: bool,
    has_content: bool,
    inputs: u64,
) -> Option<[u8; 32]> {
    let config_json = serde_json::to_vec(&model_runner.launch.engine_config).ok()?;
    let mut hasher = Sha256::new();
    hasher.update((config_json.len() as u64).to_le_bytes());
    hasher.update(&config_json);
    hasher.update(format!("{:?}", model_runner.member).as_bytes());
    hasher.update(model_runner.slots.to_le_bytes());
    hasher.update(format!("{:?}", model_runner.buckets).as_bytes());
    hasher.update(format!("{:?}", model_runner.widest).as_bytes());
    hasher.update(format!("{layout:?}").as_bytes());
    hasher.update(format!("{experts:?}").as_bytes());
    hasher.update(
        model_runner
            .engine_config()
            .moe
            .redundant_experts
            .to_le_bytes(),
    );
    hasher.update(format!("{:?}", meta.open_keys()).as_bytes());
    hasher.update([u8::from(has_symmetric), u8::from(has_content)]);
    hasher.update(inputs.to_le_bytes());
    Some(hasher.finalize().into())
}

/// How the weight binding loads this rank's model again: the rank's model runner, pointed at the
/// target, along with its routed expert layers captured when the model opened.
pub(crate) struct RankModel {
    model_runner: ModelRunner,
    expert_layers: BTreeMap<String, u32>,
}

impl RankModel {
    pub(crate) fn new(model_runner: ModelRunner, expert_layers: BTreeMap<String, u32>) -> Self {
        Self {
            model_runner,
            expert_layers,
        }
    }
}

impl RankModel {
    /// The rank's model runner pointed at `target`'s checkpoint, drafts and deployment module.
    fn aimed(&self, target: &crate::process::topology::binding::Target) -> Result<ModelRunner> {
        self.model_runner.aimed(target)
    }
}

impl crate::process::topology::binding::ModelLoad for RankModel {
    fn load(
        &self,
        background: &Background,
        target: &crate::process::topology::binding::Target,
        weights: &dyn weights::RetainedWeights,
    ) -> std::result::Result<(), String> {
        self.model(background, target, weights).map(drop)
    }

    fn model(
        &self,
        background: &Background,
        target: &crate::process::topology::binding::Target,
        weights: &dyn weights::RetainedWeights,
    ) -> std::result::Result<crate::runner::model::Model, String> {
        let model_runner = self.aimed(target).map_err(|error| format!("{error:#}"))?;
        model_runner
            .load_text(background, weights, &target.experts)
            .map(crate::runner::model::Model::from_text)
            .map_err(|error| format!("{error:#}"))
    }

    fn expert_layers(&self) -> BTreeMap<String, u32> {
        self.expert_layers.clone()
    }
}

impl ModelRunner {
    /// The epoch `launch` builds, with this node's arguments resolved against it, reusing
    /// preloaded `(builtins, package)` Wasm modules when provided.
    pub(crate) fn of(
        launch: &EngineArgs,
        modules: Option<(&registry::Module, Option<&registry::Module>)>,
    ) -> Result<Self> {
        let build = &launch.engine_config;
        let member = Member::of(launch, build)?;
        if launch.devices.is_empty() {
            bail!(
                "rank {} of group {} was started with no device to serve",
                launch.rank,
                launch.group
            );
        }
        let mut devices = Vec::with_capacity(launch.devices.len());
        for ordinal in &launch.devices {
            let ordinal = i32::try_from(*ordinal).with_context(|| {
                format!("device ordinal {ordinal} is outside the driver's range")
            })?;
            devices.push(DeviceId(ordinal));
        }
        let opts = build.graph_options();
        // The runner modules plan both bucket sets: loaded once here when the caller holds none.
        let owned;
        let modules = match modules {
            Some(modules) => modules,
            None => {
                owned = super::model::runner_modules(&opts.builtins, opts.package.as_deref())?;
                (&owned.0, owned.1.as_ref())
            }
        };
        let drafts = build.speculative.num_speculative_tokens();
        let buckets = graph_buckets_with_modules(
            build,
            &build.cuda_graph,
            drafts,
            &opts.builtins,
            opts.package.as_deref(),
            Some(modules),
        )?;
        let widest = super::model::widest_buckets(
            build,
            &buckets,
            drafts,
            &opts.builtins,
            opts.package.as_deref(),
            Some(modules),
        )?;
        let rows_bound = u32::try_from(build.max_running_requests.get())
            .context("more request slots than the protocol addresses")?;
        Ok(Self {
            launch: Arc::new(launch.clone()),
            devices,
            slots: rows_bound,
            request_buffers: 0,
            buckets,
            widest,
            rank: launch.rank,
            group: launch.group.clone(),
            world_size: launch.world_size as usize,
            member,
            union: None,
            declared: None,
        })
    }

    /// One model runner per rank this process serves (one main process drives every device of its
    /// node, one worker each), in rank order, each numbered and placed as the deployment places it
    /// on this process's host: the members of its worker groups there ([`members`]).
    pub(crate) fn ranks(&self) -> Result<Vec<Self>> {
        let attention = self.attention_ranks()?;
        let device_count = u32::try_from(self.devices.len())
            .context("more local devices than the protocol addresses")?;
        // Dedicated expert ranks hold the experts between them, whatever the schedulers number.
        let expert_ranks = match attention {
            0 => self.member.expert_parallel,
            _ => device_count.checked_sub(attention).ok_or_else(|| {
                anyhow::anyhow!(
                    "this node serves {device_count} devices, fewer than the {attention} \
                     attention ranks preceding its dedicated experts"
                )
            })?,
        };
        let union_ranks = expert_ranks + attention;
        // This process's members of the deployment's worker groups, each on the device that
        // places it ([`members`]).
        let members = members(&self.launch)?;
        let count = members.len();
        // A model placed by blocks of its own: each member at its place in the blocks of its
        // group that hold it.
        let declared = self.declared_blocks()?;
        if !super::blocks::whole(&declared) {
            if union_ranks > 1 {
                bail!(
                    "a model placed by its blocks and an expert union of {union_ranks} ranks: \
                     a block's ranks exchange no experts"
                );
            }
            return self.block_members(declared, members);
        }
        self.check_text_groups(union_ranks)?;
        if union_ranks == 1 {
            return members
                .into_iter()
                .map(|(rank, _, _, device)| {
                    let mut rank_runner = self.placed(rank)?;
                    rank_runner.devices = vec![device];
                    Ok(rank_runner)
                })
                .collect();
        }
        if count != union_ranks as usize {
            bail!(
                "this node serves {count} devices and the deployment's experts are exchanged over \
                 {union_ranks} ranks: an expert union lives on one node's devices, one rank each"
            );
        }
        let groups = &self.engine_config().parallel.worker_groups;
        if attention > 0 {
            let leading_serving = members
                .iter()
                .take(attention as usize)
                .all(|&(_, group, _, _)| groups[group].role.serves_requests());
            let trailing_experts = members
                .iter()
                .skip(attention as usize)
                .all(|&(_, group, _, _)| !groups[group].role.serves_requests());
            if !leading_serving || !trailing_experts {
                bail!(
                    "a dedicated expert union must list its {attention} serving attention ranks \
                     before its {expert_ranks} `role = \"experts\"` ranks"
                );
            }
        }
        members
            .into_iter()
            .enumerate()
            .map(|(index, (rank, group, _, device))| {
                // Place serving ranks via `self.placed(rank)` so tensor-parallel serving groups
                // inside an expert union (e.g. TP > 1 attention ranks beside dedicated expert
                // workers) retain their exact tensor split, world size, and communicator position;
                // dedicated expert ranks hold no attention tensor group (`world_size = 1`).
                let mut rank_runner = if groups[group].role.serves_requests() {
                    self.placed(rank)?
                } else {
                    let mut expert = self.clone();
                    expert.rank = rank;
                    expert.world_size = 1;
                    expert.group.clone_from(&groups[group].id.0);
                    expert.member.tensor_parallel = 1;
                    expert.member.tensor_rank = 0;
                    expert.member.position = 0;
                    expert
                };
                rank_runner.devices = vec![device];
                rank_runner.member.union_rank = index as u32;
                rank_runner.member.attention_ranks = attention;
                rank_runner.member.expert_parallel = expert_ranks;
                rank_runner.member.expert_rank = (index as u32).saturating_sub(attention);
                rank_runner.union = Some(union_ranks);
                Ok(rank_runner)
            })
            .collect()
    }
}

use hlse_core::updater::FIRST_GENERATION;
use platform::{Background, Reclaim};

/// What the ranks of a start load onto.
#[derive(Clone, Copy)]
pub(crate) enum Backing<'a> {
    /// The node's Storage Server, whose claim the daemon responded: each rank publishes its weights
    /// there, divides its GPU's quota and creates its cache's segments, and its tensor group
    /// forms its communicator. `compiler` resolves the rank's profiled keys into its serving
    /// generation (staging on the host concurrently with weight derivation and loading on CUDA
    /// inside a measured window).
    Serving {
        storage: &'a crate::storage::client::StorageLaunch,
        compiler: Option<&'a crate::modules::kernels::Compiler>,
    },
    /// The engine's colocated sanitizer (`process::sanitizer`) over the node's Storage Server:
    /// each rank forms its communicators, profiles, resolves its kernels and opens its model as
    /// a serving rank does, but maps the weights the serving epoch retains on the same device
    /// read-only (`WeightStore::new_readonly`), holds no share of the GPU's quota and divides
    /// nothing: its cache is the `PoisonPool` units the replayed steps take. Each rank profiles
    /// its buckets as probe steps (`step::ModelRunner::shadow_forward`), whose logits projection
    /// the generation resolves too.
    Sanitizer {
        storage: &'a crate::storage::client::StorageLaunch,
        compiler: Option<&'a crate::modules::kernels::Compiler>,
        engine_id: u64,
        /// Makes room for a refused raise of a rank's storage in the serving epoch's own KV
        /// cache, for a session that verifies a generation of that epoch
        /// ([`crate::storage::client::RoomMaker`]).
        room: Option<&'a crate::storage::client::RoomMaker>,
    },
    /// Nothing outside this process: each rank's model is loaded from the shard headers alone
    /// ([`weights::MetaWeights`]), its runner and owners hold no device, its tensor group
    /// states its split with no communicator, and it serves generation [`FIRST_GENERATION`] of
    /// no kernel.
    Meta {
        /// The multiprocessors of the device a rank stands in for, which a member of an expert
        /// union shapes its exchange for and the exchange's key states: the driver's count of
        /// this host's device (`platform::DeviceId::multiprocessors`) for a start whose keys are
        /// those a serving start of the launch resolves, a stated count for a start of devices
        /// the host does not hold. It is asked only of a rank of an expert union.
        multiprocessors: fn(DeviceId) -> platform::Result<u32>,
    },
}

impl Backing<'_> {
    /// The multiprocessors of `device`, which a member of an expert union shapes its exchange
    /// for: the device's own count on a start that holds it, what a meta start states of the
    /// device the rank stands in for.
    ///
    /// # Errors
    ///
    /// The driver's or the statement's failure to state the count.
    fn multiprocessors(&self, device: DeviceId) -> Result<u32> {
        let count = match self {
            Self::Serving { .. } | Self::Sanitizer { .. } => device.multiprocessors(),
            Self::Meta { multiprocessors } => multiprocessors(device),
        };
        count.with_context(|| {
            format!(
                "reading the multiprocessors of device {}, which its expert exchange is compiled \
                 for",
                device.0
            )
        })
    }
}

/// The workers of the members of the node's expert union, in member order, once they are
/// spawned.
pub(super) type Members = Arc<OnceLock<Vec<Weak<Worker>>>>;

/// One rank of this process: loaded to its division by [`load_ranks`], then opened over the
/// session's memory by [`super::open::open_ranks`], which is what its worker is spawned over.
pub(crate) struct LoadedRank {
    /// The rank's own model runner, whose one device is the rank's.
    pub(crate) model_runner: ModelRunner,
    /// The rank's Storage Server client, whose scope is the rank's; a meta start has none.
    pub(crate) client: Option<Arc<StorageClient>>,
    /// The store the rank's weights are retained in, which a second load publishes beside;
    /// `None` for a meta start.
    pub(crate) store: Option<Arc<WeightStore>>,
    /// The weights its load reached, in order, each with whether the model writes it after the
    /// load: what an expert redistribution pairs against. Empty for a meta start.
    pub(crate) weights: Vec<(WeightKey, bool)>,
    /// The device's graph pool, which the runners' graphs address, once the rank is
    /// opened; `None` for a meta start.
    pub(crate) pool: Option<Arc<Mutex<GraphPool>>>,
    /// The streams the rank's runners compute on, named `device` as the always-on counters
    /// record their device time (`crate::profiling::counters::Counters::start`); empty for a
    /// meta start. The copy streams are timed by events instead (`crate::profiling::copies`).
    pub(crate) streams: Vec<(&'static str, Stream)>,
    /// Every kernel the rank's profile run launches, which its generation resolves: the record a
    /// start resolves from and the meta start's statement of what the rank launches.
    pub(crate) keys: BTreeSet<ops::LaunchRecord>,
    /// The generation the rank serves.
    pub(crate) kernels: Arc<Generation>,
    /// RAII guard keeping this rank's device private-VMM budget callback and exclusive
    /// measurement window hook registered while the rank lives; `None` for a meta start or a
    /// secondary rank sharing an already-registered device.
    pub(crate) private: Option<Arc<crate::storage::client::AccountingGuard>>,
    /// Primary CUDA context retained during Step 1 when startup preload deferred on OOM; kept
    /// alive through `open_ranks` until streams and pools take over retention.
    pub(crate) _context: Option<platform::PrimaryContext>,
    /// What the rank computes with.
    pub(crate) loaded: Loaded,
    /// Shared cluster-wide GPU collective lease holder for an in-process expert union (stored once
    /// on the union's first rank during `open_ranks_with` so `spawn_workers` passes it to `Route`).
    pub(crate) union_lease:
        Option<Arc<crate::process::control::collective_lease::CollectiveLeaseHolder>>,
}

impl LoadedRank {
    /// Records in this sanitizer rank's profiles the exact activation peak of each of its replay
    /// buckets, the temporary workspaces its native kernels' plan entries state included (such
    /// as trtllm multi-CTA attention scratch), by walking the buckets under a workspace-sizing
    /// context that allocates no device memory and launches no kernel
    /// ([`size_sanitizer_workspaces`]). `open_sanitizer_ranks` sizes the rank's replay
    /// activation region from these peaks, so the walk must have run by then.
    ///
    /// The plan entries are the modules' own, so the rank's `kernels` must hold their modules:
    /// [`load_ranks`] calls this for a rank whose kernels it resolved, and a caller that loads
    /// the modules itself calls it once it has bound them. A rank that computes no token step
    /// has no replay bucket to size.
    ///
    /// # Errors
    ///
    /// A rank of no device, or what a bucket's sizing walk fails with.
    pub(crate) fn size_replay_workspaces(&mut self, background: &Background) -> Result<()> {
        let device = self
            .model_runner
            .device()
            .context("a sanitizer rank serves no device")?;
        let Loaded::Text(text) = &mut self.loaded;
        if !super::model::computes_tokens(text.model.as_ref()) {
            return Ok(());
        }

        let inputs = step::ModelRunner::input_bytes(&text.config, text.model.as_ref())?;
        let partitionings = self.model_runner.partitionings(&text.block_axes);
        let experts_group = ModelRunner::union_experts_group(&text.block_axes);
        let (reached, state) = size_sanitizer_workspaces(
            background,
            &self.model_runner,
            (&text.model, &text.config, &text.cache),
            (device, &self.kernels),
            ((text.group.as_ref(), experts_group.as_ref()), &text.union),
            (text.has_content, &partitionings, inputs),
        )?;
        text.profiles.plan_peaks(&reached, state);
        text.peaks.graph = text.profiles.region_bytes(inputs);
        Ok(())
    }
}

impl Drop for LoadedRank {
    fn drop(&mut self) {
        let Loaded::Text(text) = &mut self.loaded;
        // Release unopened/unspawned runners, planning regions, pools, and streams first so any
        // `Arc<ops::Group>` clones owned solely by this failed startup drop before we check
        // exclusive ownership.
        drop(text.runner.take());
        drop(text.media.take());
        drop(text.planning.take());
        drop(text.media_planned.take());
        drop(self.pool.take());
        self.streams.clear();

        let group = text.group.take();
        let block_axes: Vec<Arc<ops::Group>> = text
            .block_axes
            .drain(..)
            .map(|(_, _, group)| group)
            .collect();
        let owned = unshared_groups(group, block_axes);

        // Release weights and retained primary context before dropping `private`
        // (`AccountingGuard`) so weight/communicator releases settle while this slot's
        // accounting hook is still live, and detach `private` before `client` disconnects.
        let store = self.store.take();
        let context = self._context.take();
        let private = self.private.take();
        if owned.is_empty() {
            drop((store, context, private));
            return;
        }
        // A startup that failed before a worker took its communicators aborts them: an abort
        // releases device storage, which only a thread with a capability may do, so the release
        // thread does it, and drops what must follow it in the same order.
        let client = self.client.take();
        platform::reclaim::defer(move |background| {
            abort_groups(background, owned);
            drop((store, context, private, client));
            Ok(())
        });
    }
}

/// Every `ops::Group` in `group` and `block_axes` whose sole remaining owner is the caller
/// (meaning startup failed or cancelled before a worker thread took ownership).
///
/// On the normal success path, spawned workers already hold their own `Arc<ops::Group>` references
/// so `Arc::try_unwrap` fails and none is returned.
fn unshared_groups(
    group: Option<Arc<ops::Group>>,
    block_axes: Vec<Arc<ops::Group>>,
) -> Vec<ops::Group> {
    group
        .into_iter()
        .chain(block_axes)
        .filter_map(|group| Arc::try_unwrap(group).ok())
        .collect()
}

/// Aborts `owned`, the communicators of a startup that failed before a worker took them, on the
/// release thread ([`platform::reclaim::defer`]): every release queued before ran already, and
/// what an abort defers runs inline inside it without re-entering `reclaim::flush` or
/// `MeasuredWindow`.
fn abort_groups(reclaim: &Reclaim, owned: Vec<ops::Group>) {
    for group in owned {
        if let Err(error) = group.abort_deferred(reclaim) {
            tracing::warn!(
                %error,
                "aborting an unspawned rank's communicator during startup unwind failed"
            );
        }
    }
}

/// RAII unwind guard for a rank's [`AccountingGuard`](crate::storage::client::AccountingGuard)
/// during [`load_rank`] until ownership transfers into [`LoadedRank`].
///
/// Registers the guard with the enclosing [`EpochContext`](crate::process::control::host::EpochContext)
/// accounting scope when one is active (both serving epochs and isolated sanitizer workers), so
/// the owning scope retires every rank's guard together after all ranks unwind. Outside any
/// accounting scope (e.g. direct standalone callers), dropping this guard on an early `?` return
/// retires the registration synchronously with `background` after `RankGroupsGuard` and any
/// retained primary context have unwound.
struct RankAccountingGuard<'a> {
    background: &'a Background,
    guard: Option<Arc<crate::storage::client::AccountingGuard>>,
    kept_by_scope: bool,
}

impl<'a> RankAccountingGuard<'a> {
    fn none(background: &'a Background) -> Self {
        Self {
            background,
            guard: None,
            kept_by_scope: false,
        }
    }

    fn register(
        background: &'a Background,
        guard: Option<Arc<crate::storage::client::AccountingGuard>>,
    ) -> Self {
        let kept_by_scope = guard
            .as_ref()
            .is_some_and(crate::process::control::host::EpochContext::keep_accounting);
        Self {
            background,
            guard,
            kept_by_scope,
        }
    }

    fn take(&mut self) -> Option<Arc<crate::storage::client::AccountingGuard>> {
        self.guard.take()
    }
}

impl Drop for RankAccountingGuard<'_> {
    fn drop(&mut self) {
        if !self.kept_by_scope
            && let Some(guard) = self.guard.take()
        {
            guard.retire(self.background);
        }
    }
}

/// Step 1 outputs for [`load_rank`], ordered so unwinding on a peer failure drops any retained
/// CUDA primary context before retiring the accounting guard and disconnecting `client`.
struct Step1State<'a> {
    context: Option<platform::PrimaryContext>,
    private: RankAccountingGuard<'a>,
    client: Option<Arc<StorageClient>>,
    replaces_local: bool,
}

/// Per-block axis communicators formed for a rank placed by blocks.
type BlockAxes = Vec<(String, hlse::mesh::Axis, Arc<ops::Group>)>;

/// RAII unwind guard holding a rank's freshly created communicators during [`load_rank`] until
/// ownership transfers into [`LoadedRank`].
///
/// Declared after `client` and `private` (`AccountingGuard`) so any early `?` return inside
/// `load_rank` drops later locals (runners, partitionings, weights), aborts every communicator via
/// `ncclCommAbort` while `AccountingGuard` is still live, and settles `StorageTag::Process`
/// down before the slot retires.
struct RankGroupsGuard {
    group: Option<Arc<ops::Group>>,
    block_axes: BlockAxes,
}

impl RankGroupsGuard {
    fn new() -> Self {
        Self {
            group: None,
            block_axes: Vec::new(),
        }
    }

    fn take(mut self) -> (Option<Arc<ops::Group>>, BlockAxes) {
        (self.group.take(), std::mem::take(&mut self.block_axes))
    }
}

impl Drop for RankGroupsGuard {
    fn drop(&mut self) {
        let group = self.group.take();
        let block_axes: Vec<Arc<ops::Group>> = self
            .block_axes
            .drain(..)
            .map(|(_, _, group)| group)
            .collect();
        let owned = unshared_groups(group, block_axes);
        if !owned.is_empty() {
            // An abort releases device storage, which only a thread with a capability may do.
            platform::reclaim::defer(move |background| {
                abort_groups(background, owned);
                Ok(())
            });
        }
    }
}

/// What a rank computes with.
pub(crate) enum Loaded {
    /// A rank's unified step runner over its cache.
    Text(Box<TextRank>),
}

/// A rank of a text deployment as its start holds it.
pub(crate) struct TextRank {
    /// The rank's partition of the model.
    pub(crate) model: Arc<crate::package::PackageModel>,
    /// The units of the rank's cache, the padding unit included: the division's count, which every
    /// rank of its host group agreed, in whole segments, numbering the region as if the epoch
    /// served the GPU alone; from the rank's opening on, the region's numbering as the session
    /// holds it, which an earlier epoch of the layout may have stated ([`super::open::open_ranks`]).
    pub(crate) units: u32,
    /// The bytes of one unit of the rank's arena, one rank's part of a unit of its region: the
    /// device's segment ([`super::ModelRunner::segment_granularity`]), or
    /// [`META_UNIT`] on the meta device.
    pub(crate) unit: u64,
    /// The units of `units` the rank's start creates segments for before its warm-up, which
    /// every rank of its host group agreed: the whole segments from the first that the GPU's
    /// quota held free at the division, beside the process measured before the warm-up. Once the
    /// rank is warm it gives back those its quota no longer holds beside its warm process; the
    /// rest of the numbering is created by a grow as an epoch the rank's succeeds gives its
    /// memory back.
    pub(crate) first: u32,
    /// Whether the rank replaces another process of its scope and epoch, as a lost rank's
    /// relaunch does, which every rank of its host group agreed: the GPU's quota held that
    /// process's reservations when the rank divided it (`memory::replaces`). Its start maps the
    /// segments its regions' tables state, the memory its predecessor left, and creates none past
    /// them, so it needs no storage its epoch does not hold already; once warm, it creates what
    /// its quota holds past them beside its warm process ([`open_ranks`]).
    pub(crate) replaces: bool,
    /// What the profile run states of the rank's runner, which its pools are sized by.
    pub(crate) peaks: Peaks,
    /// Whether this rank encodes content-keyed inputs (`ModelRunner::encodes_images`).
    pub(crate) has_content: bool,
    /// What the rank's one profile pass found of each bucket of its runner, which the serving
    /// runner takes at the rank's opening instead of profiling again ([`open_ranks`]); on a
    /// served rank of token steps, with its captured buckets' peaks the planning pass's.
    pub(crate) profiles: Profiles,
    /// What the load planning pass of a served rank of token steps did on its device
    /// ([`plan_load`]), which its serving runner's graphs hold from the rank's opening so its
    /// warm-up captures without planning; `None` for any other rank.
    pub(crate) planning: Option<LoadPlan>,
    /// What a served media rank's load planning pass found (`MediaRunner::plan_load`), which its
    /// media runner holds from the rank's opening so its warm-up captures without an eager
    /// forward and leaves uncapturable buckets eager; `None` for any other rank.
    pub(crate) media_planned: Option<crate::runner::media::MediaPlan>,
    /// The communicator of the rank's worker group, over the group's one parallel axis (its
    /// tensor, pipeline or sequence ranks); `None` for a group of one and on the meta device.
    pub(crate) group: Option<Arc<ops::Group>>,
    /// For a model placed by its blocks, the communicator of each block holding the rank along
    /// each axis that divides it, by block and axis (`ModelRunner::block_collectives`): what a
    /// forward of one of the block's functions runs its collectives along. Empty for a whole
    /// model and on the meta device.
    pub(crate) block_axes: Vec<(String, hlse::mesh::Axis, Arc<ops::Group>)>,
    /// The config of the rank's runner: the profiled runner's until the rank is opened, the
    /// serving runner's after.
    pub(crate) config: StepConfig,
    /// The rank's cache, its recurrent state's blocks included, which its runner reads and the
    /// weight binding operates: the profile run's owner, which holds no device, until the rank is
    /// opened over the session's memory.
    pub(crate) cache: Arc<Mutex<KvStorage>>,
    /// The rank's serving runner, from its opening until its worker takes it ([`spawn`]).
    pub(crate) runner: Option<step::ModelRunner>,
    /// The rank's media runner in place of [`Self::runner`], for a model of no token step
    /// (`super::media`), from its opening until its worker takes it.
    pub(crate) media: Option<MediaRunner>,
    /// The node's expert union this rank is a member of: the union's host group, the members'
    /// workers once [`spawn`] set them, the rank's place among them, and the multiprocessors of
    /// the rank's device its exchange is compiled for, as its start's backing stated them
    /// ([`Backing`]); `None` outside a union.
    pub(crate) union: Option<UnionMember>,
}

/// A rank's membership of its node's expert union: the union's host group, the members'
/// workers, the rank's place among them and the multiprocessors its exchange is compiled for.
pub(crate) type UnionMember = (Arc<HostGroup>, Members, usize, u32);

impl LoadedRank {
    /// What the weight binding holds of this rank once `worker` serves it
    /// ([`crate::process::topology::binding::Rank`]): the owners of its device's storage, a stream of the
    /// device for the weight binding's own operations, and how it loads its model again; `None`
    /// for a rank of a meta start, which holds no device.
    ///
    /// # Errors
    ///
    /// When the device gives no stream.
    pub(crate) fn data_rank(
        &self,
        worker: &Arc<Worker>,
    ) -> Result<Option<crate::process::topology::binding::Rank>> {
        let (Some(client), Some(store), Some(pool)) = (&self.client, &self.store, &self.pool)
        else {
            return Ok(None);
        };
        let device = self.device()?;
        let (cache, expert_layers) = match &self.loaded {
            Loaded::Text(text) => (Some(Arc::clone(&text.cache)), text.model.expert_layers()),
        };

        let (_, fraction) = self.model_runner.fractions()?;
        let host = super::open::rank_host(self)?;
        Ok(Some(crate::process::topology::binding::Rank {
            rank: self.model_runner.rank(),
            host,
            worker: Arc::downgrade(worker),
            device,
            fraction,
            client: Arc::clone(client),
            weights: Arc::clone(store),
            cache,
            graphs: Arc::clone(pool),
            stream: Stream::with_least_priority(device)
                .with_context(|| format!("creating device {}'s stream", device.0))?,
            _private: self.private.clone(),
            model: Arc::new(RankModel::new(self.model_runner.clone(), expert_layers)),
            serving: self.weights.clone(),
            encodes: self.encodes(),
        }))
    }

    /// Whether the rank computes encoder outputs: it serves an image or content encoding whose
    /// outputs the encoder identity of its group keys (`Capacity::encoder_identity`).
    pub(crate) fn encodes(&self) -> bool {
        let Loaded::Text(text) = &self.loaded;
        // A media rank's host-mode buckets are its calls, which write no encoder output.
        let tokens = super::model::computes_tokens(text.model.as_ref());
        text.has_content
            || (tokens
                && text
                    .config
                    .buckets
                    .iter()
                    .any(|bucket| bucket.mode.is_host()))
    }

    /// The rank's one device.
    pub(crate) fn device(&self) -> Result<DeviceId> {
        self.model_runner
            .device()
            .context("this rank serves no device")
    }

    /// The rank's loaded state.
    pub(crate) fn text(&self) -> Result<&TextRank> {
        let Loaded::Text(text) = &self.loaded;
        Ok(text.as_ref())
    }
}

/// Where the ranks of a process's worker group form their host group.
pub(crate) enum Meeting {
    /// This process holds every rank: they are connected within the process.
    Local,
    /// The group has ranks on other hosts: its members meet at the rendezvous, which the process
    /// that holds rank 0 serves on the socket its daemon reserved.
    World(Rendezvous),
}

/// Loads every rank of this process to its division, each on a thread of its own, onto
/// `backing` (steps 1-15).
///
/// The ranks agree their cache's units and exchange their communicators' ids over one host group,
/// whose collectives every member must reach, so they run side by side rather than one after
/// another; the weights of four ranks then also load at once. The group is formed within the
/// process when this process holds all its members, and at the group's rendezvous
/// ([`Meeting::World`]) when other hosts hold some, each rank a member under its rank number in the
/// deployment (a media process's ranks need not be consecutive: a host may hold ranks of several
/// groups). The members of an expert union, which lives on one node's devices, form a host group of
/// their own within the process for the union's own collectives.
///
/// # Errors
///
/// The first rank's failure, or a meeting the process's ranks do not fit.
/// One-shot barrier callback fired by the last local rank that completes `store.finish()` on a
/// token-computing deployment, before `plan_load` begins.
struct WeightsLoadedHook {
    remaining: AtomicUsize,
    all_compute_tokens: AtomicBool,
    callback: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl WeightsLoadedHook {
    fn new(count: usize, callback: Box<dyn FnOnce() + Send>) -> Arc<Self> {
        Arc::new(Self {
            remaining: AtomicUsize::new(count),
            all_compute_tokens: AtomicBool::new(true),
            callback: Mutex::new(Some(callback)),
        })
    }

    fn arrive(&self, computes_tokens: bool) {
        if !computes_tokens {
            self.all_compute_tokens.store(false, Ordering::Release);
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1
            && self.all_compute_tokens.load(Ordering::Acquire)
            && let Some(callback) = service::lock(&self.callback).take()
        {
            callback();
        }
    }
}

pub(crate) fn load_ranks(
    background: &Background,
    model_runners: Vec<ModelRunner>,
    backing: Backing<'_>,
    launch: &EngineArgs,
    meeting: Meeting,
) -> Result<Vec<LoadedRank>> {
    load_ranks_with_hook(background, model_runners, backing, launch, meeting, None)
}

/// [`load_ranks`] with an optional one-shot `on_weights_loaded` hook invoked once every local
/// rank has finished `store.finish()` (all target epoch weights published on Storage Server) and
/// before `plan_load` begins, allowing single-host epoch updates to overlap on-demand sanitizer
/// verification with `plan_load + open_ranks + warm_up`.
pub(crate) fn load_ranks_with_hook(
    background: &Background,
    model_runners: Vec<ModelRunner>,
    backing: Backing<'_>,
    launch: &EngineArgs,
    meeting: Meeting,
    on_weights_loaded: Option<Box<dyn FnOnce() + Send>>,
) -> Result<Vec<LoadedRank>> {
    let count = model_runners.len();
    let weights_loaded = on_weights_loaded
        .filter(|_| count > 0)
        .map(|callback| WeightsLoadedHook::new(count, callback));
    // Each rank's member of the host group: by its index in this process when the process holds
    // every member, and by its rank number in the deployment when other hosts hold some.
    let mut hosts: Vec<Option<HostGroup>> = match meeting {
        Meeting::Local => HostGroup::local(count)
            .context("connecting this process's ranks")?
            .into_iter()
            .map(Some)
            .collect(),
        Meeting::World(rendezvous) => {
            let members = launch.world_size as usize;
            let held: Vec<usize> = model_runners
                .iter()
                .map(|model_runner| model_runner.rank() as usize)
                .collect();
            HostGroup::world(rendezvous, &held, members)
                .context("joining the deployment's ranks at their rendezvous")?
                .into_iter()
                .map(Some)
                .collect()
        }
    };
    // The expert union's members, by their place in the union: every member is a rank of this
    // process.
    let mut unions: Vec<Option<HostGroup>> =
        match model_runners.first().and_then(ModelRunner::union) {
            Some((members, _)) => HostGroup::local(members as usize)
                .context("connecting this node's expert union")?
                .into_iter()
                .map(Some)
                .collect(),
            None => Vec::new(),
        };
    // One join target list for the union, which `spawn` fills with its members' workers.
    let targets: Members = Arc::default();
    // The meeting of each collective group's ranks in this process (`ops::collective`).
    let meetings = meetings(&model_runners)?;
    // When all local ranks belong to one symmetric tensor-parallel text group (no pipeline split,
    // no sequence split and no expert union), every rank has identical model, cache layout,
    // buckets, and kernel keys. Profile once on rank 0 with bounded parallelism instead of
    // duplicating 4x identical profile passes across all ranks. A member of a sequence split
    // computes the rows its place gives it and launches by them, so its launch tables are its
    // own: a capture of it checks against its own profile pass (`Graphs::capture`). A model
    // placed by its blocks profiles the functions of the blocks a rank holds, so ranks that hold
    // other blocks (a text encoder's rank beside a denoiser's) profile their own.
    let symmetric_tp = is_symmetric_tp(model_runners.iter());
    let shared_profile = symmetric_tp.then(|| Arc::new(ProfileShare::new()));

    // Each rank's profile pass runs over instances of its runner, the process's host threads
    // shared among its ranks when profiling independently, or bounded on rank 0 when shared.
    // A shadow rank profiles its few probe buckets alone.
    // When loading a co-resident epoch beside live serving (`background.yields_to_online()`),
    // never fan out helper threads onto the serving process's CPUs: profile on the single
    // low-priority background rank-load thread instead (and reuse the immutable profile cache when
    // the exact model/mesh/bucket configuration was already profiled in this process).
    let live_serving = background.yields_to_online();
    let profilers = match (model_runners.first(), backing) {
        (_, Backing::Sanitizer { .. }) | (None, _) => 1,
        _ if live_serving => 1,
        (Some(first), _) if symmetric_tp => first.host_threads()?.get().max(1),
        (Some(first), _) => (first.host_threads()?.get() / count.max(1)).max(1),
    };

    // The ranks derive their weights from one copy manifest of the host, which they meet to
    // compute ([`crate::storage::derive::host`]).
    let mut host_shares = crate::storage::derive::host::HostPlan::shares(count).into_iter();

    let ranks = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(count);
        for (index, (model_runner, meets)) in model_runners.into_iter().zip(meetings).enumerate() {
            let host = hosts[index]
                .take()
                .context("a rank of this process has no member of the host group")?;
            let union = match model_runner.union() {
                Some((_, place)) => {
                    let group = unions
                        .get_mut(place as usize)
                        .and_then(Option::take)
                        .with_context(|| {
                            format!(
                                "two ranks of this process are place {place} of its expert union"
                            )
                        })?;
                    Some((group, Arc::clone(&targets)))
                }
                None => None,
            };
            let profile_role = match &shared_profile {
                Some(share) if index == 0 => ProfileRole::Lead(Arc::clone(share)),
                Some(share) => ProfileRole::Follower(Arc::clone(share)),
                None => ProfileRole::Solo,
            };
            let host_share = host_shares
                .next()
                .context("a rank of this process has no share of the host's manifest")?;
            let weights_loaded = weights_loaded.clone();
            let rank = model_runner.rank();
            let slot_ctx = crate::process::control::host::EpochContext::current();
            let handle = background
                .spawn_scoped(
                    std::thread::Builder::new().name(format!("rank-load-{index}")),
                    scope,
                    move |background| {
                        if live_serving {
                            builder::child::lower_thread_priority();
                        }
                        let _ctx = slot_ctx.enter();
                        load_rank(
                            background,
                            model_runner,
                            Memberships { host, union, meets },
                            (backing, profilers, profile_role),
                            (index, host_share),
                            weights_loaded,
                        )
                    },
                )
                .context("starting a rank's load")?;
            handles.push((rank, handle));
        }
        // Every rank's load is joined before any failure is reported: a rank that fails ends its
        // part of the meetings the ranks share (the host's copy manifest, the division's room),
        // and the ranks waiting there then fail with that consequence, so the first rank in
        // order need not hold the cause. The error names every rank that failed, each with its
        // own cause.
        let mut ranks = Vec::with_capacity(handles.len());
        let mut failures = Vec::new();
        for (rank, handle) in handles {
            match handle.join() {
                Ok(Ok(loaded)) => ranks.push(loaded),
                Ok(Err(error)) => failures.push((rank, format!("{error:#}"))),
                Err(_) => failures.push((rank, "its load panicked".to_owned())),
            }
        }
        if let Some(summary) = super::summarize_rank_failures("the ranks' loads failed", &failures)
        {
            // Drop every succeeded rank (aborting its unspawned communicators via
            // `LoadedRank::drop`) and flush cross-rank deferred symmetric teardowns before failing.
            drop(ranks);
            let _ = platform::reclaim::flush(background);
            anyhow::bail!("{summary}");
        }
        Ok(ranks)
    })?;

    // When the host runtime opened with deferred context retention (after startup OOM), ensure
    // every managed device's context is recorded and symmetric local P2P access is enabled once
    // rank loading has reclaimed room and retained primary contexts.
    if let Some(runtime) = ranks
        .iter()
        .find_map(|rank| rank.client.as_deref().and_then(StorageClient::runtime))
    {
        runtime
            .ensure_peer_access()
            .context("enabling local peer-to-peer access across runtime devices")?;
    }

    Ok(ranks)
}

/// Whether `runners` are two or more local ranks of one symmetric tensor-parallel group (no
/// pipeline split, no sequence split, no expert union, identical placed blocks, slots, and expert
/// order): every rank then runs identical forwards and launches identical kernels, so rank 0 can
/// profile once and share its result with peer ranks.
pub(crate) fn is_symmetric_tp<'a>(mut runners: impl Iterator<Item = &'a ModelRunner>) -> bool {
    let Some(first) = runners.next() else {
        return false;
    };
    let single_symmetric = |r: &ModelRunner| {
        r.union().is_none()
            && r.placed_blocks().keys().eq(first.placed_blocks().keys())
            && r.pipeline_stages() == 1
            && !r.sequence_parallel()
            && r.group() == first.group()
            && r.world_size() == first.world_size()
            && r.slots() == first.slots()
            && r.experts() == first.experts()
    };
    if !single_symmetric(first) {
        return false;
    }
    let mut others = 0_usize;
    for r in runners {
        if !single_symmetric(r) {
            return false;
        }
        others += 1;
    }
    others > 0
}

/// Profile output published by rank 0 of a symmetric local tensor-parallel group and adopted by
/// its peer ranks to avoid duplicating identical meta-profile work across every GPU.
#[derive(Clone)]
struct SharedProfile {
    /// Whether the lead's group has symmetric buffers: a peer adopts a profile whose forwards
    /// chose their collectives' kernels as its own would.
    symmetric: bool,
    /// Deduplicated declared symmetric buffer demand bytes per communicator `team_id` so peer
    /// ranks on the same host materialize pending multi-host fabric arenas with identical budgets.
    symmetric_demands: std::collections::BTreeMap<usize, usize>,
    /// Signaled by rank 0 strictly after `ops::collective::commit_symmetric` completes on this
    /// host so follower ranks never sample `layout_digest()` while rank 0 is still carving.
    commit_ready: Arc<ProfileShare<()>>,
    profiles: Profiles,
    keys: BTreeSet<ops::LaunchRecord>,
    peaks: Peaks,
    has_content: bool,
}

/// Synchronizes a single shared profile pass from rank 0 to peer ranks in a symmetric local TP
/// group.
pub(crate) struct ProfileShare<T> {
    state: Mutex<Option<std::result::Result<T, String>>>,
    ready: std::sync::Condvar,
}

impl<T: Clone> ProfileShare<T> {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(None),
            ready: std::sync::Condvar::new(),
        }
    }

    pub(crate) fn publish(&self, outcome: std::result::Result<T, String>) {
        let mut guard = service::lock(&self.state);
        if guard.is_none() {
            *guard = Some(outcome);
            self.ready.notify_all();
        }
    }

    pub(crate) fn wait(&self) -> std::result::Result<T, String> {
        let mut guard = service::lock(&self.state);
        loop {
            if let Some(outcome) = guard.as_ref() {
                return outcome.clone();
            }
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Ensures follower ranks are always woken with an error if the lead rank exits early.
pub(crate) struct LeadGuard<T: Clone>(Option<Arc<ProfileShare<T>>>);

impl<T: Clone> LeadGuard<T> {
    pub(crate) fn new(share: Arc<ProfileShare<T>>) -> Self {
        Self(Some(share))
    }

    pub(crate) fn complete(mut self, profile: T) {
        if let Some(share) = self.0.take() {
            share.publish(Ok(profile));
        }
    }
}

impl<T: Clone> Drop for LeadGuard<T> {
    fn drop(&mut self) {
        if let Some(share) = self.0.take() {
            share.publish(Err(
                "rank 0 returned before publishing its profile".to_owned()
            ));
        }
    }
}

/// Role of a rank in symmetric TP profile sharing.
pub(crate) enum ProfileRole<T: Clone> {
    Solo,
    Lead(Arc<ProfileShare<T>>),
    Follower(Arc<ProfileShare<T>>),
}

/// What a member of a host group states of its process and its kernel selection roots
/// ([`share_selections`]).
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct SelectionRoots {
    /// The member's host, which with `process` names the member's process.
    pub(super) host: String,
    pub(super) process: u32,
    /// The read-only roots and the writable root, each resolved to its canonical path (a
    /// read-only root that does not exist, which holds no choice, as stated); `None` when the
    /// process set none (`ops::selection::roots`).
    pub(super) roots: Option<(Vec<PathBuf>, PathBuf)>,
}

impl SelectionRoots {
    /// This process's statement: its host, its process id and the roots it set.
    ///
    /// # Errors
    ///
    /// When the host's name cannot be read or a root that exists cannot be resolved.
    fn of_process() -> Result<Self> {
        let canonical = |path: &Path| {
            std::fs::canonicalize(path)
                .with_context(|| format!("resolving the kernel selection root {}", path.display()))
        };
        let roots = match ops::selection::roots() {
            Some((read_only, writable)) => Some((
                read_only
                    .iter()
                    .map(|root| {
                        if root.exists() {
                            canonical(root)
                        } else {
                            Ok(root.clone())
                        }
                    })
                    .collect::<Result<Vec<_>>>()?,
                canonical(writable)?,
            )),
            None => None,
        };

        Ok(Self {
            host: std::fs::read_to_string("/proc/sys/kernel/hostname")
                .context("reading this host's name")?
                .trim()
                .to_owned(),
            process: std::process::id(),
            roots,
        })
    }
}

/// Exchanges local step success/failure across `host` BEFORE the next collective so a single-rank
/// local error aborts every rank together instead of stranding sibling ranks in a subsequent
/// `broadcast` / `all_gather` / NCCL collective.
pub(super) fn agree_host_step<T>(host: &HostGroup, local: Result<T>, what: &str) -> Result<T> {
    let members = host.size();
    if members <= 1 {
        return local;
    }
    let ok_byte = [u8::from(local.is_ok())];
    let mut statuses = vec![0u8; members];
    host.all_gather_fixed(&ok_byte, &mut statuses)
        .with_context(|| format!("exchanging consensus for {what}"))?;
    if statuses.contains(&0) {
        return match local {
            Err(err) => Err(err),
            Ok(_) => {
                let failed: Vec<usize> = statuses
                    .iter()
                    .enumerate()
                    .filter_map(|(rank, &ok)| (ok == 0).then_some(rank))
                    .collect();
                bail!("{what} failed on peer rank(s) {failed:?}")
            }
        };
    }
    local
}

/// Checks that every process holding a member of `host` reads and records kernel selections in
/// the same roots, `own` being this member's statement ([`SelectionRoots::of_process`]), so that the group's ranks run one choice for a problem (`ops::selection`).
///
/// A module agrees a choice with the other ranks of its process in memory and with other
/// processes only through the writable root's files: two processes that record in different
/// directories each keep their own first proposal, and their ranks would run different kernels
/// behind one collective. The writable root resolves per host by default (the cache directory),
/// and one path names a different directory on every host that mounts host-local storage there,
/// so equal paths do not prove one directory. Member 0 therefore creates a file of a name no other
/// start uses in its writable root, and every member looks for it in its own: the group starts
/// only when every member states the same canonical roots and sees that file. A group whose
/// members are all of one process shares its table in memory and is not checked.
///
/// Every member calls it at the same point of its load: it runs three collectives of `host`.
///
/// # Errors
///
/// On every member, naming each member's host, process and roots, when the members' processes
/// state different roots, a process set none, or a member does not see member 0's file; a
/// collective's failure; member 0's failure to create or remove its file.
pub(super) fn share_selections(host: &HostGroup, own: SelectionRoots) -> Result<()> {
    let stated = host
        .all_gather_bytes(&serde_json::to_vec(&own)?)?
        .iter()
        .map(|bytes| serde_json::from_slice::<SelectionRoots>(bytes))
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("reading the members' selection roots")?;
    let first = &stated[0];
    if stated
        .iter()
        .all(|member| member.host == first.host && member.process == first.process)
    {
        return Ok(());
    }

    // Member 0's mark: a file named by its host, its process and the time, so no earlier start's
    // file can stand in for it. Broadcast a status-prefixed payload (`0` = member 0 create error,
    // `1` = member 0 has no writable root, `2` + name bytes = mark created) so a create error on
    // member 0 aborts every rank together instead of stranding peers inside `broadcast_bytes`.
    let mut mark_error: Option<anyhow::Error> = None;
    let mark = match (&own.roots, host.rank()) {
        (Some((_, writable)), 0) => {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |since| since.as_nanos());
            let name = format!(".shared-{}-{}-{nanos}", own.host, own.process);
            let path = writable.join(&name);
            match std::fs::File::create_new(&path)
                .with_context(|| format!("creating the selection root's mark {}", path.display()))
            {
                Ok(_) => Some((name, path)),
                Err(err) => {
                    mark_error = Some(err);
                    None
                }
            }
        }
        _ => None,
    };
    let payload: Option<Vec<u8>> = (host.rank() == 0).then(|| {
        if mark_error.is_some() {
            vec![0u8]
        } else if let Some((ref name, _)) = mark {
            let mut buf = Vec::with_capacity(1 + name.len());
            buf.push(2u8);
            buf.extend_from_slice(name.as_bytes());
            buf
        } else {
            vec![1u8]
        }
    });
    let broadcasted = host.broadcast_bytes(payload.as_deref(), 0)?;
    let name: Vec<u8> = match broadcasted.split_first() {
        Some((&0, _)) => {
            return match mark_error {
                Some(err) => Err(err),
                None => bail!("member 0 failed to create the selection root's mark"),
            };
        }
        Some((&1, _)) => Vec::new(),
        Some((&2, rest)) => rest.to_vec(),
        _ => bail!("invalid selection-root mark broadcast payload"),
    };
    let sees = match &own.roots {
        Some((_, writable)) if !name.is_empty() => {
            let name = String::from_utf8(name).context("reading member 0's mark")?;
            writable.join(name).is_file()
        }
        _ => false,
    };
    let seen = host.all_gather_bytes(&[u8::from(sees)])?;
    // Every member looked before the gather returned, so the mark is no longer needed.
    if let Some((_, path)) = mark {
        std::fs::remove_file(&path)
            .with_context(|| format!("removing the selection root's mark {}", path.display()))?;
    }

    let shared = stated
        .iter()
        .all(|member| member.roots.is_some() && member.roots == first.roots)
        && seen.iter().all(|sees| sees.as_slice() == [1]);
    if shared {
        return Ok(());
    }
    bail!("{}", format_selection_root_mismatch(&stated, &seen))
}

/// Formats an O(1)-bounded summary of a selection-root mismatch across `stated` members, logging
/// every member's full configuration locally while keeping the error message independent of the
/// number of members and the length of their read-only root lists.
pub(super) fn format_selection_root_mismatch(
    stated: &[SelectionRoots],
    seen: &[Vec<u8>],
) -> String {
    let format_member = |member: usize, entry: &SelectionRoots, sees: &[u8]| {
        let roots = match &entry.roots {
            Some((read_only, writable)) => format!(
                "writable root {} ({} read-only root(s)), {}",
                writable.display(),
                read_only.len(),
                if sees == [1] {
                    "sees member 0's mark"
                } else {
                    "does not see member 0's mark"
                }
            ),
            None => "no selection roots".to_owned(),
        };
        format!(
            "member {member} on {} (process {}): {roots}",
            entry.host, entry.process
        )
    };
    for (member, (entry, sees)) in stated.iter().zip(seen).enumerate() {
        tracing::warn!(
            member,
            host = %entry.host,
            process = entry.process,
            roots = ?entry.roots,
            sees_mark = (sees.as_slice() == [1]),
            "selection root mismatch member"
        );
    }
    let Some(first) = stated.first() else {
        return "the group's ranks have no selection roots".to_owned();
    };
    let first_sees = seen.first().map(Vec::as_slice).unwrap_or(&[]);
    let mut disagreeing = 0usize;
    let mut first_disagreeing: Option<(usize, &SelectionRoots, &[u8])> = None;
    for (member, (entry, sees)) in stated.iter().zip(seen).enumerate() {
        let matches = entry.roots.is_some() && entry.roots == first.roots && sees.as_slice() == [1];
        if !matches {
            disagreeing += 1;
            if first_disagreeing.is_none() {
                first_disagreeing = Some((member, entry, sees.as_slice()));
            }
        }
    }
    let member0 = format_member(0, first, first_sees);
    let detail = match first_disagreeing {
        Some((member, entry, sees)) if member != 0 => {
            format!(
                "{member0}; first mismatch is {}",
                format_member(member, entry, sees)
            )
        }
        _ => member0,
    };
    format!(
        "the group's ranks are held by several processes, which agree their kernel selections \
         only through one writable selection root every one of them reads at one path; set \
         `builder_config.writable_root` to a directory on storage every host mounts at that \
         path ({disagreeing} of {} member(s) disagree; {detail})",
        stated.len()
    )
}

/// Verifies that every rank sharing a multi-host fabric communicator agrees on the exact same
/// carved symmetric buffer arena layout digest before any GPU collective executes.
///
/// Ranks belonging to distinct communicator groups (e.g. separate DP/PP groups) are checked
/// independently by `group_idx`; ranks without a fabric heap report `None`.
pub(super) fn check_fabric_layout_digests(
    host: &HostGroup,
    label: &str,
    group_idx: Option<usize>,
    digest: Option<u64>,
) -> Result<()> {
    const RECORD_BYTES: usize = 17;
    let members = host.size();
    if members <= 1 {
        return Ok(());
    }
    let mut record = [0u8; RECORD_BYTES];
    record[0] = u8::from(digest.is_some());
    let group_id = group_idx.map_or(u64::MAX, |idx| idx as u64);
    record[1..9].copy_from_slice(&group_id.to_le_bytes());
    record[9..17].copy_from_slice(&digest.unwrap_or(0).to_le_bytes());

    let mut gathered = vec![0u8; members * RECORD_BYTES];
    host.all_gather_fixed(&record, &mut gathered)?;

    let mut seen: BTreeMap<u64, (usize, Option<u64>)> = BTreeMap::new();
    for rank in 0..members {
        let base = rank * RECORD_BYTES;
        let has_fabric = gathered[base] != 0;
        let mut group_bytes = [0u8; 8];
        group_bytes.copy_from_slice(&gathered[base + 1..base + 9]);
        let g_id = u64::from_le_bytes(group_bytes);
        if g_id == u64::MAX {
            continue;
        }
        let mut digest_bytes = [0u8; 8];
        digest_bytes.copy_from_slice(&gathered[base + 9..base + 17]);
        let g_digest = u64::from_le_bytes(digest_bytes);
        let rank_digest = has_fabric.then_some(g_digest);
        if let Some(&(first_rank, first_digest)) = seen.get(&g_id) {
            if first_digest != rank_digest {
                let fmt =
                    |d: Option<u64>| d.map_or_else(|| "none".to_owned(), |v| format!("{v:#018x}"));
                bail!(
                    "fabric symmetric buffer layout diverged for {label} (communicator group \
                     {g_id}): rank {first_rank} has layout digest {}, rank {rank} has layout \
                     digest {}",
                    fmt(first_digest),
                    fmt(rank_digest),
                );
            }
        } else {
            seen.insert(g_id, (rank, rank_digest));
        }
    }
    Ok(())
}

/// Aborts rank startup cleanly when the owning epoch has entered orderly shutdown
/// (`StopEpoch` / `SIGTERM`), allowing [`RankGroupsGuard`] and [`LoadedRank::drop`] to unwind
/// communicators and `AccountingGuard`s promptly instead of continuing startup work.
fn check_slot_alive() -> Result<()> {
    if crate::process::control::host::epoch_shutting_down() {
        bail!("epoch slot shutting down");
    }
    Ok(())
}

/// The groups through which one rank of this process meets the deployment's other ranks, which
/// [`load_ranks_with_hook`] hands each rank's load together.
struct Memberships {
    /// The rank's member of the deployment's host group.
    host: HostGroup,
    /// In an expert union, the rank's member of the union's host group with the union's join
    /// targets; `None` outside a union.
    union: Option<(HostGroup, Members)>,
    /// The meeting of each of the rank's collective groups with the group's other ranks in this
    /// process ([`meetings`]), in the order of [`collective_groups`].
    meets: Vec<Option<Arc<ops::collective::Meeting>>>,
}

/// Loads one rank onto `backing` to its division over the groups of `memberships`. The rank's
/// profile pass runs over `profilers` instances of its runner at once.
fn load_rank(
    background: &Background,
    model_runner: ModelRunner,
    memberships: Memberships,
    (backing, profilers, profile_role): (Backing<'_>, usize, ProfileRole<SharedProfile>),
    host_share: (usize, crate::storage::derive::host::HostShare),
    weights_loaded: Option<Arc<WeightsLoadedHook>>,
) -> Result<LoadedRank> {
    let Memberships { host, union, meets } = memberships;
    let device = model_runner
        .device()
        .context("this rank serves no device")?;
    check_slot_alive()?;
    // The start's phases are logged with the time since the rank's load began.
    let began = std::time::Instant::now();
    let elapsed_ms = || began.elapsed().as_millis() as u64;

    // The group's ranks run one kernel selection only when their processes share one record of
    // the choices; nothing has been chosen yet, so a group that cannot share fails here. Meta
    // starts resolve and compile no device kernels (`start::start` sets no selection roots).
    if !matches!(backing, Backing::Meta { .. }) {
        let own = agree_host_step(
            &host,
            SelectionRoots::of_process(),
            "reading kernel selection roots",
        )
        .context("checking that the group's processes share kernel selections")?;
        share_selections(&host, own)
            .context("checking that the group's processes share kernel selections")?;
    }

    // Step 1: the rank's Storage Server client, the epoch's limit of its GPU, and registration of
    // this device's private VMM ledger (`Item::Private` / `Item::Shadow`) and exclusive
    // measurement window hook BEFORE any CUDA context, NCCL communicator, or private allocation.
    // Exchange Step 1 readiness across `host` before entering Step 3 (`communicator_over`) so a
    // single-rank storage/context failure never strands peer ranks inside the first collective.
    let step1_local = (|| -> Result<Step1State<'_>> {
        let storage_ctx = crate::process::control::host::EpochContext::current().storage_context();
        let state = match backing {
            Backing::Serving { storage, .. } => {
                let client = StorageClient::connect_rank(
                    storage,
                    model_runner.group(),
                    model_runner.rank(),
                    model_runner.engine_id(),
                    storage_ctx,
                )
                .context("connecting to the Storage Server")?;
                let (_, fraction) = model_runner.fractions()?;
                let replaces_local = client
                    .state_quota(device, fraction)
                    .context("stating this rank's quota of its device")?;
                let private = RankAccountingGuard::register(
                    background,
                    client
                        .register_private_device(background, device, ::storage::StorageTag::Private)
                        .context("registering the serving rank's private VMM and window hooks")?
                        .map(Arc::new),
                );
                let initial = platform::private::settle_initial_driver_bytes(
                    background,
                    device,
                    platform::private::StorageTag::Process,
                )
                .context("settling initial driver process bytes on device")?;
                // If startup context preload did not retain the primary context yet, retain it
                // inside an exclusive measured window before NCCL or weights.
                let context = if initial == 0 {
                    let (ctx, _) = platform::private::measure_process(background, device, || {
                        platform::PrimaryContext::retain(device)
                    })
                    .context("retaining CUDA primary context inside measured window")?;
                    Some(ctx)
                } else {
                    None
                };
                // Record the CUDA primary-context driver baseline once on initial startup so
                // co-resident successor epochs in this resident OS process exclude retiring
                // predecessor driver state without excluding the shared primary context.
                client.record_baseline_process(device, platform::private::process_bytes(device));
                Step1State {
                    context,
                    private,
                    client: Some(client),
                    replaces_local,
                }
            }
            // A sanitizer rank reads what the serving epoch retains and books all its device
            // storage inside its isolated `PrivateScope` under `StorageTag::Sanitizer` (outside
            // the deployment quota, bounded by the GPU's room alone), never colliding
            // with live serving's `DeviceAccounting` or sampling live serving's driver footprint.
            Backing::Sanitizer {
                storage,
                engine_id,
                room,
                ..
            } => {
                let client = StorageClient::connect_rank(
                    storage,
                    model_runner.group(),
                    model_runner.rank(),
                    engine_id,
                    storage_ctx,
                )
                .context("connecting the sanitizer rank to the Storage Server")?;
                let private = RankAccountingGuard::register(
                    background,
                    client
                        .register_sanitizer_device(device, room.cloned())
                        .context("registering the sanitizer rank's isolated VMM and window hooks")?
                        .map(Arc::new),
                );
                Step1State {
                    context: None,
                    private,
                    client: Some(client),
                    replaces_local: false,
                }
            }
            Backing::Meta { .. } => Step1State {
                context: None,
                private: RankAccountingGuard::none(background),
                client: None,
                replaces_local: false,
            },
        };
        check_slot_alive()?;
        Ok(state)
    })();
    let step1 = if matches!(backing, Backing::Meta { .. }) {
        step1_local?
    } else {
        agree_host_step(
            &host,
            step1_local,
            "initializing rank storage and device context",
        )?
    };
    // Destructure in reverse drop order: `groups_guard` (declared below) drops first, then
    // `_context`, then `private` (`RankAccountingGuard`), and finally `client`.
    let client = step1.client;
    let mut private = step1.private;
    let _context = step1.context;
    let replaces_local = step1.replaces_local;
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        "the rank's storage client is open"
    );

    // Step 3 + 4 overlapped: open the worker group's communicator (primary context + NCCL +
    // multicast) concurrently with loading the rank's meta model from checkpoint headers.
    // Guard every created communicator immediately so any later failure or cancellation in
    // `load_rank` aborts NCCL communicators while `private` (`AccountingGuard`) is still live.
    let mut groups_guard = RankGroupsGuard::new();
    // The worker group's meeting, then one per block collective, in the order they form below.
    let mut meets = meets.into_iter();
    let meet = meets.next().flatten();
    let experts = model_runner.experts();
    let ((group_idx, group_members, block_checks), (planned, meta)) =
        std::thread::scope(|scope| -> Result<_> {
            let model_runner_ref = &model_runner;
            let experts_ref = &experts;
            let meta_ctx = crate::process::control::host::EpochContext::current();
            let meta_thread = background
                .spawn_scoped(
                    std::thread::Builder::new()
                        .name(format!("rank-meta-{}", model_runner_ref.rank())),
                    scope,
                    move |background| {
                        let _ctx = meta_ctx.enter();
                        let planned = MetaWeights::new();
                        let meta = model_runner_ref
                            .load_text(background, &planned, experts_ref)
                            .context("loading the epoch's model from its checkpoint's headers")?;
                        Ok::<_, anyhow::Error>((planned, meta))
                    },
                )
                .context("starting the rank's meta load")?;
            let least_priority = matches!(backing, Backing::Sanitizer { .. });
            let runtime = client
                .as_ref()
                .and_then(|client| client.runtime())
                .map(Arc::as_ref);
            let (group_idx, group_members) = match model_runner.parallel_groups()? {
                Some(collective) => {
                    let idx = collective.member.map(|(index, _)| index);
                    let members = idx.and_then(|i| collective.groups.get(i).cloned());
                    groups_guard.group = group_over(
                        background,
                        &host,
                        device,
                        runtime,
                        &collective,
                        client.is_some(),
                        (meet, least_priority),
                    )
                    .context("forming the worker group's communicator")?;
                    (idx, members)
                }
                None => (None, None),
            };
            // Every rank forms every block's groups in one order, so each identifier broadcast has
            // the whole host group ([`communicator_over`]); a rank keeps the groups that hold it.
            // Store indices into `groups_guard.block_axes` instead of extra `Arc` clones so
            // `RankGroupsGuard::drop` always holds exclusive ownership on unwind.
            struct BlockAxisCheck {
                label: String,
                index: Option<usize>,
                axis_slot: Option<usize>,
                members: Option<Vec<usize>>,
            }
            let mut block_checks: Vec<BlockAxisCheck> = Vec::new();
            for kind in model_runner.block_collectives()? {
                let idx = kind.collective.member.map(|(index, _)| index);
                let members = idx.and_then(|i| kind.collective.groups.get(i).cloned());
                let formed = group_over(
                    background,
                    &host,
                    device,
                    runtime,
                    &kind.collective,
                    client.is_some(),
                    (meets.next().flatten(), least_priority),
                )
                .with_context(|| {
                    format!(
                        "forming the communicator of block `{}` along the {:?} axis",
                        kind.block, kind.axis
                    )
                })?;
                let axis_slot = formed.map(|formed| {
                    let slot = groups_guard.block_axes.len();
                    groups_guard
                        .block_axes
                        .push((kind.block.clone(), kind.axis, formed));
                    slot
                });
                block_checks.push(BlockAxisCheck {
                    label: format!("block `{}` {:?}", kind.block, kind.axis),
                    index: idx,
                    axis_slot,
                    members,
                });
            }
            let loaded = meta_thread
                .join()
                .map_err(|_| anyhow::anyhow!("the rank's meta load panicked"))??;
            Ok(((group_idx, group_members, block_checks), loaded))
        })?;
    let layout = Arc::new(model_runner.cache_layout(meta.as_ref())?);
    let least = fewest_units(&layout, META_UNIT);
    // The element types the rank keeps each recurrent state in, as the model declared them: the
    // precision of a deployment's states, read from its log.
    for (_, overwritten) in layout.overwritten() {
        tracing::info!(
            rank = model_runner.rank(),
            context = %overwritten.name,
            fields = %overwritten.fields(),
            "the rank keeps an overwritten context's state in these fields"
        );
    }
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        "the rank's communicator and meta model are ready"
    );
    check_slot_alive()?;
    let (meta_config, meta_cache) = meta_owners(&model_runner, meta.as_ref(), &layout)?;

    // A member of the expert union takes its place in the union and the multiprocessors its
    // exchange is compiled for, which the backing states of its device; the profile run's
    // member records the exchange's keys for them, and the opening's member is shaped alike.
    let union = match union {
        Some((group, targets)) => {
            let multiprocessors = backing.multiprocessors(device)?;
            let place = group.rank();
            Some((Arc::new(group), targets, place, multiprocessors))
        }
        None => None,
    };

    let has_symmetric = groups_guard
        .group
        .as_ref()
        .is_some_and(|g| g.symmetric().is_some());
    let images = model_runner.image_rows(meta.as_ref());

    // When a peer rank already ran the identical profile pass for this symmetric TP group with the
    // same symmetric buffer capability, adopt its result directly instead of duplicating the pass.
    let adopted = match &profile_role {
        ProfileRole::Follower(share) => {
            let shared = share
                .wait()
                .map_err(|msg| anyhow::anyhow!("rank 0 profile failed: {msg}"))?;
            (shared.symmetric == has_symmetric).then_some(shared)
        }
        ProfileRole::Lead(_) | ProfileRole::Solo => None,
    };
    let lead_guard = match profile_role {
        ProfileRole::Lead(share) => Some(LeadGuard::new(share)),
        ProfileRole::Follower(_) | ProfileRole::Solo => None,
    };

    let (
        profiles,
        keys,
        peaks,
        has_content,
        deferred_symmetric,
        symmetric_demands,
        symmetric_commit_guard,
        adopted_commit_ready,
    ) = if let Some(shared) = adopted {
        let mut keys = shared.keys;
        keys.extend(meta.open_keys().iter().cloned());
        tracing::info!(
            rank = model_runner.rank(),
            elapsed_ms = elapsed_ms(),
            "the rank adopted its symmetric group's profile"
        );
        (
            shared.profiles,
            keys,
            shared.peaks,
            shared.has_content,
            Vec::new(),
            shared.symmetric_demands,
            None,
            Some(shared.commit_ready),
        )
    } else if !super::model::computes_tokens(meta.as_ref()) {
        // A model of no token step: its calls are profiled once each over the deployment's
        // largest requests, which states the kernels they launch and the media region one call's
        // activations take beside every slot's buffers.
        let (_, functions) = model_runner.media_functions()?;
        let (processors, modules) = model_runner.processors()?;
        let records = model_runner
            .media_records(&processors, &modules)
            .context("lowering the deployment's largest requests for the rank's profile run")?;
        let partitionings = model_runner.partitionings(&groups_guard.block_axes);
        let (mut keys, measured, deferred) = profile_media(
            background,
            &model_runner,
            (meta.as_ref(), &experts),
            &functions,
            &partitionings,
            &records,
            profilers,
        )
        .context("profiling the rank's media calls")?;
        keys.extend(meta.open_keys().iter().cloned());
        let peaks = super::media::media_peaks(measured);
        let profiles = Profiles::default();
        let demands = ops::collective::symmetric_demand_bytes(&deferred)
            .context("computing declared media symmetric buffer demand")?;
        let commit_guard = if let Some(guard) = lead_guard {
            let commit_ready = Arc::new(ProfileShare::new());
            let commit_guard = LeadGuard::new(Arc::clone(&commit_ready));
            guard.complete(SharedProfile {
                symmetric: has_symmetric,
                symmetric_demands: demands.clone(),
                commit_ready,
                profiles: profiles.clone(),
                keys: keys.clone(),
                peaks,
                has_content: false,
            });
            Some(commit_guard)
        } else {
            None
        };
        (
            profiles,
            keys,
            peaks,
            false,
            deferred,
            demands,
            commit_guard,
            None,
        )
    } else {
        let meta_member = match &union {
            Some((group, targets, place, multiprocessors)) => model_runner.union_member(
                (device, *multiprocessors),
                meta.as_ref(),
                Arc::clone(group),
                join_hook(Arc::clone(group), Arc::clone(targets), *place),
            )?,
            None => None,
        };
        let inputs = step::ModelRunner::input_bytes(&meta_config, meta.as_ref())?;
        crate::modules::kernels::ensure_base();
        let unserved = Arc::new(crate::modules::kernels::generation(0));
        let experts_group = ModelRunner::union_experts_group(&groups_guard.block_axes);
        let mut profiled = model_runner.runner(
            background,
            Arc::clone(&meta),
            meta_config.clone(),
            Graphs::meta(Arc::clone(&unserved), inputs),
            None,
            &meta_cache,
            (groups_guard.group.clone(), experts_group.clone()),
            meta_member,
            &unserved,
        )?;

        // A rank that encodes content profiles its step runner lent its content staging and
        // records its content-encoding kernel keys on the meta device.
        let has_content = model_runner.encodes_images(meta.as_ref())?;
        let cache_key = if union.is_none() && !matches!(backing, Backing::Sanitizer { .. }) {
            rank_profile_cache_key(
                &model_runner,
                meta.as_ref(),
                layout.as_ref(),
                &experts,
                has_symmetric,
                has_content,
                inputs,
            )
        } else {
            None
        };
        let cached =
            cache_key.and_then(|key| service::lock(rank_profile_cache()).get(&key).cloned());
        if let Some(cached) = cached {
            drop(profiled);
            let group_heap = groups_guard
                .group
                .as_ref()
                .and_then(|group| group.symmetric());
            let deferred: Vec<ops::collective::DeferredSymmetric> = match group_heap {
                Some(heap) => cached
                    .symmetric_specs
                    .into_iter()
                    .map(|(name, reservation)| {
                        ops::collective::DeferredSymmetric::for_heap(
                            heap.clone(),
                            name,
                            reservation,
                        )
                    })
                    .collect(),
                None => Vec::new(),
            };
            let demands = ops::collective::symmetric_demand_bytes(&deferred)
                .context("computing declared symmetric buffer demand from cached profile")?;
            let commit_guard = if let Some(guard) = lead_guard {
                let commit_ready = Arc::new(ProfileShare::new());
                let commit_guard = LeadGuard::new(Arc::clone(&commit_ready));
                guard.complete(SharedProfile {
                    symmetric: has_symmetric,
                    symmetric_demands: demands.clone(),
                    commit_ready,
                    profiles: cached.profiles.clone(),
                    keys: cached.keys.clone(),
                    peaks: cached.peaks,
                    has_content: cached.has_content,
                });
                Some(commit_guard)
            } else {
                None
            };
            tracing::info!(
                rank = model_runner.rank(),
                elapsed_ms = elapsed_ms(),
                "the rank reused an immutable cached step-runner profile"
            );
            (
                cached.profiles,
                cached.keys,
                cached.peaks,
                cached.has_content,
                deferred,
                demands,
                commit_guard,
                None,
            )
        } else {
            if has_content {
                profiled.set_content(background)?;
            }
            let (profiles, mut deferred) = match backing {
                // A shadow rank's buckets are probe steps, each of which projects its logits rows'
                // logits beside the step (`step::ModelRunner::shadow_forward`). Defer symmetric buffer
                // carving across all probe buckets so `commit_symmetric` packs every buffer of this
                // communicator into one batched `cuMulticastCreate` / `cuMulticastBindMem` instead of
                // one multicast object per symmetric buffer.
                Backing::Sanitizer { .. } => {
                    let graphs = crate::runner::Forward::graphs(&profiled);
                    let buckets: Vec<_> = crate::runner::Forward::buckets(&profiled)
                        .into_iter()
                        .chain(crate::runner::Forward::eager_buckets(&profiled))
                        .collect();
                    let profiled_result = buckets.iter().try_for_each(|bucket| {
                        graphs
                            .profile_with(
                                bucket,
                                crate::runner::Forward::packages(&profiled),
                                || profiled.shadow_forward(bucket).map(drop),
                            )
                            .map(|_| ())
                    });
                    let deferred = graphs.take_deferred_profile_symmetric();
                    profiled_result?;
                    (graphs.profiles(), deferred)
                }
                Backing::Serving { .. } | Backing::Meta { .. } => {
                    // The instances beside the profiled runner, each over a meta model and owners of
                    // its own; a member of an expert union profiles alone, its exchange recorded by
                    // its one member.
                    let beside = match &union {
                        Some(_) => Vec::new(),
                        None => profile_instances(
                            background,
                            &model_runner,
                            profilers.saturating_sub(1),
                            (&layout, &experts),
                            (&unserved, inputs),
                            groups_guard.group.as_ref(),
                            has_content,
                        )?,
                    };
                    profile(&profiled, beside)?
                }
            };
            tracing::info!(
                rank = model_runner.rank(),
                elapsed_ms = elapsed_ms(),
                instances = profilers,
                "the rank's step runner was profiled"
            );
            let mut keys = keys(&profiled);
            keys.extend(meta.open_keys().iter().cloned());
            let graphs = crate::runner::Forward::graphs(&profiled);
            let serving = Peaks {
                graph: graphs.peak(),
                widest: 0,
                inputs: graphs.input_peak(),
                buffers: 0,
                state: 0,
            };
            drop(profiled);

            // The region is sized for the widest shape the deployment's options allow, so that a
            // generation of other buckets computes in it rather than in a region of its own beside
            // serving. A shadow rank computes its own probe steps alone.
            let widest = match backing {
                Backing::Sanitizer { .. } => None,
                Backing::Serving { .. } | Backing::Meta { .. } => widest_peaks(
                    background,
                    &model_runner,
                    (&meta, &layout),
                    &unserved,
                    (
                        device,
                        (groups_guard.group.as_ref(), experts_group.as_ref()),
                        union.as_ref(),
                    ),
                    has_content,
                )
                .context("profiling the widest buckets the deployment's options allow")?,
            };
            let peaks = match widest {
                Some((widest, widest_deferred)) => {
                    deferred.extend(widest_deferred);
                    tracing::info!(
                        rank = model_runner.rank(),
                        serving = serving.graph,
                        widest = widest.graph,
                        "the rank's region holds the widest buckets the deployment's options allow"
                    );
                    Peaks {
                        graph: serving.graph.max(widest.graph),
                        widest: widest.graph,
                        inputs: serving.inputs.max(widest.inputs),
                        ..serving
                    }
                }
                None => serving,
            };

            if has_content && !matches!(backing, Backing::Sanitizer { .. }) {
                let (encode_keys, _) = ContentState::profile_encode(meta.as_ref(), &unserved)?;
                keys.extend(encode_keys);
            }
            let demands = ops::collective::symmetric_demand_bytes(&deferred)
                .context("computing declared symmetric buffer demand")?;
            if let Some(key) = cache_key {
                let group_team = groups_guard
                    .group
                    .as_ref()
                    .and_then(|group| group.symmetric())
                    .map(|heap| heap.team_id());
                let cacheable = deferred.is_empty()
                    || group_team
                        .is_some_and(|team| deferred.iter().all(|entry| entry.team_id() == team));
                if cacheable {
                    let symmetric_specs = deferred.iter().map(|entry| entry.spec()).collect();
                    service::lock(rank_profile_cache()).insert(
                        key,
                        CachedRankProfile {
                            profiles: profiles.clone(),
                            keys: keys.clone(),
                            peaks,
                            has_content,
                            symmetric_specs,
                        },
                    );
                }
            }
            let commit_guard = if let Some(guard) = lead_guard {
                let commit_ready = Arc::new(ProfileShare::new());
                let commit_guard = LeadGuard::new(Arc::clone(&commit_ready));
                guard.complete(SharedProfile {
                    symmetric: has_symmetric,
                    symmetric_demands: demands.clone(),
                    commit_ready,
                    profiles: profiles.clone(),
                    keys: keys.clone(),
                    peaks,
                    has_content,
                });
                Some(commit_guard)
            } else {
                None
            };
            (
                profiles,
                keys,
                peaks,
                has_content,
                deferred,
                demands,
                commit_guard,
                None,
            )
        }
    };
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        graph = peaks.graph,
        inputs = peaks.inputs,
        has_content,
        image_rows = images,
        "the rank's runner was profiled: the bytes of its region and inputs"
    );

    // Materialize any deferred multi-host MNNVL fabric arenas from the exact symmetric buffer
    // demand declared during profiling (double-buffered for concurrent serving + trial hot
    // updates; exact 1× profiled demand for sequential on-demand sanitizer sessions; zero bytes
    // allocated if no symmetric buffers were declared on that axis), then commit all deferred
    // buffers in strict canonical order.
    let is_sanitizer = matches!(backing, Backing::Sanitizer { .. });
    let materialize_pending =
        |label: &str, group: Option<&Arc<ops::Group>>, members: Option<&[usize]>| -> Result<()> {
            if let (Some(group), Some(members)) = (group, members)
                && let Some(heap) = group.symmetric()
                && heap.is_fabric_pending()
            {
                let demand = symmetric_demands.get(&heap.team_id()).copied().unwrap_or(0);
                let arena_bytes = fabric_arena_bytes(demand, is_sanitizer);
                let exchange = |send: &[u8]| -> platform::Result<Vec<u8>> {
                    let total = send.len().checked_mul(members.len()).ok_or_else(|| {
                        platform::Error::InvalidArgument(
                            "host exchange buffer length overflow".to_owned(),
                        )
                    })?;
                    let mut records = vec![0u8; total];
                    host.all_gather_subgroup(members, send, &mut records)
                        .map_err(|err| platform::Error::InvalidArgument(err.to_string()))?;
                    Ok(records)
                };
                heap.materialize_fabric(background, &exchange, arena_bytes)
                    .with_context(|| {
                        format!(
                            "materializing fabric multicast arena for {label} \
                             (requested {arena_bytes} bytes)"
                        )
                    })?;
            }
            Ok(())
        };
    materialize_pending(
        "worker group",
        groups_guard.group.as_ref(),
        group_members.as_deref(),
    )?;
    for check in &block_checks {
        let axis_group = check
            .axis_slot
            .and_then(|slot| groups_guard.block_axes.get(slot))
            .map(|(_, _, g)| g);
        materialize_pending(&check.label, axis_group, check.members.as_deref())?;
    }
    ops::collective::commit_symmetric(background, deferred_symmetric)
        .context("reserving the rank's symmetric buffers in canonical order")?;
    if let Some(guard) = symmetric_commit_guard {
        guard.complete(());
    }
    if let Some(commit_ready) = adopted_commit_ready {
        commit_ready
            .wait()
            .map_err(|msg| anyhow::anyhow!("rank 0 symmetric buffer commit failed: {msg}"))?;
    }

    if matches!(backing, Backing::Serving { .. }) {
        // The page-locked staging a rank's steps carve is reserved by its worker once the runners
        // captured their graphs, which state what a step carves ([`crate::runner::Runner::host_staging`]).
        let group_digest = groups_guard
            .group
            .as_ref()
            .and_then(|g| g.symmetric())
            .and_then(|heap| heap.layout_digest());
        check_fabric_layout_digests(&host, "worker group", group_idx, group_digest)
            .context("verifying cross-host fabric symmetric buffer layout")?;
        if let Some(digest) = group_digest {
            tracing::info!(
                rank = model_runner.rank(),
                group = group_idx.unwrap_or(0),
                digest = format_args!("{digest:#018x}"),
                "verified matching fabric symmetric buffer layout across hosts"
            );
        }
        for check in &block_checks {
            let digest = check
                .axis_slot
                .and_then(|slot| groups_guard.block_axes.get(slot))
                .and_then(|(_, _, g)| g.symmetric())
                .and_then(|heap| heap.layout_digest());
            check_fabric_layout_digests(&host, &check.label, check.index, digest).with_context(
                || {
                    format!(
                        "verifying cross-host fabric symmetric buffer layout for {}",
                        check.label
                    )
                },
            )?;
        }
    }

    let (storage, compiler) = match backing {
        Backing::Serving { storage, compiler } => {
            check_slot_alive()?;
            (storage, compiler)
        }
        Backing::Sanitizer { compiler, .. } => {
            let client = client.context("a sanitizer rank holds its Storage Server client")?;
            let module_keys = crate::modules::kernels::module_keys(&keys)?;
            // Compile and stage any missing sanitizer kernels on the host before entering the
            // per-GPU measurement window so only CUDA driver module loading holds `MeasuredWindow`.
            let prepared = match (compiler, !module_keys.is_empty()) {
                (Some(compiler), true) => Some(
                    compiler
                        .prepare_load(device, &module_keys, None)
                        .context("staging the sanitizer rank's kernels")?,
                ),
                _ => None,
            };
            let modules = match (compiler, prepared) {
                (Some(compiler), Some(prepared)) if prepared.needs_load() => {
                    let window = platform::private::MeasuredWindow::enter(
                        background,
                        device,
                        platform::private::StorageTag::Sanitizer,
                        0,
                    )
                    .context("entering measurement window for sanitizer rank kernel load")?;
                    let modules = compiler
                        .finish_load(background, &prepared)
                        .context("loading the sanitizer rank's kernels")?;
                    let _ = window
                        .settle()
                        .context("settling sanitizer rank kernel module bytes")?;
                    modules
                }
                (Some(compiler), Some(prepared)) => compiler
                    .finish_load(background, &prepared)
                    .context("reusing the sanitizer rank's cached kernels")?,
                _ => Vec::new(),
            };
            let kernels = Arc::new(
                crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules),
            );

            // The weights the serving epoch retains on `device` are mapped read-only zero-copy
            // over local HBM, and any other weight (one the model writes after its load) lies in
            // this process's own memory.
            let serving = crate::process::control::host::serving_weight_stores(device);
            let store = Arc::new(WeightStore::new_readonly(
                Arc::clone(&client),
                device,
                &serving,
                platform::current_stream_scope(),
            )?);
            let (model, _) = load_model_weights(
                background,
                &model_runner,
                &store.bound(background),
                &experts,
                (device, &kernels),
            )?;
            // The order is what the sanitizer gives back once a candidate of another model replaces
            // this one (`process::sanitizer`).
            let weights = store
                .finish(background)
                .context("recording the sanitizer rank's own weights")?;

            // The arena is sized when the rank opens, from the replay plan it computes
            // (`open_sanitizer_ranks`): until then it states the fewest units of the meta device.
            let units = least;
            let (group, block_axes) = groups_guard.take();
            let mut rank = LoadedRank {
                model_runner,
                client: Some(client),
                store: Some(store),
                weights,
                pool: None,
                streams: Vec::new(),
                keys,
                kernels,
                private: None,
                _context,
                union_lease: None,
                loaded: Loaded::Text(Box::new(TextRank {
                    model,
                    units,
                    unit: META_UNIT,
                    first: units,
                    replaces: false,
                    peaks,
                    has_content,
                    profiles,
                    planning: None,
                    media_planned: None,
                    group,
                    block_axes,
                    config: meta_config,
                    cache: meta_cache,
                    runner: None,
                    media: None,
                    union,
                })),
            };
            // A rank whose kernels this load resolved holds their modules now and sizes its
            // replay workspaces here; a rank loaded with no compiler is given its modules by its
            // caller, which sizes them once it has (`LoadedRank::size_replay_workspaces`).
            if compiler.is_some() {
                rank.size_replay_workspaces(background)?;
            }
            rank.private = private.take();
            return Ok(rank);
        }
        Backing::Meta { .. } => {
            // The meta device allocates nothing, so each unit is one segment of it: its arena is
            // the arena the deployment states (`kv_cache_config.arena_bytes`), at least the
            // fewest units it serves with, or those fewest units when it states none.
            let units = model_runner
                .arena_capacity(META_UNIT)
                .map_or(least, |stated| stated.max(least));
            let (group, block_axes) = groups_guard.take();
            return Ok(LoadedRank {
                model_runner,
                client: None,
                store: None,
                weights: Vec::new(),
                pool: None,
                streams: Vec::new(),
                keys,
                kernels: Arc::new(crate::modules::kernels::generation(FIRST_GENERATION)),
                private: None,
                _context: None,
                union_lease: None,
                loaded: Loaded::Text(Box::new(TextRank {
                    model: meta,
                    units,
                    unit: META_UNIT,
                    first: units,
                    replaces: false,
                    peaks,
                    has_content,
                    profiles,
                    planning: None,
                    media_planned: None,
                    group,
                    block_axes,
                    config: meta_config,
                    cache: meta_cache,
                    runner: None,
                    media: None,
                    union,
                })),
            });
        }
    };
    let client = client.context("a served rank holds its Storage Server client")?;

    // Step 9 + 10 overlapped:
    // 1. Load the tiny gather-of-runs `Converter` kernel inside a measured window (~5 ms when
    //    cached) so cross-epoch weight derivation can start immediately without waiting for cold
    //    model kernel compilation.
    // 2. Compile and host-stage the rank's model kernels (`compiler.prepare_load`, zero CUDA
    //    calls, coalesced across local ranks by `StageCache`) on a scoped thread concurrently with
    //    `WeightStore` setup, `offload`, and `derive::derive`.
    // 3. Load the newly staged CUDA images on `device` inside `measure_process`
    //    (`finish_load`) right before `load_model_weights`.
    let built = &model_runner.launch.engine_config;
    let sources = crate::modules::sources(&built.builtins, built.package.as_deref(), None)
        .context("reading the kernel sources of the weights' conversions")?;
    let converter = if let Some(global_compiler) = crate::modules::kernels::compiler() {
        let mut converter_error: Option<anyhow::Error> = None;
        let (converter, _converter_bytes) =
            platform::private::measure_process(background, device, || {
                match Converter::new(background, global_compiler, &sources, device).map(Arc::new) {
                    Ok(converter) => Ok(converter),
                    Err(error) => {
                        converter_error = Some(anyhow::Error::from(error));
                        Err(platform::Error::InvalidArgument(
                            "converter kernel load failure".to_owned(),
                        ))
                    }
                }
            })
            .map_err(|error| {
                converter_error
                    .unwrap_or_else(|| anyhow::Error::new(error))
                    .context("loading the gather of runs of the weights' conversions")
            })?;
        Some(converter)
    } else {
        None
    };

    let module_keys = crate::modules::kernels::module_keys(&keys)?;
    let compile_began = std::time::Instant::now();
    // Run weight derivation concurrently with kernel staging (`compiler.prepare_load`). When
    // `compiler` is the process-global `'static` compiler (all serving/sanitizer launches), spawn
    // an unscoped thread so any early derivation failure (such as an invalid copy manifest or
    // quota refusal) returns and reports `Fault(Start)` to the daemon immediately instead of
    // blocking up to ~45 s waiting for `compile_thread.join()` while sibling engines trigger
    // `SwitchReclaim`.
    let static_compiler = compiler.and_then(|c| {
        crate::modules::kernels::compiler().filter(|global| std::ptr::eq(c, *global))
    });
    let run_derive = || -> Result<_> {
        let mut store = WeightStore::new(Arc::clone(&client), device)?;
        if let Some(converter) = converter {
            store = store.with_converter(converter);
        }
        let store = Arc::new(store);
        // A rank whose blocks keep their weights in host storage holds its layer stack's
        // matrices there, as the meta load places them, before the load reads any
        // (`memory::offload`).
        let loads = planned.into_loads();
        if let Some(scope) = model_runner.offloaded()? {
            store
                .offload(background, &loads, &scope)
                .context("placing the layer stack's weights in host storage")?;
        }
        // The device's and the ledger's statement of the GPU before derivation: what the load
        // takes beside the ledger shows as `outside` growing.
        let (free, ledger, outside) = device_memory(&client, device)?;
        // The weights another epoch retains on this host's GPUs or on peer hosts
        // (`weight_peers`) are derived on this rank's GPU from their copies, by the copy
        // manifest the host's ranks compute together, before the load maps them; the rest it
        // reads.
        let derived = crate::storage::derive::derive(
            background,
            store.as_ref(),
            &loads,
            &model_runner.launch.weight_peers,
            host_share,
        )
        .context("deriving the rank's weights from another epoch's copies")?;
        if derived.mapped + derived.derived > 0 {
            let (free_after, ledger_after, outside_after) = device_memory(&client, device)?;
            tracing::info!(
                rank = model_runner.rank(),
                device = %device,
                mapped = derived.mapped,
                derived = derived.derived,
                derived_bytes = derived.bytes,
                loaded = derived.loaded,
                free_before = free,
                ledger_before = ledger,
                outside_before = outside,
                free_after,
                ledger_after,
                outside_after,
                "the rank's weights from another epoch's copies"
            );
        }
        Ok(store)
    };
    let (prepared_modules, compile_ms, store) = match (static_compiler, !module_keys.is_empty()) {
        (Some(global_compiler), true) => {
            let rank_num = model_runner.rank();
            let compile_ctx = crate::process::control::host::EpochContext::current();
            let compile_thread = std::thread::Builder::new()
                .name(format!("rank-compile-{rank_num}"))
                .spawn(move || {
                    builder::child::lower_thread_priority();
                    let _ctx = compile_ctx.enter();
                    let staged = global_compiler
                        .prepare_load(device, &module_keys, None)
                        .context("staging the rank's kernels")?;
                    Ok::<_, anyhow::Error>((staged, compile_began.elapsed().as_millis() as u64))
                })
                .context("starting the rank's kernel compile thread")?;
            // Fail fast on derivation errors: dropping `compile_thread` detaches the background
            // stage thread instead of holding `Fault(Start)` silent for tens of seconds.
            let store = run_derive()?;
            let (prepared, ms) = compile_thread
                .join()
                .map_err(|_| anyhow::anyhow!("the rank's kernel compile thread panicked"))??;
            (Some(prepared), ms, store)
        }
        _ => std::thread::scope(|scope| -> Result<_> {
            let compile_thread = match (compiler, !module_keys.is_empty()) {
                (Some(compiler), true) => {
                    let rank_num = model_runner.rank();
                    let module_keys_ref = &module_keys;
                    let compile_ctx = crate::process::control::host::EpochContext::current();
                    Some(
                        std::thread::Builder::new()
                            .name(format!("rank-compile-{rank_num}"))
                            .spawn_scoped(scope, move || {
                                builder::child::lower_thread_priority();
                                let _ctx = compile_ctx.enter();
                                let staged = compiler
                                    .prepare_load(device, module_keys_ref, None)
                                    .context("staging the rank's kernels")?;
                                Ok::<_, anyhow::Error>((
                                    staged,
                                    compile_began.elapsed().as_millis() as u64,
                                ))
                            })
                            .context("starting the rank's kernel compile thread")?,
                    )
                }
                _ => None,
            };

            let derive_result = run_derive();
            let compiled = compile_thread.map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("the rank's kernel compile thread panicked"))
                    .and_then(|res| res)
            });
            let store = derive_result?;
            let (prepared, compile_ms) = match compiled {
                Some(res) => {
                    let (prepared, ms) = res?;
                    (Some(prepared), ms)
                }
                None => (None, 0),
            };
            Ok((prepared, compile_ms, store))
        })?,
    };

    let load_began = std::time::Instant::now();
    let modules = match (compiler, prepared_modules) {
        (Some(compiler), Some(prepared)) if prepared.needs_load() => {
            let mut load_error: Option<anyhow::Error> = None;
            let (modules, _modules_bytes) =
                platform::private::measure_process(background, device, || {
                    match compiler.finish_load(background, &prepared) {
                        Ok(modules) => Ok(modules),
                        Err(error) => {
                            load_error = Some(error);
                            Err(platform::Error::InvalidArgument(
                                "kernel load failure".to_owned(),
                            ))
                        }
                    }
                })
                .map_err(|error| {
                    load_error
                        .unwrap_or_else(|| anyhow::Error::new(error))
                        .context("loading the rank's kernels")
                })?;
            modules
        }
        (Some(compiler), Some(prepared)) => compiler
            .finish_load(background, &prepared)
            .context("reusing the rank's cached kernels")?,
        _ => Vec::new(),
    };
    tracing::info!(
        rank = model_runner.rank(),
        device = %device,
        elapsed_ms = elapsed_ms(),
        stage_ms = compile_ms,
        load_ms = load_began.elapsed().as_millis() as u64,
        overlapped_total_ms = compile_began.elapsed().as_millis() as u64,
        modules = modules.len(),
        "the rank staged kernels beside weight derivation and loaded them"
    );
    let kernels =
        Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));
    check_slot_alive()?;

    let (model, _) = load_model_weights(
        background,
        &model_runner,
        &store.bound(background),
        &experts,
        (device, &kernels),
    )?;
    let (free, ledger, outside) = device_memory(&client, device)?;
    tracing::info!(
        rank = model_runner.rank(),
        device = %device,
        checkpoint_bytes = store.checkpoint_bytes(),
        free,
        ledger,
        outside,
        "the rank's load published the weights it read from the checkpoint"
    );
    let weights = store.finish(background).context(
        "publishing the multiples of the allocation granularity of the epoch's packed weights",
    )?;
    // Publish this serving rank's `WeightStore` (as a weak reference in `ActiveEpochs`) so
    // colocated in-process sanitizers reuse existing read-only VMM mappings with zero IPC or
    // `cuMemSetAccess`.
    crate::process::control::host::publish_serving_weights(&[(device, Arc::clone(&store))]);
    let computes_tokens = super::model::computes_tokens(model.as_ref());
    if let Some(hook) = weights_loaded {
        hook.arrive(computes_tokens);
    }
    check_slot_alive()?;

    // Step 10a: the planning pass. Every bucket the serving runner captures is walked once on
    // the device (`Graphs::plan`), before the division and with no capture of the process open:
    // the host work each native call does on its first launch of a shape happens here, the
    // walks' forwards state what a launch allocates (the workspaces plan entries state
    // included), and the planning region they grew is device memory of the process when the
    // division measures it. The captured buckets' planning peaks replace their profiled peaks,
    // so the runner's region of the graph pool is sized by what its launches allocate. This
    // sizes the serving pools of the division alone, not an update's room.
    let mut profiles = profiles;
    let mut peaks = peaks;
    // How the rank partitions each function's forwards over its block groups, which the
    // planning runners take as the serving runner does.
    let partitionings = model_runner.partitionings(&groups_guard.block_axes);
    let experts_group = ModelRunner::union_experts_group(&groups_guard.block_axes);
    let planning = if computes_tokens {
        let profiled = peaks.graph;
        let pass = plan_load(
            background,
            &model_runner,
            (&model, &meta_config, &meta_cache),
            (device, &kernels),
            (
                (groups_guard.group.as_ref(), experts_group.as_ref()),
                &union,
            ),
            (has_content, &partitionings, &profiles),
            None,
        )?;
        // The region holds the device state the walked calls keep, beside their peaks.
        profiles.plan_peaks(&pass.reached, pass.planned.state);
        peaks.graph = profiles.region_bytes(pass.inputs).max(peaks.widest);
        // The standing planning region covers both the largest scratch any plan entry requested
        // (`ops::plan::NEED_SCRATCH`) and the furthest byte any captured bucket's forward reached
        // (`Graphs::planning_peak`), so later generations of the same shape reuse it without
        // allocating a second planning region beside serving (`Worker::measure`, `Graphs::over`,
        // `Graphs::plans`).
        // Eager buckets compute in the runner's region and are never walked again, so the
        // standing region covers the captured buckets alone.
        let captured_peak = pass
            .plan
            .buckets
            .iter()
            .filter_map(|bucket| pass.reached.get(bucket).copied())
            .max();
        if let Some(captured_peak) = captured_peak {
            let standing = pass.inputs.next_multiple_of(ops::allocator::ALIGNMENT) + captured_peak;
            pass.plan.region.grow_to(background, standing)?;
        }
        pass.plan.region.settle();
        platform::reclaim::flush(background)?;
        tracing::info!(
            rank = model_runner.rank(),
            device = %device,
            elapsed_ms = elapsed_ms(),
            buckets = pass.plan.buckets.len(),
            walk_ms = pass.walk.as_millis() as u64,
            calls = pass.planned.calls,
            runs = pass.planned.runs,
            run_ms = pass.planned.run_time.as_millis() as u64,
            profiled,
            planned = peaks.graph,
            widest = peaks.widest,
            planning_region = pass.plan.region.bytes(),
            "the rank planned its captured buckets: its region is their planning peak"
        );
        Some(pass.plan)
    } else {
        None
    };
    // A media rank plans its calls and its captured buckets alike (`MediaRunner::plan_load`): the
    // furthest byte a walked call reached, its plan entries' workspaces included, replaces the
    // meta profile's peak in the media region, and the kernels whose first use the walks planned
    // are its runner's, whose warm-up then only captures. The pass's planning region is released
    // before the division: a media runner plans nothing once it serves.
    let media_planned = if computes_tokens {
        None
    } else {
        let (_, computes) = model_runner.media_functions()?;
        let (processors, modules) = model_runner.processors()?;
        let records = model_runner
            .media_records(&processors, &modules)
            .context("lowering the deployment's largest requests for the rank's planning pass")?;
        let captures = crate::runner::media::Captures::of(model.as_ref(), &computes, &records)
            .context("stating the media calls the rank captures")?;
        let stream = Stream::with_least_priority(device)
            .with_context(|| format!("creating device {}'s stream", device.0))?;
        let plan = MediaRunner::plan_load(
            background,
            &model,
            (&computes, &captures),
            &partitionings,
            &MediaRunner::whole_plans(&records),
            (stream, &kernels, peaks.inputs),
        )
        .context("planning the rank's media calls at its load")?;
        let profiled = peaks.graph;
        peaks = super::media::planned_peaks(peaks, plan.peak);
        tracing::info!(
            rank = model_runner.rank(),
            device = %device,
            elapsed_ms = elapsed_ms(),
            calls = plan.calls,
            buckets = plan.buckets,
            walk_ms = plan.walk.as_millis() as u64,
            plan_calls = plan.planned.calls,
            runs = plan.planned.runs,
            run_ms = plan.planned.run_time.as_millis() as u64,
            profiled,
            planned = peaks.graph,
            planning_region = plan.region,
            "the media rank planned its calls: its region is their planning peak"
        );
        Some(plan)
    };

    // Steps 11-15: the division of the GPU's quota into the pools, the expert transport of a union
    // member as its package states it, the request slots and the cache's units; on a rank that
    // encodes images, also its runner's content staging, which a prefill encodes its images into.
    // A media rank's request slots each hold their buffers in its region (zero for a rank of
    // token steps), which the division counts per slot rather than in the graph pool.
    let model_runner = model_runner.with_request_buffers(peaks.buffers);
    let graph = model_runner.pools(device, &[peaks])?;
    let mut regions = vec![("graph pool", graph)];
    if has_content {
        let staging = step::ModelRunner::content_bytes(&meta_config, model.as_ref())?;
        regions.push(("content staging", staging));
    }
    // Only a member of the expert union holds a transport.
    let transport = match &union {
        Some((.., multiprocessors)) => {
            model_runner.transport_bytes((device, *multiprocessors), model.as_ref(), &kernels)?
        }
        None => 0,
    };
    regions.push(("expert transport", transport));
    check_slot_alive()?;
    let (slots, (units, first)) = model_runner.divide(
        background,
        (&client, device),
        &host,
        model.as_ref(),
        &layout,
        &regions,
    )?;
    let replaces = host
        .all_reduce_min(&[i64::from(!replaces_local)])
        .context("agreeing whether the ranks replace processes of their epoch")?[0]
        == 0;

    // A rank whose share holds fewer slots than the deployment runs serves with those: the
    // storages its slots take are sized by them from here on. Its buckets and its pools are the
    // deployment's, which the slots do not change.
    let reslotted = slots != model_runner.slots();
    let (model_runner, meta_config, meta_cache) = if !reslotted {
        (model_runner, meta_config, meta_cache)
    } else {
        let model_runner = model_runner.with_slots(slots);
        let (config, cache) = meta_owners(&model_runner, model.as_ref(), &layout)?;
        (model_runner, config, cache)
    };
    // A runner of fewer slots launches its calls over other slot extents: it is planned again,
    // within the planning region the division measured, which a walk that reaches past it
    // refuses rather than growing the process beside what the division counted.
    let planning = match planning {
        Some(held) if reslotted => {
            let pass = plan_load(
                background,
                &model_runner,
                (&model, &meta_config, &meta_cache),
                (device, &kernels),
                (
                    (groups_guard.group.as_ref(), experts_group.as_ref()),
                    &union,
                ),
                (has_content, &partitionings, &profiles),
                Some(held.region),
            )?;
            Some(pass.plan)
        }
        held => held,
    };

    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        group = model_runner.group(),
        slots,
        units,
        first,
        replaces,
        graph_region = peaks.graph,
        planning_region = planning.as_ref().map_or(0, |plan| plan.region.bytes()),
        storage = %storage.socket,
        "the rank loaded its model and divided its device's quota"
    );
    let unit = model_runner.segment_granularity(
        background,
        device,
        client.runtime().map(|r| r.as_ref()),
    )?;
    let (group, block_axes) = groups_guard.take();
    Ok(LoadedRank {
        model_runner,
        client: Some(client),
        store: Some(store),
        weights,
        pool: None,
        streams: Vec::new(),
        keys,
        kernels,
        private: private.take(),
        _context,
        union_lease: None,
        loaded: Loaded::Text(Box::new(TextRank {
            model,
            units,
            unit,
            first,
            replaces,
            peaks,
            has_content,
            profiles,
            planning,
            media_planned,
            group,
            block_axes,
            config: meta_config,
            cache: meta_cache,
            runner: None,
            media: None,
            union,
        })),
    })
}

/// What one load planning pass did ([`plan_load`]).
struct LoadPass {
    /// The region, kernels and buckets the rank's worker starts from.
    plan: LoadPlan,
    /// The furthest byte of its allocator's addresses each walk's forward reached, by bucket: the
    /// captured buckets the plan names, and the eager buckets walked after them.
    reached: std::collections::HashMap<crate::runner::buckets::Bucket, u64>,
    /// The bytes of the runner's input tensors.
    inputs: u64,
    /// What the plan entries did over every walk.
    planned: ops::plan::Planned,
    /// The host time of the pass.
    walk: std::time::Duration,
}

/// Plans every bucket the serving runner of the rank captures, on `device` under `kernels`
/// (step 10a): a runner over `model`, its `config` and the meta `cache`, with the rank's
/// communicator and union member, walks each bucket under a planning context
/// ([`Graphs::plan`]) in the planning region (`region`, a settled one an earlier pass grew, or a
/// new one that grows), after the first uses it plans are noted ([`Graphs::first_uses`]). The
/// walks touch only the weights in place and the region: the cache's memory is not opened yet,
/// and no call reads an address of a walk.
///
/// # Errors
///
/// What the runner, a walk or a plan entry fails with; a settled region a walk reaches past.
/// Worker-group tensor communicator and optional expert-union `Axis::Experts` communicator.
type RankGroups<'a> = (Option<&'a Arc<ops::Group>>, Option<&'a Arc<ops::Group>>);

fn plan_load(
    background: &Background,
    model_runner: &ModelRunner,
    (model, config, cache): (
        &Arc<crate::package::PackageModel>,
        &StepConfig,
        &Arc<Mutex<KvStorage>>,
    ),
    (device, kernels): (DeviceId, &Arc<Generation>),
    ((group, experts_group), union): (RankGroups<'_>, &Option<UnionMember>),
    (content, partitionings, profiles): (
        bool,
        &BTreeMap<String, crate::process::topology::ranks::Partitioning>,
        &Profiles,
    ),
    region: Option<Arc<crate::runner::graphs::PlanningRegion>>,
) -> Result<LoadPass> {
    let began = std::time::Instant::now();
    let inputs = step::ModelRunner::input_bytes(config, model.as_ref())?;
    // Load-time planning runs on the lowest CUDA stream priority so any co-resident live serving
    // epoch retains strict GPU scheduling priority.
    let stream = Stream::with_least_priority(device)
        .with_context(|| format!("creating device {}'s stream", device.0))?;
    let growing_region = region.is_none();
    let graphs = Graphs::load_planning(
        background,
        stream,
        Arc::clone(kernels),
        inputs,
        profiles,
        region,
    )?;

    let member = match union {
        Some((group, targets, place, multiprocessors)) => model_runner.union_member(
            (device, *multiprocessors),
            model.as_ref(),
            Arc::clone(group),
            join_hook(Arc::clone(group), Arc::clone(targets), *place),
        )?,
        None => None,
    };
    let mut runner = model_runner.runner(
        background,
        Arc::clone(model),
        config.clone(),
        graphs,
        None,
        cache,
        (group.cloned(), experts_group.cloned()),
        member,
        kernels,
    )?;
    if content {
        runner.set_content(background)?;
    }
    runner.set_partitionings(partitionings.clone());

    let graphs = crate::runner::Forward::graphs(&runner);
    let all_buckets = crate::runner::Forward::buckets(&runner);
    let profile = crate::runner::buckets::WarmupProfile::from_predecessor(
        model_runner.launch.predecessor.as_ref(),
        model_runner.page_tokens(),
    );
    let selected = crate::runner::buckets::load_plan_buckets(&all_buckets, profile);
    // The buckets the runner computes eagerly launch the same native calls as captured ones, and
    // their plan entries state the workspace and the device state those launches take: the call
    // state at the start of the runner's region is the most any of its buckets states, captured
    // or eager, and a runner that captures nothing holds one as well. One representative of each
    // of their shape tiers is walked, the widest of each class among them, after the captured
    // buckets; a walk also does the host work of their calls' first launches, which an eager
    // launch would otherwise do while it serves.
    // The buckets that settle request slots' state rings (`ModelRunner::settle`) run no model
    // forward, so no native call of theirs states anything, and they take no idle inputs.
    let settle = runner.settle_buckets();
    let eager: Vec<_> = crate::runner::buckets::plan_tier_buckets(
        &crate::runner::Forward::eager_buckets(&runner)
            .into_iter()
            .filter(|bucket| !settle.contains(bucket))
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .filter(|bucket| !selected.contains(bucket))
    .collect();
    let (rank, ranks) = group.map_or((model_runner.rank() as usize, 1), |group| {
        (group.rank().max(0) as usize, group.size().max(1) as usize)
    });
    let buckets = crate::runner::buckets::rank_sharded_order(&selected, rank, ranks);
    let walked: Vec<_> = buckets
        .iter()
        .chain(&crate::runner::buckets::rank_sharded_order(
            &eager, rank, ranks,
        ))
        .cloned()
        .collect();
    let mut used = crate::runner::graphs::FirstUses::new();
    let mut reached = std::collections::HashMap::new();
    let mut planned = ops::plan::Planned::default();
    // Native plan calls inside `ops::plan` acquire `driver_gate::enter_plan` for capture
    // exclusion without holding any process-wide serialization lock across workspace growth RPCs.
    for bucket in &walked {
        check_slot_alive()?;
        let first = graphs.first_uses(bucket, None, kernels, &used)?;
        let cost = graphs
            .plan(background, &runner, bucket, kernels)
            .with_context(|| format!("planning bucket {bucket} at the rank's load"))?;
        // The walk's time holds the plan entries' host work and their runs; the runs' own
        // share is `run_ms`.
        tracing::info!(
            rank = model_runner.rank(),
            device = %device,
            %bucket,
            first_uses = first.len(),
            plan_ms = cost.walk.as_secs_f64() * 1e3,
            calls = cost.planned.calls,
            runs = cost.planned.runs,
            run_ms = cost.planned.run_time.as_secs_f64() * 1e3,
            reached = cost.reached,
            "the rank's load planned a bucket"
        );
        for kernel in &first {
            used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        reached.insert(bucket.clone(), cost.reached);
        planned.calls += cost.planned.calls;
        planned.runs += cost.planned.runs;
        planned.run_time += cost.planned.run_time;
        planned.state = planned.state.max(cost.planned.state);
    }
    let region = graphs
        .planning_held()
        .context("the load planning graphs hold their planning region")?;
    // Ensure a growing `PlanningRegion` reaches at least the pure-CPU profiled peak across all
    // buckets (including wide `64×8192` prefill tiers skipped during co-resident replacement) so
    // skipping heavy co-resident GPU planning kernels never shrinks the standing workspace ceiling.
    if growing_region {
        let full_peak = graphs.planning_peak(&all_buckets);
        if full_peak > region.bytes() {
            region
                .grow_to(background, full_peak)
                .context("sizing the planning region to the full profiled peak")?;
        }
    }
    // Drop the temporary load-planning runner and flush deferred CUDA releases so any
    // pre-growth planning allocations replaced during the walks are freed before the division
    // measures this process's device memory.
    drop(runner);
    platform::reclaim::flush(background)
        .context("reclaiming superseded planning allocations before division")?;

    Ok(LoadPass {
        plan: LoadPlan {
            region,
            used,
            buckets,
        },
        reached,
        inputs,
        planned,
        walk: began.elapsed(),
    })
}

/// Walks every bucket of a sanitizer rank under a zero-GPU-allocation workspace-sizing context
/// (`Graphs::sizing`) so `profiles.plan_peaks` records exact per-bucket peaks including native
/// `hlse_plan` temporary workspaces (`Tensor::temporary`) without allocating GPU scratch or
/// launching kernels, and the device state the calls keep (`Profiles::state`), which the
/// sanitizer runner's region holds at its start.
fn size_sanitizer_workspaces(
    background: &Background,
    model_runner: &ModelRunner,
    (model, config, cache): (
        &Arc<crate::package::PackageModel>,
        &StepConfig,
        &Arc<Mutex<KvStorage>>,
    ),
    (device, kernels): (DeviceId, &Arc<Generation>),
    ((group, experts_group), union): (RankGroups<'_>, &Option<UnionMember>),
    (content, partitionings, inputs): (
        bool,
        &BTreeMap<String, crate::process::topology::ranks::Partitioning>,
        u64,
    ),
) -> Result<(
    std::collections::HashMap<crate::runner::buckets::Bucket, u64>,
    u64,
)> {
    let stream = Stream::with_sanitizer_priority(device)
        .with_context(|| format!("creating device {}'s sanitizer sizing stream", device.0))?;
    let graphs = Graphs::sizing(stream, Arc::clone(kernels), inputs);
    let member = match union {
        Some((group, _, _, multiprocessors)) => model_runner.union_member(
            (device, *multiprocessors),
            model.as_ref(),
            Arc::clone(group),
            Arc::new(|_| Ok(())),
        )?,
        None => None,
    };
    let mut runner = model_runner.runner(
        background,
        Arc::clone(model),
        config.clone(),
        graphs,
        None,
        cache,
        (group.cloned(), experts_group.cloned()),
        member,
        kernels,
    )?;
    if content {
        runner.set_content(background)?;
    }
    runner.set_partitionings(partitionings.clone());

    let graphs = crate::runner::Forward::graphs(&runner);
    let buckets: Vec<_> = crate::runner::Forward::buckets(&runner)
        .into_iter()
        .chain(crate::runner::Forward::eager_buckets(&runner))
        .collect();
    let result = buckets.iter().try_for_each(|bucket| {
        graphs
            .profile_with(bucket, crate::runner::Forward::packages(&runner), || {
                runner.shadow_forward(bucket).map(drop)
            })
            .map(|_| ())
    });
    let _ = graphs.take_deferred_profile_symmetric();
    result.context("sizing sanitizer replay workspaces")?;
    let profiles = graphs.profiles();
    Ok((profiles.bucket_peaks(), profiles.state()))
}

/// Loads `model_runner`'s model over `weights`, in `experts`' order, under a launching context
/// of `kernels` on `device`, on a stream of its own that the load waits for. A model's opening
/// may launch kernels that write the tables it allocates (packing a quantized weight's scales,
/// a rotary table's frequencies): with no device context on the thread, `package::load` opens
/// it under a recording meta context that launches nothing, and those tables would stay zero.
/// Whether an opening launches kernels is not read from a meta load of the model: a meta load
/// under a caller's recording context (the shadow sandbox's candidate, keyed by its sources)
/// states no `PackageModel::open_keys`, though its device load launches them, so the load
/// returns, beside the model, what the opening launched as `(operator, entry)`.
///
/// # Errors
///
/// What the load, a kernel it launches or the stream's synchronization fails with.
pub(crate) fn load_model_weights(
    background: &Background,
    model_runner: &ModelRunner,
    weights: &dyn weights::RetainedWeights,
    experts: &ExpertOrder,
    (device, kernels): (DeviceId, &Arc<Generation>),
) -> Result<(
    Arc<crate::package::PackageModel>,
    BTreeSet<ops::LaunchRecord>,
)> {
    let stream = if platform::private::current_scope().is_some() {
        Stream::with_sanitizer_priority(device)
    } else {
        Stream::with_transfer_priority(device)
    }
    .context("creating weight-load stream")?;
    let context = ops::Context::new(
        device.0 as usize,
        stream.clone(),
        Arc::clone(kernels),
        platform::Lease::empty(),
    );
    context.record_launches();
    let loaded = {
        let _guard = context.enter();
        model_runner
            .load_text(background, weights, experts)
            .context("loading the epoch's model")?
    };
    let launched = context
        .take_launches()
        .into_iter()
        .map(|record| record.key_only())
        .collect();
    stream
        .synchronize()
        .context("synchronizing device weight initialization")?;
    Ok((loaded, launched))
}

/// `count` instances of the profiled runner of `model_runner`'s rank beside the one the rank
/// profiles with ([`super::text::profile`]), each over a meta model of its own, loaded from the
/// checkpoint's headers as the rank's is, with `experts` in their order, its own meta owners of
/// a cache over `layout`, and graphs that hold no device serving `unserved` with `inputs` bytes
/// of input tensors; on a rank that encodes images (`content`), each lent content staging of its
/// own. The instances load at once, each on a thread of its own.
///
/// # Errors
///
/// What a load, an owner or a runner refuses, or a thread that cannot start or that panicked.
/// The kernels and peaks of a rank's media calls over `records` ([`MediaRunner::profile`]),
/// computed on `profilers` meta instances of the model at once: `meta` and as many more loaded
/// from the checkpoint's headers as the records keep busy (bounded by the rank's host-thread
/// budget and plan count). The
/// records are dealt over the instances with each plan's whole computation fixed beforehand
/// ([`MediaRunner::whole_plans`]), so the instances compute what one would; the kernels are
/// their union and each peak the most any reached.
///
/// # Errors
///
/// A model instance that does not load, a call the model refuses, or a thread that panicked.
fn profile_media(
    background: &Background,
    model_runner: &ModelRunner,
    (meta, experts): (&crate::package::PackageModel, &ExpertOrder),
    functions: &[String],
    partitionings: &BTreeMap<String, crate::process::topology::ranks::Partitioning>,
    records: &[Arc<hlse::request::Media>],
    profilers: usize,
) -> Result<(
    BTreeSet<ops::LaunchRecord>,
    crate::runner::media::Measured,
    Vec<ops::collective::DeferredSymmetric>,
)> {
    let planned = MediaRunner::whole_plans(records);
    let count = profilers.max(1).min(planned.len().max(1));
    // The whole plans first, the costliest, dealt in turn, then the rest.
    let mut ordered: Vec<&(Arc<hlse::request::Media>, bool)> = planned.iter().collect();
    ordered.sort_by_key(|(_, whole)| !*whole);
    let share = |index: usize| -> Vec<(Arc<hlse::request::Media>, bool)> {
        ordered
            .iter()
            .skip(index)
            .step_by(count)
            .map(|record| (*record).clone())
            .collect()
    };

    let media_ctx = crate::process::control::host::EpochContext::current();
    let found = std::thread::scope(|scope| -> Result<Vec<_>> {
        let mut threads = Vec::with_capacity(count.saturating_sub(1));
        for index in 1..count {
            let share = share(index);
            let ctx = media_ctx.clone();
            let thread = background.spawn_scoped(
                std::thread::Builder::new().name(format!("rank-media-profile-{index}")),
                scope,
                move |background| -> Result<_> {
                    let _ctx = ctx.enter();
                    let instance = model_runner
                        .load_text(background, &weights::MetaWeights::new(), experts)
                        .context("loading an instance of the epoch's model from its checkpoint's headers")?;
                    Ok(MediaRunner::profile(
                        instance.as_ref(),
                        functions,
                        partitionings,
                        &share,
                    )?)
                })
                .context("starting a thread of the rank's media profile")?;
            threads.push(thread);
        }
        let mut found = vec![MediaRunner::profile(
            meta,
            functions,
            partitionings,
            &share(0),
        )?];
        for thread in threads {
            found.push(
                thread.join().map_err(|_| {
                    anyhow::anyhow!("a thread of the rank's media profile panicked")
                })??,
            );
        }
        Ok(found)
    })?;

    let mut keys = BTreeSet::new();
    let mut measured = crate::runner::media::Measured::default();
    let mut deferred = Vec::new();
    for (found, each, thread_deferred) in found {
        keys.extend(found);
        measured.peak = measured.peak.max(each.peak);
        measured.buffers = measured.buffers.max(each.buffers);
        measured.inputs = measured.inputs.max(each.inputs);
        measured.state = measured.state.max(each.state);
        deferred.extend(thread_deferred);
    }
    Ok((keys, measured, deferred))
}

/// Returns a runner widened to `model_runner.widest` when any widest bucket is absent from the
/// serving buckets, or `None` when the serving buckets already cover every widest bucket.
pub(super) fn widest_runner(model_runner: &ModelRunner) -> Option<ModelRunner> {
    if model_runner
        .widest
        .iter()
        .all(|bucket| model_runner.buckets.contains(bucket))
    {
        return None;
    }
    Some(model_runner.with_buckets(model_runner.widest.clone()))
}

/// The region and input bytes of a runner of the widest buckets the deployment's options allow
/// (`ModelRunner::widest`): one instance of the rank's runner over those buckets, over `meta`,
/// owners of its own over `layout` and graphs that hold no device, profiles every bucket it
/// states once, as the rank's profile pass does ([`profile`]). `union` is the rank's expert
/// union membership, `None` outside one: the widest runner builds its own meta union member
/// against `widest`'s buckets so its exchange capacity matches `ModelRunner::widest` even when the
/// serving buckets cap chunked prefills below `max_num_batched_tokens`. `None` when the serving
/// buckets hold every widest one: their profile states the region then.
///
/// # Errors
///
/// What the runner or a forward refuses.
fn widest_peaks(
    background: &Background,
    model_runner: &ModelRunner,
    (meta, layout): (&Arc<crate::package::PackageModel>, &Arc<CacheLayout>),
    unserved: &Arc<Generation>,
    (device, (group, experts_group), union): (DeviceId, RankGroups<'_>, Option<&UnionMember>),
    content: bool,
) -> Result<Option<(Peaks, Vec<ops::collective::DeferredSymmetric>)>> {
    let Some(widest) = widest_runner(model_runner) else {
        return Ok(None);
    };
    // Construct the union member after switching to `widest` so its transport capacity matches the
    // widest buckets' token ceiling rather than the serving runner's smaller prefill chunk.
    let member = match union {
        Some((group, targets, place, multiprocessors)) => widest.union_member(
            (device, *multiprocessors),
            meta.as_ref(),
            Arc::clone(group),
            join_hook(Arc::clone(group), Arc::clone(targets), *place),
        )?,
        None => None,
    };
    let (config, cache) = meta_owners(&widest, meta.as_ref(), layout)?;
    let inputs = step::ModelRunner::input_bytes(&config, meta.as_ref())?;
    let mut runner = widest.runner(
        background,
        Arc::clone(meta),
        config,
        Graphs::meta(Arc::clone(unserved), inputs),
        None,
        &cache,
        (group.cloned(), experts_group.cloned()),
        member,
        unserved,
    )?;
    if content {
        runner.set_content(background)?;
    }

    let graphs = crate::runner::Forward::graphs(&runner);
    let buckets: Vec<crate::runner::buckets::Bucket> = crate::runner::Forward::buckets(&runner)
        .into_iter()
        .chain(crate::runner::Forward::eager_buckets(&runner))
        .collect();
    let profiled = graphs.profile_buckets(&runner, &buckets);
    let deferred = graphs.take_deferred_profile_symmetric();
    profiled?;
    Ok(Some((
        Peaks {
            graph: graphs.peak(),
            widest: 0,
            inputs: graphs.input_peak(),
            buffers: 0,
            state: 0,
        },
        deferred,
    )))
}

fn profile_instances(
    background: &Background,
    model_runner: &ModelRunner,
    count: usize,
    (layout, experts): (&Arc<CacheLayout>, &ExpertOrder),
    (unserved, inputs): (&Arc<Generation>, u64),
    group: Option<&Arc<ops::Group>>,
    content: bool,
) -> Result<Vec<step::ModelRunner>> {
    let instance = |background: &Background| -> Result<step::ModelRunner> {
        let model = model_runner
            .load_text(background, &weights::MetaWeights::new(), experts)
            .context("loading an instance of the epoch's model from its checkpoint's headers")?;
        let (config, cache) = meta_owners(model_runner, model.as_ref(), layout)?;
        let mut runner = model_runner.runner(
            background,
            model,
            config,
            Graphs::meta(Arc::clone(unserved), inputs),
            None,
            &cache,
            (group.cloned(), None),
            None,
            unserved,
        )?;
        if content {
            runner.set_content(background)?;
        }
        Ok(runner)
    };

    let instance_ctx = crate::process::control::host::EpochContext::current();
    std::thread::scope(|scope| {
        let mut threads = Vec::with_capacity(count);
        for index in 0..count {
            let ctx = instance_ctx.clone();
            let thread = background
                .spawn_scoped(
                    std::thread::Builder::new().name(format!("rank-instance-{}", index + 1)),
                    scope,
                    move |background| {
                        if background.yields_to_online() {
                            builder::child::lower_thread_priority();
                        }
                        let _ctx = ctx.enter();
                        instance(background)
                    },
                )
                .context("starting a thread of the rank's profile instances")?;
            threads.push(thread);
        }
        threads
            .into_iter()
            .map(|thread| {
                thread
                    .join()
                    .map_err(|_| anyhow::anyhow!("loading a profile instance panicked"))?
            })
            .collect()
    })
}

/// The bytes of one unit of an arena on the meta device, which allocates nothing: the largest
/// alignment a page is read at, so every page of the layout lies whole in its units.
pub(crate) const META_UNIT: u64 = crate::storage::pool::layout::MAX_ALIGN;

/// The meta owner of a text rank's arena over `layout`, at the fewest units the arena serves
/// with, and the config of its runner of `model` over it, as `model_runner` sizes them (steps
/// 6-7): what the rank's profile run computes over, and what its statement reads until its
/// opening.
///
/// # Errors
///
/// What the runner's config or the owner refuses.
fn meta_owners(
    model_runner: &ModelRunner,
    model: &crate::package::PackageModel,
    layout: &Arc<CacheLayout>,
) -> Result<(StepConfig, Arc<Mutex<KvStorage>>)> {
    let least = fewest_units(layout, META_UNIT);
    let config = model_runner.step_config(model)?;
    let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());
    let cache = KvStorage::meta(model_runner.cache_config(
        Arc::clone(layout),
        (least, META_UNIT),
        None,
        step,
    ))?;
    Ok((config, Arc::new(Mutex::new(cache))))
}

/// The hook through which union member `place` asks every other member to join its step: a
/// join batch to each unnotified member's worker, of the group that worker serves, once [`spawn`]
/// set the members' workers in `targets`. Uses `group.claim_peer_join` so each peer receives at
/// most one `expert_join` per union round and peers already entering the round receive none.
pub(super) fn join_hook(group: Arc<HostGroup>, targets: Members, place: usize) -> JoinHook {
    Arc::new(move |batch: ScheduleOutput| {
        let members = targets.get().ok_or(crate::worker::Error::State(
            "the expert union's workers are not spawned",
        ))?;
        let round = batch.id.0;
        for (index, worker) in members.iter().enumerate() {
            if index == place || !group.claim_peer_join(index, round) {
                continue;
            }
            let worker = worker.upgrade().ok_or(crate::worker::Error::State(
                "a worker of the expert union is closed",
            ))?;
            let mut join = batch.clone();
            join.group = worker.group();
            worker.join(join)?;
        }
        Ok(())
    })
}

/// The group a runner's collectives of `collective` go through ([`communicator_over`]), absent
/// for a group of one and for a start that `communicates` none. One that does not communicate
/// states the split alone, which the runner's graphs take ([`Graphs::set_group`]).
///
/// `(meet, least_priority)` states how the group launches once its communicator forms. `meet` is
/// where the group's ranks in this process meet before each collective launch outside a capture
/// (`ops::Group::with_meet`, [`meetings`]); `None` for a group with no other rank here.
/// `least_priority` runs the group's started-collective side stream at the least priority, so a
/// shadow rank's collectives never preempt the serving streams (`ops::Group::with_least_priority`).
pub(crate) fn group_over(
    background: &Background,
    host: &HostGroup,
    device: DeviceId,
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    collective: &Collective,
    communicates: bool,
    (meet, least_priority): (Option<Arc<ops::collective::Meeting>>, bool),
) -> Result<Option<Arc<ops::Group>>> {
    let communicator =
        communicator_over(background, host, device, runtime, collective, communicates)?;

    communicator
        .map(|communicator| {
            // With the daemon's engine environment NCCL connects a communicator's transports as
            // it forms, and keeps some of their files linked in `/dev/shm` until it is destroyed:
            // they are named to the daemon as soon as the communicator forms, so a start that
            // fails or is killed from here on leaves none of them behind once its process is
            // reaped.
            crate::process::state_shared_memory();
            let mut group = if least_priority {
                ops::Group::with_least_priority(communicator)?
            } else {
                ops::Group::new(communicator)?
            };
            if let Some(meet) = meet {
                group = group.with_meet(meet);
            }
            Ok(Arc::new(group))
        })
        .transpose()
}

/// Per rank of `model_runners`, this process's, in their order: the meeting of each of its
/// collective groups, in the order of [`collective_groups`], which the rank's group of that kind
/// takes (`ops::Group::with_meet`). One meeting is shared by the ranks of a group that this
/// process holds; a group with no other rank here meets no one (`None`).
///
/// Every group whose ranks launch collectives eagerly meets, whatever its kind: a tensor-parallel
/// group, a pipeline's stages and a block's group alike. A rank's thread can queue on a lock of
/// the whole process between two collectives, held by a kernel's first use in a thread of any
/// epoch in the process, and that first use does not end while a peer's device waits in a
/// collective launch (`ops::collective`). A meeting ends with the epoch of the calling thread
/// ([`crate::parallel::meeting`]).
///
/// # Errors
///
/// As [`collective_groups`].
pub(crate) fn meetings(
    model_runners: &[ModelRunner],
) -> Result<Vec<Vec<Option<Arc<ops::collective::Meeting>>>>> {
    let groups = model_runners
        .iter()
        .map(collective_groups)
        .collect::<Result<Vec<_>>>()?;

    let mut meetings: Vec<Vec<Option<Arc<ops::collective::Meeting>>>> =
        groups.iter().map(|own| vec![None; own.len()]).collect();
    for (index, own) in groups.iter().enumerate() {
        for (kind, group) in own.iter().enumerate() {
            // A group whose meeting an earlier rank of it formed already, or of no kind here.
            if group.is_none() || meetings[index][kind].is_some() {
                continue;
            }
            let local: Vec<usize> = (0..groups.len())
                .filter(|other| groups[*other].get(kind) == Some(group))
                .collect();
            if local.len() <= 1 {
                continue;
            }

            let meeting = crate::parallel::meeting(local.len());
            for member in local {
                meetings[member][kind] = Some(Arc::clone(&meeting));
            }
        }
    }
    Ok(meetings)
}

/// The collective groups of `model_runner`'s rank, in the order the rank forms them
/// ([`load_rank`]), each by its index among the deployment's groups of its kind: its worker group
/// (`ModelRunner::parallel_groups`), then the group of each of its model's blocks along each axis
/// (`ModelRunner::block_collectives`). `None` for a kind the rank is in no group of.
///
/// # Errors
///
/// A deployment whose groups the rank cannot place itself in.
fn collective_groups(model_runner: &ModelRunner) -> Result<Vec<Option<usize>>> {
    let member = |collective: &Collective| collective.member.map(|(group, _)| group);

    let worker = model_runner.parallel_groups()?;
    let mut groups = vec![worker.as_ref().and_then(member)];
    for kind in model_runner.block_collectives()? {
        groups.push(member(&kind.collective));
    }
    Ok(groups)
}

/// The communicator of the collective group of `collective` this rank is a member of, absent for
/// a group of one and for a start that `communicates` none.
///
/// A group that communicates forms its NCCL communicator: each group's first member draws the
/// group's id and the host group carries it, one broadcast per group of more than one member,
/// which every member of the host group takes part in, in the order the groups are stated;
/// `Communicator::init` then blocks until every member of the rank's own group joined.
///
/// Every single-rank local check (`collective` validation, liveness, root `UniqueId` creation,
/// init, and OOM reclaim) is folded into host consensus before the next collective so a local
/// failure on one rank never strands peer ranks in a collective wait.
/// Physical reclaim quantum on `device` when a driver op (such as `ncclCommInitRank`) hits OOM
/// without reporting the failed allocation size: the resident runtime's physical slab size when
/// installed, else the device's hardware VMM allocation granularity (never a hardcoded byte guess).
fn nccl_reclaim_quantum(
    background: &Background,
    device: DeviceId,
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
) -> u64 {
    if let Some(runtime) = runtime
        && let Ok(bytes) = runtime.slab_pool().slab_bytes(background, device)
        && bytes > 0
    {
        return bytes as u64;
    }
    platform::DeviceAllocation::granularity(background, device)
        .ok()
        .and_then(|bytes| u64::try_from(bytes).ok())
        .filter(|&bytes| bytes > 0)
        .unwrap_or(1)
}

fn communicator_over(
    background: &Background,
    host: &HostGroup,
    device: DeviceId,
    runtime: Option<&dyn platform::runtime::DeviceRuntime>,
    collective: &Collective,
    communicates: bool,
) -> Result<Option<platform::Communicator>> {
    let comm = communicator_over_with(
        host,
        collective,
        communicates,
        process_token(),
        CommunicatorOps {
            check_alive: &check_slot_alive,
            new_unique_id: &platform::UniqueId::new,
            init_comm: &|group, rank, all_local, id| {
                let size = i32::try_from(group.len())
                    .map_err(|_| platform::Error::InvalidArgument("group wider than i32".into()))?;
                let member = i32::try_from(rank)
                    .map_err(|_| platform::Error::InvalidArgument("rank past i32".into()))?;
                if all_local {
                    platform::Communicator::init_local(background, device, size, member, id)
                } else {
                    let exchange = |send: &[u8]| -> platform::Result<Vec<u8>> {
                        let total = send.len().checked_mul(group.len()).ok_or_else(|| {
                            platform::Error::InvalidArgument(
                                "host exchange buffer length overflow".to_owned(),
                            )
                        })?;
                        let mut records = vec![0u8; total];
                        host.all_gather_subgroup(group, send, &mut records)
                            .map_err(|err| platform::Error::InvalidArgument(err.to_string()))?;
                        Ok(records)
                    };
                    platform::Communicator::init_with_exchange(
                        background, device, size, member, &exchange, None, id,
                    )
                }
            },
            abort_comm: &|comm: platform::Communicator| {
                let _ = comm.abort(background);
            },
            request_reclaim: &|attempt| {
                let quantum = nccl_reclaim_quantum(background, device, runtime);
                tracing::warn!(
                    device = device.0,
                    attempt,
                    quantum,
                    "NCCL communicator initialization hit GPU OOM; requesting one physical \
                     reclaim quantum before collective retry"
                );
                let freed = platform::private::request_reclaim(device, quantum)
                    .context("requesting GPU reclaim after NCCL communicator OOM")?;
                let _ = platform::reclaim::flush(background);
                Ok(freed)
            },
            flush_reclaim: &|| {
                let _ = platform::reclaim::flush(background);
            },
        },
    )?;

    if let Some((ref communicator, all_local, group_len, rank)) = comm {
        let timing = communicator.init_timing();
        tracing::info!(
            device = device.0,
            rank,
            size = group_len,
            all_local,
            symmetric = communicator.symmetric().is_some(),
            primary_ctx_ms = timing.primary_ctx_ms,
            nccl_init_ms = timing.nccl_init_ms,
            multicast_ms = timing.multicast_ms,
            "communicator initialized"
        );
    }
    Ok(comm.map(|(communicator, _, _, _)| communicator))
}

/// Communicator initializer callback for [`CommunicatorOps`].
pub(super) type CommInitFn<'a, C> =
    &'a dyn Fn(&[usize], usize, bool, &platform::UniqueId) -> platform::Result<C>;

/// Injectable operations for [`communicator_over_with`], allowing pure-CPU multi-rank consensus
/// verification without real NCCL or CUDA contexts.
pub(super) struct CommunicatorOps<'a, C> {
    pub(super) check_alive: &'a dyn Fn() -> Result<()>,
    pub(super) new_unique_id: &'a dyn Fn() -> platform::Result<platform::UniqueId>,
    pub(super) init_comm: CommInitFn<'a, C>,
    pub(super) abort_comm: &'a dyn Fn(C),
    /// Requests reclaiming GPU memory after an OOM on 1-based `attempt`. Returns `Ok(true)` iff
    /// strictly positive physical memory was freed, `Ok(false)` when no reclaimable memory remains.
    pub(super) request_reclaim: &'a dyn Fn(usize) -> Result<bool>,
    pub(super) flush_reclaim: &'a dyn Fn(),
}

/// Collective consensus protocol backing [`communicator_over`].
///
/// Guarantees that every single-rank local error (invalid `collective` membership, shutdown
/// liveness, root `UniqueId` creation, communicator init, or OOM reclaim failure) is exchanged
/// through `host` before the next collective so every rank aborts cleanly together.
pub(super) fn communicator_over_with<C>(
    host: &HostGroup,
    collective: &Collective,
    communicates: bool,
    token: [u8; 16],
    ops: CommunicatorOps<'_, C>,
) -> Result<Option<(C, bool, usize, usize)>> {
    let members = host.size();
    let local_valid = (|| -> Result<()> {
        for group in &collective.groups {
            if group.len() > 1 && group.iter().any(|member| *member >= members) {
                bail!(
                    "a parallel group of members {group:?} in a host group of {members}: a \
                     group's ranks are members of the host group"
                );
            }
            if group.len() > 1 && i32::try_from(group.len()).is_err() {
                bail!("a group wider than NCCL addresses");
            }
        }
        if let Some((_, rank)) = collective.member
            && i32::try_from(rank).is_err()
        {
            bail!("a rank past what NCCL addresses");
        }
        Ok(())
    })();
    if !communicates {
        local_valid?;
        return Ok(None);
    }

    // Fold local pre-validation and liveness into the very first host collective alongside the
    // process identity token so a single-rank local failure never strands peers in subsequent
    // broadcasts or NCCL init.
    let pre_check = local_valid.and_then(|()| (ops.check_alive)());
    const ENTRY_LEN: usize = 1 + 16;
    let mut entry = [0u8; ENTRY_LEN];
    entry[0] = u8::from(pre_check.is_ok());
    entry[1..].copy_from_slice(&token);
    let mut entries = vec![0u8; members * ENTRY_LEN];
    host.all_gather_fixed(&entry, &mut entries)?;
    if (0..members).any(|r| entries[r * ENTRY_LEN] == 0) {
        return match pre_check {
            Err(err) => Err(err),
            Ok(()) => bail!("communicator pre-check failed on a peer rank"),
        };
    }

    let mine = collective.member.filter(|(index, _)| {
        collective
            .groups
            .get(*index)
            .is_some_and(|group| group.len() > 1)
    });

    // Progress-driven OOM retry loop: retries strictly as long as every OOMing rank frees
    // positive physical memory (`request_reclaim` returns `Ok(true)`), and terminates immediately
    // across all ranks as soon as any OOMing rank has no remaining reclaimable memory (`Ok(false)`),
    // fails reclaim (`Err`), fails liveness, or hits a non-OOM error.
    let mut attempt: usize = 0;
    loop {
        if attempt > 0 {
            agree_host_step(
                host,
                (ops.check_alive)(),
                "communicator retry liveness check",
            )?;
        }
        let mut own = None;
        for (index, group) in collective.groups.iter().enumerate() {
            let Some(&root) = group.first().filter(|_| group.len() > 1) else {
                continue;
            };
            // Never short-circuit on `root` before `broadcast_bytes`: broadcast an empty payload
            // on local `UniqueId` error so every non-root rank exits cleanly instead of hanging.
            let (id_bytes, root_error) = if host.rank() == root {
                match (ops.new_unique_id)() {
                    Ok(id) => (Some(id.0.to_vec()), None),
                    Err(err) => (Some(Vec::new()), Some(err)),
                }
            } else {
                (None, None)
            };
            let bytes = host.broadcast_bytes(id_bytes.as_deref(), root)?;
            if bytes.is_empty() {
                return match root_error {
                    Some(err) => Err(err).context("creating communicator unique id"),
                    None => bail!("root rank {root} failed to create communicator unique id"),
                };
            }
            if mine.is_some_and(|(held, _)| held == index) {
                own = Some(platform::UniqueId(bytes.try_into().map_err(
                    |bytes: Vec<u8>| {
                        anyhow::anyhow!("a communicator's id is 128 bytes, not {}", bytes.len())
                    },
                )?));
            }
        }

        let mut outcome: Result<Option<(C, bool, usize, usize)>, platform::Error> = Ok(None);
        if let (Some((index, rank)), Some(id)) = (mine, own) {
            let group = &collective.groups[index];
            let local_count = group
                .iter()
                .filter(|&&m| {
                    let base = m * ENTRY_LEN + 1;
                    &entries[base..base + token.len()] == token.as_slice()
                })
                .count();
            let all_local = local_count == group.len();
            outcome = (ops.init_comm)(group, rank, all_local, &id)
                .map(|c| Some((c, all_local, group.len(), rank)));
        }

        // All-gather per-rank init status across the host group so an OOM on any rank aborts
        // every peer cleanly, triggers reclaim on the OOMing GPU(s), and retries with fresh IDs.
        // Status codes: 0 = ok, 1 = OOM (retryable), 2 = non-OOM failure.
        let status_byte: [u8; 1] = match &outcome {
            Ok(_) => [0],
            Err(err) if err.is_out_of_memory() => [1],
            Err(_) => [2],
        };
        let mut statuses = vec![0u8; members];
        host.all_gather_fixed(&status_byte, &mut statuses)?;

        let any_non_oom = statuses.contains(&2);
        let any_oom = statuses.contains(&1);
        if !any_non_oom && !any_oom {
            return outcome.context("joining a communicator");
        }

        // Tear down any communicator that succeeded locally before retrying or failing.
        let init_error = match outcome {
            Ok(Some((comm, _, _, _))) => {
                (ops.abort_comm)(comm);
                None
            }
            Ok(None) => None,
            Err(err) => Some(err),
        };
        (ops.flush_reclaim)();

        if any_non_oom {
            match init_error {
                Some(err) => return Err(err).context("joining a communicator"),
                None => bail!(
                    "joining a communicator failed on a peer rank (attempt {})",
                    attempt + 1
                ),
            }
        }

        // Never short-circuit on a local `request_reclaim` error before the host all-gather:
        // encode `0 = exhausted`, `1 = freed`, `2 = error` so every peer observes the failure
        // together instead of hanging inside `all_gather_fixed`.
        let mut reclaimed_local: u8 = 1;
        let mut reclaim_error: Option<anyhow::Error> = None;
        if status_byte[0] == 1 {
            match (ops.request_reclaim)(attempt + 1) {
                Ok(freed) => {
                    reclaimed_local = u8::from(freed);
                }
                Err(err) => {
                    reclaimed_local = 2;
                    reclaim_error = Some(err);
                }
            }
        }
        let mut reclaim_outcomes = vec![0u8; members];
        host.all_gather_fixed(&[reclaimed_local], &mut reclaim_outcomes)?;
        if reclaim_outcomes.contains(&2) || reclaim_outcomes.contains(&0) {
            if let Some(err) = reclaim_error {
                return Err(err);
            }
            match init_error {
                Some(err) => {
                    return Err(err).context("joining a communicator after reclaim exhausted");
                }
                None => {
                    bail!(
                        "joining a communicator failed: peer GPU reclaim failed or exhausted after OOM"
                    )
                }
            }
        }
        attempt += 1;
    }
}

/// Process-unique 16-byte identity used to detect whether every member of a
/// collective group resides in this process (enabling intra-process NVSwitch
/// multicast acceleration without risking cross-process rendezvous stalls).
fn process_token() -> [u8; 16] {
    static TOKEN: std::sync::OnceLock<[u8; 16]> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;
        let state = RandomState::new();
        let lo = state.hash_one((std::process::id(), 0u64)).to_le_bytes();
        let hi = state.hash_one((std::process::id(), 1u64)).to_le_bytes();
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo);
        out[8..].copy_from_slice(&hi);
        out
    })
}

/// Computes the MNNVL fabric multicast arena size from the exact profiled symmetric buffer
/// `demand`: serving epochs double-buffer (`2 * demand`) for concurrent serving and trial hot
/// updates, while sequential on-demand sanitizer sessions materialize exact `1 * demand` with zero
/// double-buffer overhead.
fn fabric_arena_bytes(demand: usize, is_sanitizer: bool) -> usize {
    if is_sanitizer {
        demand
    } else {
        demand.saturating_mul(2)
    }
}

/// The GPU of `device` as the device and the Storage Server's ledger state it: the bytes the
/// device has free, the bytes the ledger counts on it (every reservation of every quota of the
/// GPU, [`StorageClient::gpu_ledger`]), and the bytes in use on the device beyond what the
/// ledger counts (in use: the device's total less its free bytes). A positive `outside` is
/// device memory no quota counts; a negative one is what the ledger reserves that the device
/// has not allocated yet.
///
/// # Errors
///
/// When the device's memory or the ledger cannot be read.
fn device_memory(client: &StorageClient, device: DeviceId) -> Result<(u64, u64, i64)> {
    let memory = device.memory_info()?;
    let ledger = client.gpu_ledger(device)?;
    let used = i128::from(memory.total.saturating_sub(memory.free));
    let outside = (used - i128::from(ledger)).clamp(i128::from(i64::MIN), i128::from(i64::MAX));
    Ok((memory.free, ledger, outside as i64))
}

#[cfg(test)]
mod fabric_arena_tests {
    use super::fabric_arena_bytes;

    #[test]
    fn fabric_arena_bytes_uses_exact_demand_for_sanitizer_and_double_buffer_for_serving() {
        let demand = 180_355_072; // Qwen3 TP8 exact profiled symmetric demand (172 MiB)
        assert_eq!(fabric_arena_bytes(demand, true), demand);
        assert_eq!(fabric_arena_bytes(demand, false), demand * 2);
        assert_eq!(fabric_arena_bytes(0, true), 0);
        assert_eq!(fabric_arena_bytes(0, false), 0);
    }

    #[test]
    fn rank_accounting_guard_retires_on_early_unwind_and_defers_to_enclosing_scope() {
        use std::sync::Arc;

        use platform::DeviceId;
        use storage::{Claimant, Client, Role, Scope};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use super::RankAccountingGuard;
        use crate::process::control::host::EpochContext;
        use crate::storage::client::AccountingGuard;

        const GPU_TOTAL: u64 = 64 * 1024 * 1024;

        platform::background::run(platform::Admission::Immediate, |background| {
            let server = StorageServer::start();
            let mut head = Client::connect(
                &server.socket,
                Role::Head {
                    deployment: DEPLOYMENT.into(),
                    epoch: 1,
                    generation: 1,
                    claim: None,
                },
            )
            .expect("head connects");
            let scope = Scope {
                deployment: DEPLOYMENT.into(),
                group: "model-0".into(),
                rank: 0,
            };
            let claim = head
                .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
                .expect("head claims");
            let make_guard = |dev: DeviceId, tag: u8| {
                let client = Client::connect(
                    &server.socket,
                    Role::Worker {
                        scope: scope.clone(),
                        generation: 2,
                        claim,
                        epoch: 1,
                    },
                )
                .expect("worker connects");
                Arc::new(AccountingGuard::register_sanitizer_for_test(
                    dev, [tag; 16], GPU_TOTAL, client,
                ))
            };

            // 1. Outside any accounting scope: early unwind retires synchronously on drop.
            let isolated = platform::private::PrivateScope::new();
            let _entered = isolated.enter();
            let dev_unwind = DeviceId(9_601);
            let guard_unwind = make_guard(dev_unwind, 0xD1);
            {
                let _rank_guard =
                    RankAccountingGuard::register(background, Some(Arc::clone(&guard_unwind)));
                assert!(!guard_unwind.is_retired());
            }
            assert!(
                guard_unwind.is_retired(),
                "unscoped RankAccountingGuard must retire synchronously on early unwind"
            );
            assert!(!platform::private::is_registered(dev_unwind));

            // 2. Outside any accounting scope: `.take()` transfers ownership without retiring.
            let dev_taken = DeviceId(9_602);
            let guard_taken = make_guard(dev_taken, 0xD2);
            let taken = {
                let mut rank_guard =
                    RankAccountingGuard::register(background, Some(Arc::clone(&guard_taken)));
                rank_guard.take()
            };
            assert!(taken.is_some());
            assert!(!guard_taken.is_retired());
            guard_taken.retire(background);
            assert!(guard_taken.is_retired());

            // 3. Inside an accounting scope: early unwind keeps the guard alive until the scope
            // retires it.
            let dev_scoped = DeviceId(9_603);
            let scoped_ctx = EpochContext::default().with_accounting_scope();
            let guard_scoped = {
                let _ctx_guard = scoped_ctx.enter();
                let _retire = scoped_ctx.retire_accounting_on_drop(background);
                let guard = make_guard(dev_scoped, 0xD3);
                {
                    let _rank_guard =
                        RankAccountingGuard::register(background, Some(Arc::clone(&guard)));
                }
                assert!(
                    !guard.is_retired(),
                    "scoped RankAccountingGuard delegates retirement to the enclosing EpochContext"
                );
                guard
            };
            assert!(
                guard_scoped.is_retired(),
                "enclosing EpochContext must retire kept accounting guard on drop"
            );
            assert!(!platform::private::is_registered(dev_scoped));
        });
    }
}
