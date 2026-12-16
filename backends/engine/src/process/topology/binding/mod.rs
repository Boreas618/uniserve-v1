//! The weight binding of a serving epoch: the operations thread's changes to what its ranks hold
//! on their devices inside the epoch. A redistribution of the routed experts is copied beside the
//! serving batches and bound at a batch boundary in place of the stacks it replaces; the KV
//! planes' segments, the graph pools, LoRA adapters and the process's reservation in its GPUs'
//! quotas change through the same ranks.
//!
//! Every change reaches a device as a control operation of the rank's worker
//! ([`Worker::control`]), which runs between the jobs submitted before and after it, once the
//! device has passed everything the runners issued: nothing but the worker's thread issues on
//! the device, and no job in flight shares a mapping change. An operation is passed to every
//! rank before any is waited for, so the devices perform it at once, and it returns once every
//! rank's has ended.
//!
//! The work comes in three kinds, which differ in who may run them when:
//!
//! - **At a batch boundary**: binding a redistribution's weights in place
//!   ([`WeightBinding::commit_experts`]), suspending and restoring the graph pools, releasing and
//!   creating the KV planes' segments. A control
//!   operation is ordered against its own worker's jobs only, so the engine first pauses the
//!   schedulers whose batches read what changes: every rank of a group then changes between the
//!   same two batches.
//! - **Beside the serving batches**: copying another arrangement of the routed experts
//!   ([`WeightBinding::prepare_experts`], [`WeightBinding::start_experts`]), published at the
//!   Storage Server while requests go on; LoRA adapters.
//! - **The quota**: what the process holds on each device beside its pools and the Storage
//!   Server's storages, reserved in the GPU's quota ([`WeightBinding::reserve_serving`]).
//!
//! A weight is never written after it is published, by anyone. A commit changes which published
//! allocation an address maps: the graphs captured over that address stay valid, the mapping
//! stays read-only, and the allocation is the one a relaunch on the new expert order finds under
//! its own key.
//!
//! ## The KV planes' memory
//!
//! The buffer pool's tables say which units of a region's memory space a request holds; the
//! memory behind the units is the ranks' segments of the KV planes, which each rank creates in
//! its own context. Memory changes by whole segments, around the
//! tables' changes, and the head of the epoch's session states each change to the Storage Server,
//! since only the head knows when every rank that maps a region has made it. A region's ranks are
//! those of the worker groups that state it, which the segment operations name. The weight
//! binding is the ranks' side of each sequence:
//!
//! 1. **Release from segment `k` on**, for a region of another layout to grow into the memory:
//!    the schedulers `Resize` their regions below the first unit of segment `k`; the head sends
//!    `Withdraw` for each segment from `k` on, which takes its units out of the space's free
//!    ranges; then [`WeightBinding::release_segments`]: every rank of the region unmaps them and
//!    ends its retention, and the GPU's quota usage drops with the last rank. No start releases
//!    a segment: it creates only its regions' fewest before its warm-up and the rest once its
//!    graphs are instantiated.
//! 2. **Create given-back segments**, for a region to grow past the space's free ranges, up to
//!    one count of segments from the arena's first that every rank has room for
//!    ([`WeightBinding::fitting_segments`]): [`WeightBinding::grow_segments`]: every rank of the
//!    region creates the given-back segments before it again at their addresses and resets their
//!    units, and a rank a partly failed create left holding more gives back those past it, so
//!    every rank holds the same segments; the head sends `Grant` for each segment the ranks hold
//!    now beyond those the space held; then the schedulers `Resize` their regions into them.
//! 3. **Sleep**: the schedulers detach every owner and `Resize` every device region to nothing,
//!    having stored what the write policy keeps; the head withdraws every segment;
//!    [`WeightBinding::sleep`] releases them all and suspends the graph pools.
//! 4. **Wake**: [`WeightBinding::restore_graphs`] restores the graph pools; then, as a grow, every
//!    rank of a region creates the segments it gave back that its quota holds beside its warm
//!    process, which its start reserved, and the head grants them; the schedulers grow their
//!    regions.
//!
//! Each returns its ranks' segment tables ([`crate::storage::pool::info::CacheTable`]), whose
//! segment `i` holds the units from the sum of the units of the segments before it. An epoch switch
//! changes no plane: two epochs of one layout name the same regions and map the same segments, and
//! nothing of the cache is passed on or adopted.
//!
//! ## Ranks on other hosts
//!
//! A worker group may have ranks in the epoch's other main processes (`crate::executor::peers`).
//! The scheduler node's binding holds the links to them, each with the groups it holds ranks of,
//! and every operation that acts on ranks acts on theirs too: it hands the operation to this
//! process's ranks and sends it to each link that holds a rank it names
//! ([`DataOperation`]), which the peer runs on its own binding, then awaits every part and joins
//! the values. Segment tables are listed in rank order and must agree where the ranks create
//! segments; rooms are listed, and the segments that fit are the smallest over every rank;
//! reports and results are listed in rank order. A boundary operation is ordered against the
//! group's batches as this process's is: the schedulers are paused, and no batch travels to a
//! peer until it ended there. An expert redistribution's stages run on each process's own ranks
//! as the daemon's operations reach it ([`WeightBinding::on_peers`]), each keeping its own
//! replacement; its commit acts on every rank.

mod experts;
mod ledger;
mod mesh;
mod models;
mod segments;

pub(crate) use self::experts::WeightsUpdated;
pub(crate) use self::models::AddedWeights;
#[cfg(test)]
pub(crate) use self::segments::compute_temporary_host_table_parts;
pub(crate) use self::segments::{DualPoolSnapshot, PendingSegmentReleases};

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};

use self::ledger::QuotaLedger;
#[cfg(test)]
use self::ledger::ledger_unaccounted_step;
use self::mesh::{
    PeerMesh, both, collect_replies, collect_replies_fail_fast, expect_unit, joined_tables,
};
use crate::executor::messages::{
    AdapterReport, DataOperation, ExpertAllocation, OperatedReply, RankOperation, RankReports,
};
use crate::executor::peers::{PendingResponse, Remote, operated};
use crate::storage::client::{ReclaimGpuInfo, StorageClient, quota_limit};
use crate::storage::graph_pool::GraphPool;
use crate::storage::pool::KvStorage;
use crate::storage::pool::info::{CacheTable, DualLayout};
use crate::storage::reload::{Reload, paired};
use crate::storage::weights::WeightStore;
use crate::worker::completion::Status;
use platform::{DeviceId, Stream};
use proto::request::wire::{DeviceMemory, WeightLoad};
use service::lock;
use storage::runtime::GroupId;
use weights::MetaWeights;
use weights::WeightKey;

use crate::runner::Runner;
use crate::worker::{Error, Result, Worker};
use platform::Background;

/// The name [`WeightBinding::memory`] reports the planes of a device's KV regions under, beside the
/// pools of its allocators (`graph`, `scratch`, `resident`): the segments the ranks map of the
/// value and state planes, with the flags, scales and index keys beside them.
pub(crate) const KV_POOL: &str = "kv";

/// What a load of the served model reads: which checkpoint, which expert sits in which slot, the
/// drafts it serves, the rule it accepts them by and the drafter released apart that proposes
/// them, and the packages whose modules compute it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Target {
    /// The checkpoint's directory.
    pub checkpoint: PathBuf,
    /// The snapshot of the base release the checkpoint continues, whose components it omits;
    /// `None` for a checkpoint that holds every component.
    pub base: Option<PathBuf>,
    /// Each routed expert layer's logical expert ids in physical slot order, by module path. A
    /// layer this map does not name keeps the checkpoint's order.
    pub experts: BTreeMap<String, Vec<u32>>,
    /// Extra redundant physical expert slots per routed layer (`moe_config.redundant_experts`),
    /// fixed for the epoch so `PrepareExperts`/`CommitExperts` preserve fixed weight shapes.
    pub redundant_experts: u32,
    /// The tokens a step drafts (`speculative_config.num_speculative_tokens`): the model loads its
    /// drafter for drafts above zero, and a model whose state holds a window per request sizes
    /// it by them.
    pub drafts: u32,
    /// The rule by which the model accepts its drafts (`speculative_config.rejection_sample_method`,
    /// `draft_sample_method` and `synthetic_acceptance_length`): the model reads them when it
    /// opens, so a rule of its own is another load.
    pub rejection_sampling: (hlse::progress::Rule, hlse::progress::Drafting, Option<f32>),
    /// The directory of the drafter released as a checkpoint of its own
    /// (`speculative_config.model_dir`), which the checkpoint composes as its `drafter`
    /// component; `None` for a model that drafts with the drafter its own checkpoint carries.
    /// The model reads it when it opens, so another drafter is another load.
    pub drafter: Option<PathBuf>,
    /// The deployment's root package whose module's model the rank loads; `None` for the
    /// engine's own family. Shared with the generation's options, never copied
    /// (`proto::config::GraphOptions::package`).
    pub package: Option<Arc<proto::config::Package>>,
    /// The built-in packages of the same generation, whose module the rank's model registry
    /// layers `package`'s over, shared as `package` is.
    pub builtins: Arc<proto::config::Package>,
}

impl Target {
    /// What the ranks of a launch of `config` load: its checkpoint at its drafts, computed by its
    /// packages, with each routed layer's experts in the slots `experts` states.
    pub(crate) fn of(
        config: &proto::config::EngineConfig,
        experts: BTreeMap<String, Vec<u32>>,
    ) -> Self {
        Self {
            checkpoint: PathBuf::from(&config.model.model),
            base: config.model.base.as_ref().map(PathBuf::from),
            experts,
            redundant_experts: config.moe.redundant_experts,
            drafts: config.speculative.num_speculative_tokens(),
            rejection_sampling: (
                config.speculative.rejection_sample_method,
                config.speculative.draft_sample_method,
                config.speculative.synthetic_acceptance_length,
            ),
            drafter: config
                .speculative
                .drafter()
                .map(std::path::Path::to_path_buf),
            package: config.package.clone(),
            builtins: Arc::clone(&config.builtins),
        }
    }
}

/// How a rank loads its model: the model crates are the executable's, so this crate reaches them
/// through what the executable hands it.
pub(crate) trait ModelLoad: Send + Sync {
    /// Runs the model's load of `target` through `weights`, which every weight goes through: the
    /// rank's store, a store on the meta device that reads no payload, or a second load beside
    /// the weights that serve.
    ///
    /// # Errors
    ///
    /// Why the checkpoint cannot be this model's, as a sentence.
    fn load(
        &self,
        background: &Background,
        target: &Target,
        weights: &dyn weights::RetainedWeights,
    ) -> std::result::Result<(), String>;

    /// The model of `target`, loaded through `weights` as [`ModelLoad::load`] loads it: what a
    /// kernel generation of other drafts or another deployment module serves its shapes with,
    /// whether the rank serves a causal language model or a video pipeline.
    ///
    /// # Errors
    ///
    /// Why the checkpoint or module cannot be this model's, as a sentence.
    fn model(
        &self,
        background: &Background,
        target: &Target,
        weights: &dyn weights::RetainedWeights,
    ) -> std::result::Result<crate::runner::model::Model, String>;

    /// The routed expert layers this rank's model holds, by module path, each with the experts its
    /// router names. A model without routed experts states none.
    fn expert_layers(&self) -> BTreeMap<String, u32>;
}

/// The devices a release of segments freed memory on ([`WeightBinding::release_segments`]), per
/// process that holds ranks of its groups: this process's (`None`) and each peer's by its first
/// rank, as the CUDA ordinals of the devices of the ranks that gave segments back.
pub(crate) type Released = Vec<(Option<u32>, Vec<u32>)>;

/// What the weight binding holds of one rank: the owners of its device's storage, which the rank's
/// start opened, and the worker every change of them goes through.
pub(crate) struct Rank {
    /// The rank's number in its epoch.
    pub rank: u32,
    /// The host name the deployment's `worker_groups` places this rank on (`ranks::open::rank_host`),
    /// used to match per-host Storage Server part descriptors across multi-host deployments.
    pub host: String,
    /// The rank's worker. Weak, because the epoch's close joins the worker's thread and owns
    /// the last handle.
    pub worker: Weak<Worker>,
    /// The rank's device.
    pub device: DeviceId,
    /// The fraction of the device its epoch's quota of the GPU is limited to, which a
    /// reservation states with it (`WorkerGroupConfig::device_fraction`).
    pub fraction: f64,
    /// The rank's Storage Server client.
    pub client: Arc<StorageClient>,
    /// The weights the rank serves from, which a second load publishes beside.
    pub weights: Arc<WeightStore>,
    /// The rank's KV cache, on a rank that keeps one.
    pub cache: Option<Arc<Mutex<KvStorage>>>,
    /// The device's graph and resident pools.
    pub graphs: Arc<Mutex<GraphPool>>,
    /// A stream of the device that only the weight binding's control operations issue on: the
    /// resets of the units of segments created again.
    pub stream: Stream,
    /// Keeps this rank's private VMM and measurement-window accounting hook registered until the
    /// rank closes (multiplexed across co-resident epochs on the same GPU).
    pub _private: Option<Arc<crate::storage::client::AccountingGuard>>,
    /// How the rank loads its model.
    pub model: Arc<dyn ModelLoad>,
    /// The weights the rank serves, in its load's order, each with whether the model writes it
    /// after the load.
    pub serving: Vec<(WeightKey, bool)>,
    /// Whether the rank computes encoder outputs, which the identity of its group's encoding
    /// ranks' weights keys ([`encoder_identities`]).
    pub encodes: bool,
}

/// One bound rank inside [`WeightBinding`]: identity and resource handles (`rank`, `worker`,
/// `device`, `client`, `weights`, `cache`, `graphs`, `stream`, `model`, `encodes`) are immutable
/// for the binding's lifetime and read lock-free so concurrent RPCs, CUDA queries
/// (`cuMemGetInfo_v2`), and cache operations never serialize behind a per-rank mutex. Only the two
/// rarely mutated fields (`fraction_bits` via atomics and `serving` via its own mutex) support
/// concurrent updates.
pub(super) struct BoundRank {
    pub(super) rank: u32,
    pub(super) host: String,
    pub(super) worker: Weak<Worker>,
    pub(super) device: DeviceId,
    gpu_uuid: OnceLock<[u8; 16]>,
    fraction_bits: AtomicU64,
    pub(super) client: Arc<StorageClient>,
    pub(super) weights: Arc<WeightStore>,
    pub(super) cache: Option<Arc<Mutex<KvStorage>>>,
    /// Immutable per-rank VMM serialization gate cached from `cache` at construction so
    /// `WeightBinding::vmm_gates` never locks `Mutex<KvStorage>`.
    pub(super) vmm_gate: Option<Arc<Mutex<()>>>,
    /// Immutable `(ro_region, rw_region)` pair cached from `cache` at construction for `"always"`
    /// dual-arena caches so read-only dual-pool snapshots check ownership lock-free.
    pub(super) dual_regions: Option<(u8, u8)>,
    pub(super) graphs: Arc<Mutex<GraphPool>>,
    pub(super) stream: Stream,
    pub(super) _private: Option<Arc<crate::storage::client::AccountingGuard>>,
    pub(super) model: Arc<dyn ModelLoad>,
    pub(super) serving: Mutex<Vec<(WeightKey, bool)>>,
    pub(super) encodes: bool,
}

impl BoundRank {
    fn from_rank(rank: Rank) -> Self {
        let (vmm_gate, dual_regions) = rank
            .cache
            .as_ref()
            .map(|cache| {
                let guard = lock(cache);
                (Some(guard.vmm_gate()), guard.dual_region_pair())
            })
            .unwrap_or((None, None));
        Self {
            rank: rank.rank,
            host: rank.host,
            worker: rank.worker,
            device: rank.device,
            gpu_uuid: OnceLock::new(),
            fraction_bits: AtomicU64::new(rank.fraction.to_bits()),
            client: rank.client,
            weights: rank.weights,
            cache: rank.cache,
            vmm_gate,
            dual_regions,
            graphs: rank.graphs,
            stream: rank.stream,
            _private: rank._private,
            model: rank.model,
            serving: Mutex::new(rank.serving),
            encodes: rank.encodes,
        }
    }

    /// Returns this rank's worker group id while its worker is live.
    pub(super) fn group(&self) -> Option<GroupId> {
        self.worker.upgrade().map(|worker| worker.group())
    }

    /// Whether `region` is either subregion (`ro` or `rw`) of this rank's dual-arena cache.
    pub(super) fn owns_dual_region(&self, region: u8) -> bool {
        self.dual_regions
            .is_some_and(|(ro, rw)| ro == region || rw == region)
    }

    /// The rank's worker, until the epoch closed it.
    pub(super) fn worker(&self) -> Result<Arc<Worker>> {
        self.worker
            .upgrade()
            .ok_or(Error::State("the rank's worker has closed"))
    }

    /// Whether the rank is one of the worker groups `groups`, as its worker's block tables
    /// number its group in the session. A rank whose worker closed is of none.
    pub(super) fn of(&self, groups: &[GroupId]) -> bool {
        self.worker
            .upgrade()
            .is_some_and(|worker| groups.contains(&worker.group()))
    }

    /// Cached 16-byte GPU UUID of `self.device`, populated lazily on first query so repeated room
    /// and locality checks do not repeat `cuDeviceGetUuid` driver calls.
    pub(super) fn device_uuid(&self) -> Result<[u8; 16]> {
        if let Some(&uuid) = self.gpu_uuid.get() {
            return Ok(uuid);
        }
        let uuid = self.device.uuid()?.0;
        let _ = self.gpu_uuid.set(uuid);
        Ok(uuid)
    }

    /// The rank's current GPU quota share (`WorkerGroupConfig::device_fraction`).
    pub(super) fn fraction(&self) -> f64 {
        f64::from_bits(self.fraction_bits.load(Ordering::Acquire))
    }

    /// Updates the rank's GPU quota share atomically.
    pub(super) fn set_fraction(&self, fraction: f64) {
        self.fraction_bits
            .store(fraction.to_bits(), Ordering::Release);
    }
}

/// What a control operation computes on one rank: called on the rank's worker thread with its
/// runners, once the device has passed everything they issued.
type HostWork<T> = Box<dyn FnOnce(&mut [Box<dyn Runner>]) -> Result<T> + Send>;
type FencedWork<T> =
    Box<dyn FnOnce(platform::Event<platform::Pending>, &mut [Box<dyn Runner>]) -> Result<T> + Send>;
type QuiescedWork<T> = Box<
    dyn FnOnce(&Background, Option<&platform::Quiet>, &mut [Box<dyn Runner>]) -> Result<T> + Send,
>;

/// Agreed local dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)`.
pub(super) type DualPoolUnits = (u32, u32, u32, u32);

/// Agreed local multi-rank dual-arena snapshot for one `(GroupId, region)`: both the shared pool
/// unit capacities and this region's authoritative [`DualLayout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PublishedDualEntry {
    pub(super) units: DualPoolUnits,
    pub(super) layout: DualLayout,
}

/// Published multi-rank dual-arena snapshots indexed by `(GroupId, region)`.
pub(super) type PublishedDualPools = BTreeMap<(GroupId, u8), PublishedDualEntry>;

/// What a segment decision reads of one rank whose KV planes are split: its GPU's identity, its
/// device's room, its segment table, and the device bytes one unit of its planes takes, which a
/// unit's release gives back.
type SegmentFacts = ([u8; 16], Room, CacheTable, u64);

/// One rank's share of a replacement: which weights it moves, and what that takes.
struct Share {
    /// Each weight that serves with the weight that takes its place.
    pairs: Vec<(WeightKey, WeightKey)>,
    /// The target's load, in order: the rank's serving order once the replacement is in place.
    order: Vec<(WeightKey, bool)>,
    /// Device bytes the replacements take beside the weights that serve.
    bytes: u64,
}

/// A load of another expert order on every rank of this process, from its pairing to the
/// boundary that puts it in place, or to its discard.
pub(crate) struct Replacement {
    target: Target,
    ranks: Vec<Share>,
    /// Whether the new weights are published yet, so a discard knows what there is to release.
    loaded: bool,
}

pub(crate) use crate::storage::capacity::Room;

/// Model target, candidate draft loads, expert redistribution, LoRA adapters, and poisoning
/// state owned by [`WeightBinding`].
struct ModelStore {
    /// What the ranks serve now.
    target: Mutex<Target>,
    /// The models a kernel generation of other drafts loaded on the ranks, until its commit or
    /// its release ([`models`]).
    drafting: Mutex<Option<models::Drafting>>,
    experts: Mutex<Option<Experts>>,
    /// Signalled when copies that ran leave [`Experts::Copying`], which an abort waits on: the
    /// copies own their storage until they end.
    experts_copied: Condvar,
    /// Each rank's adapters, by the slot the daemon assigned.
    adapters: Mutex<BTreeMap<u32, Vec<Adapter>>>,
    /// A mapping change failed part of the way: the rank's weights are no one checkpoint's, and
    /// the epoch ends rather than computing with them.
    poisoned: Mutex<Option<String>>,
    /// How many times a rank's model was opened for a kernel generation, over meta weights
    /// ([`WeightBinding::meta_models`]) or on the device ([`WeightBinding::load_models`]).
    opens: AtomicU64,
}

impl ModelStore {
    fn new(target: Target) -> Self {
        Self {
            target: Mutex::new(target),
            drafting: Mutex::new(None),
            experts: Mutex::new(None),
            experts_copied: Condvar::new(),
            adapters: Mutex::new(BTreeMap::new()),
            poisoned: Mutex::new(None),
            opens: AtomicU64::new(0),
        }
    }
}

/// The weight binding of one process: composes per-rank state with orthogonal sub-domains
/// (`PeerMesh`, `ModelStore`, `QuotaLedger`) and graph-pool suspend/restore flags so each lock
/// domain stays isolated.
pub(crate) struct WeightBinding {
    ranks: Vec<BoundRank>,
    mesh: PeerMesh,
    models: ModelStore,
    /// Whether the graph pools are suspended, which only a restore reverses.
    graphs_suspended: AtomicBool,
    /// The weights changed while the graph pools were suspended: what the runners derive from
    /// them is computed in the pools, so the restore recomputes it.
    derived_stale: AtomicBool,
    ledger: QuotaLedger,
    /// Process-wide shared registry of host parts (permanent and switch-time) inherited from
    /// [`crate::process::control::host::EpochContext`], so co-resident epochs share a single
    /// portable mapping/registration per `(deployment, region, part)` and dead slots prune cleanly
    /// on [`Self::detach_temporary_host_parts`].
    switch_host_parts: Arc<crate::storage::pool::host_pages::HostParts>,
    /// Strictly monotonic mirror-snapshot sequence serializing dual-arena pool observations and
    /// VMM transitions (`dual_pool_units_versioned`, `map_free_segments_versioned`,
    /// `migrate_dual_segments_versioned`) so out-of-order messages cannot overwrite newer
    /// scheduler mirror state.
    dual_mirror_seq: Mutex<u64>,
    /// Last agreed local multi-rank dual-arena pool snapshot `(ro_units, rw_units, free_units,
    /// seg_units)` per `(GroupId, region)`.
    ///
    /// Leaf mutex strictly below `vmm_gates` and `Mutex<KvStorage>`, held only for O(1) map reads
    /// or writes and never across VMM syscalls or peer RPCs. Published atomically while `vmm_gates`
    /// are still held at the end of every local multi-rank VMM write (and invalidated on failure or
    /// rank disagreement) so read-only `dual_pool_units_here` never stalls behind hundreds of
    /// milliseconds of VMM work while still guaranteeing zero torn multi-rank reads.
    published_dual_pool: Mutex<PublishedDualPools>,
    /// Per-group structural locks serializing dual-arena snapshots and mutations on each worker
    /// group independently ([`Self::restructuring_groups`], [`Self::restructuring`]). Stored in
    /// strictly ascending [`GroupId`] order and always acquired in that order so disjoint DP
    /// groups execute concurrently without false sharing or deadlock.
    restructure: Vec<(GroupId, Mutex<()>)>,
    /// Fallback structural lock when an epoch carries no local or remote groups.
    restructure_fallback: Mutex<()>,
}

/// The held structural lock(s) on one or more worker groups' dual arenas
/// ([`WeightBinding::restructuring_groups`], [`WeightBinding::restructuring`]).
///
/// A structural operation reads the arena's state across every host ([`WeightBinding::dual_layout`]
/// and the other agreed snapshots) and then changes it host by host. Two such operations on the
/// same worker group that interleave would let one read the arena while the other has changed it
/// on some hosts and not yet on the others, which the agreement check reports as hosts that
/// disagree; so each takes its snapshot and makes the changes that depend on it while holding the
/// group lock(s). Operations on disjoint worker groups (such as independent DP ranks) acquire
/// disjoint group locks and run in parallel.
///
/// A wait on a scheduler that lasts until running requests let their pages go (a `Bound`), as
/// well as out-of-lock `cuMemUnmap`, `cuMemRelease`, and Storage Server retention teardown
/// ([`PendingSegmentReleases`]), must not hold the lock: waits run in [`Self::unlocked`] and
/// deferred segment teardown finishes after dropping the guard.
///
/// Lock order: only the process that holds the schedulers (the session's head) takes these locks,
/// always in strictly ascending [`GroupId`] order and before any rank's `vmm_gate` or cache lock.
/// A peer process runs the operations the head sends it on its own ranks without taking its own
/// structural lock, so two hosts never wait on each other's lock; when the link to a peer closes,
/// the head's request returns an error and the guards are released as the operation returns.
pub(crate) struct Restructuring<'a> {
    locks: Vec<&'a Mutex<()>>,
    guards: Vec<MutexGuard<'a, ()>>,
}

impl<'a> Restructuring<'a> {
    fn acquire(locks: Vec<&'a Mutex<()>>) -> Self {
        let mut guards = Vec::with_capacity(locks.len());
        for mutex in &locks {
            guards.push(lock(mutex));
        }
        Self { locks, guards }
    }

    /// Runs `wait` without the lock(s) and takes them again in ascending [`GroupId`] order before
    /// returning `wait`'s value. The caller's snapshots of the arena are stale afterwards: other
    /// structural operations may have run during `wait`.
    pub(crate) fn unlocked<T>(&mut self, wait: impl FnOnce() -> T) -> T {
        self.guards.clear();
        let value = wait();
        for mutex in &self.locks {
            self.guards.push(lock(mutex));
        }
        value
    }
}

/// An expert redistribution between its pairing and its commit.
enum Experts {
    /// The weights are paired, and the copies wait to start.
    Paired(Replacement),
    /// The copies run beside the serving batches, on the thread of the operation that started
    /// them ([`WeightBinding::start_experts`]), which holds their storage; `aborted` once an
    /// abort came while they ran, which the copier responds by discarding what it copied.
    Copying { aborted: bool },
    /// The copies completed, and the new weights wait for the common boundary.
    Ready(Replacement),
}

/// The file of a PEFT adapter directory that holds its tensors, beside its `adapter_config.json`:
/// the directory a `load_lora_adapter` request names is one, as vLLM's endpoint reads it.
const PEFT_ADAPTER_FILE: &str = "adapter_model.safetensors";

/// What a rank holds of a loaded LoRA adapter: its tensors, published and mapped read-only.
struct Adapter {
    /// The store that maps the adapter's tensors, which lives as long as they are lent.
    store: WeightStore,
    /// The adapter's weights, which an unload ends the retention of.
    keys: Vec<WeightKey>,
    /// Each tensor by its name in the adapter's file. Nothing reads them until a kernel package
    /// of the epoch does; a slot's tensors are what such a package is passed.
    tensors: BTreeMap<String, weights::Tensor>,
}

fn rejected(what: &str, error: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("{what}: {error}"))
}

/// The digest a set of weights is known by, from `names`, each weight's name (its key's text) in
/// their load's order: what roots the prefix hash chains of the pages computed with them, so a
/// page of another checkpoint never matches.
pub(crate) fn identity_of(names: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    let mut digest = ::storage::key::Digest::new(b"hlse-weights-identity");
    for name in names {
        digest.text(name.as_ref());
    }
    ::storage::Key(digest.finish()).hex()
}

/// What one rank serves, as the identities of the deployment's weights are computed from it: its
/// worker group, whether it computes encoder outputs, and the names of its weights in its load's
/// order.
pub(crate) type Served = (GroupId, bool, Vec<String>);

/// What `rank`, of worker group `group`, serves: its weights' names in their load's order.
pub(crate) fn served(group: GroupId, encodes: bool, weights: &[(WeightKey, bool)]) -> Served {
    let names = weights.iter().map(|(key, _)| key.to_string()).collect();
    (group, encodes, names)
}

/// The identity of the weights that compute each worker group's encoder outputs
/// (`Capacity::encoder_identity`), from `ranks`, what every rank of the deployment serves in rank
/// order: per group, in the order of its first encoding rank, the identity of its encoding ranks'
/// weights in rank order ([`identity_of`]), as the rank start states it.
pub(crate) fn encoder_identities(ranks: &[Served]) -> Vec<(GroupId, String)> {
    let mut groups: Vec<(GroupId, Vec<&str>)> = Vec::new();
    for (group, _, names) in ranks.iter().filter(|(_, encodes, _)| *encodes) {
        let names = names.iter().map(String::as_str);
        match groups.iter_mut().find(|(id, _)| id == group) {
            Some((_, held)) => held.extend(names),
            None => groups.push((*group, names.collect())),
        }
    }

    groups
        .into_iter()
        .map(|(group, names)| (group, identity_of(names)))
        .collect()
}

/// The identity the pages of every rank of the deployment are keyed by: of the weights of
/// `ranks`, every rank's in rank order ([`identity_of`]).
pub(crate) fn page_identity(ranks: &[Served]) -> String {
    identity_of(ranks.iter().flat_map(|(_, _, names)| names))
}

/// Refuses `tables`, every rank's segment table of the regions an operation created segments
/// of, when two ranks hold different tables: the head grants a segment once every rank that
/// maps its region holds it, which only tables that agree state.
fn agreed(tables: &[Option<CacheTable>]) -> Result<()> {
    let mut held = tables.iter().flatten();
    let Some(first) = held.next() else {
        return Ok(());
    };
    match held.find(|table| *table != first) {
        Some(other) => Err(Error::Invariant(format!(
            "the ranks of one region hold different segment tables: {first:?} and {other:?}"
        ))),
        None => Ok(()),
    }
}

/// The share `fractions` states for rank `rank`.
fn share(fractions: &BTreeMap<u32, f64>, rank: u32) -> Result<f64> {
    fractions
        .get(&rank)
        .copied()
        .ok_or_else(|| Error::Invalid(format!("the shares of the GPUs name no rank {rank}")))
}

/// The room `rank`'s device has ([`Room::of`]).
fn room_of(rank: &BoundRank) -> Result<Room> {
    let (quota, _) = rank.client.usage(rank.device)?;
    let slab_free = rank.client.runtime().map_or(0, |runtime| {
        runtime.slab_pool().stats(rank.device).free_bytes
    });
    let free = rank.device.memory_info()?.free.saturating_add(slab_free);

    Ok(Room::of(&quota, free, rank.client.epoch()))
}

/// The room `rank`'s KV cache may take on its device ([`room_of`]).
fn cache_room(rank: &BoundRank) -> Result<Room> {
    room_of(rank)
}

/// What `cache`'s memory of the device region `region` is made of and how many of its segments
/// exist: its KV planes (`KvStorage::segment_table`); none for memory that
/// is not split or a region that is none of the cache's.
fn segment_table(cache: &KvStorage, region: u8) -> Option<CacheTable> {
    cache.segment_table(region).map(|(table, _)| table)
}

/// Publishes the bytes `cache` maps on the device to the rank's KV gauge `gauge` ([`Gauge`]),
/// after a change of the cache's segments.
fn publish(gauge: Option<&AtomicU64>, cache: &KvStorage) {
    if let Some(gauge) = gauge {
        // A gauge: the value is read alone, and orders no other memory.
        gauge.store(cache.mapped_bytes(), Ordering::Relaxed);
    }
}

/// One rank's second load of `target` through `weights`, beside the weights of `serving`: it
/// publishes what changed and returns the load's order. `host` is the rank's place among the
/// process's ranks and its share of their meeting, which computes the host's copy manifest the
/// ranks derive their weights from. A load that fails leaves the store with no load in progress;
/// what it published is the discard's to release.
fn reload(
    background: &Background,
    model: &dyn ModelLoad,
    weights: &WeightStore,
    serving: &[(WeightKey, bool)],
    target: &Target,
    host: (usize, crate::storage::derive::host::HostShare),
) -> Result<Vec<(WeightKey, bool)>> {
    // The weights of the target that copies of what the host's GPUs retain give whole (an
    // expert this rank does not hold, from the peer GPU that does) are derived on this rank's
    // GPU before the load, which then maps them; the rest it rearranges or reads.
    let meta = MetaWeights::new();
    model
        .load(background, target, &meta)
        .map_err(Error::Invalid)?;
    let derived =
        crate::storage::derive::derive(background, weights, &meta.into_loads(), &[], host)?;
    if derived.derived > 0 {
        tracing::info!(
            device = %weights.device(),
            derived = derived.derived,
            derived_bytes = derived.bytes,
            "the reload derived weights from the copies the host's GPUs retain"
        );
    }

    let load = Reload::new(background, weights, serving)?;
    let loaded = match model.load(background, target, &load) {
        Ok(()) => load.finish(),
        Err(refusal) => Err(Error::Invalid(refusal)),
    };

    if loaded.is_err() {
        weights.abandon();
    }
    loaded
}

impl WeightBinding {
    /// Whether any bound rank carries a resident host `DeviceRuntime`.
    pub(crate) fn has_runtime(&self) -> bool {
        self.ranks
            .iter()
            .any(|rank| rank.client.runtime().is_some())
    }

    /// Aborts every bound rank's worker `StorageClient` transport so background jobs parked on
    /// Storage Server allocation RPCs unwind immediately before teardown drops this binding.
    pub(crate) fn abort_rank_storage(&self) {
        for rank in &self.ranks {
            rank.client.abort_transport();
        }
    }

    /// The weight binding over `ranks`, which serve `target`, and the ranks of the peers behind
    /// `remotes`, the links to the epoch's other main processes with the worker groups each holds
    /// ranks of, in the order of their first ranks.
    pub(crate) fn new(
        ranks: Vec<Rank>,
        target: Target,
        remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
    ) -> Self {
        let ledger = QuotaLedger::new(&ranks);
        let bound_ranks: Vec<BoundRank> = ranks.into_iter().map(BoundRank::from_rank).collect();
        let mesh = PeerMesh::new(remotes);
        let mut group_ids: Vec<GroupId> = bound_ranks
            .iter()
            .filter_map(|rank| rank.worker.upgrade().map(|worker| worker.group()))
            .chain(mesh.groups())
            .collect();
        group_ids.sort_unstable();
        group_ids.dedup();
        let restructure = group_ids
            .into_iter()
            .map(|group| (group, Mutex::new(())))
            .collect();
        let binding = Self {
            ranks: bound_ranks,
            mesh,
            models: ModelStore::new(target),
            graphs_suspended: AtomicBool::new(false),
            derived_stale: AtomicBool::new(false),
            ledger,
            switch_host_parts: crate::process::control::host::EpochContext::current()
                .shared_host_parts(),
            dual_mirror_seq: Mutex::new(0),
            published_dual_pool: Mutex::new(BTreeMap::new()),
            restructure,
            restructure_fallback: Mutex::new(()),
        };
        binding.publish_dual_pool_for_ranks(None, None);
        binding
    }

    /// Takes the structural lock(s) for `groups` in strictly ascending [`GroupId`] order,
    /// allowing concurrent structural operations on disjoint worker groups (such as independent
    /// DP ranks) to run in parallel without false sharing.
    pub(crate) fn restructuring_groups(&self, groups: &[GroupId]) -> Restructuring<'_> {
        if self.restructure.is_empty() {
            return Restructuring::acquire(vec![&self.restructure_fallback]);
        }
        let locks: Vec<&Mutex<()>> = self
            .restructure
            .iter()
            .filter_map(|(group, mutex)| groups.contains(group).then_some(mutex))
            .collect();
        if locks.is_empty() {
            return self.restructuring();
        }
        Restructuring::acquire(locks)
    }

    /// Process-wide shared host-part registry inherited from [`EpochContext`].
    pub(crate) fn host_parts(&self) -> &Arc<crate::storage::pool::host_pages::HostParts> {
        &self.switch_host_parts
    }

    /// Takes the structural locks of every worker group in the epoch in ascending [`GroupId`]
    /// order ([`Restructuring`]).
    pub(crate) fn restructuring(&self) -> Restructuring<'_> {
        if self.restructure.is_empty() {
            return Restructuring::acquire(vec![&self.restructure_fallback]);
        }
        let locks = self.restructure.iter().map(|(_, mutex)| mutex).collect();
        Restructuring::acquire(locks)
    }

    /// Sorted, deduplicated worker groups whose local or peer ranks may reside on `gpu`.
    /// When `gpu` is non-local on a multi-host epoch and not yet cached in `peer_gpus`, returns
    /// all peer groups conservatively so overlapping regions still share the same per-group lock.
    /// Returns empty only in rankless test harnesses (which fall back to whole-epoch locking).
    pub(crate) fn groups_on_gpu(&self, gpu: [u8; 16]) -> Vec<GroupId> {
        let mut groups = BTreeSet::new();
        for rank in &self.ranks {
            if rank.device_uuid().is_ok_and(|uuid| uuid == gpu)
                && let Some(worker) = rank.worker.upgrade()
            {
                groups.insert(worker.group());
            }
        }
        let peer_groups = self.mesh.peer_gpu_groups(gpu);
        if !peer_groups.is_empty() {
            groups.extend(peer_groups);
        } else if groups.is_empty() && !self.mesh.is_empty() {
            groups.extend(self.mesh.groups());
        }
        groups.into_iter().collect()
    }

    /// How many times a rank's model was opened for a kernel generation since the binding was
    /// made: what a generation update counts its opens by.
    pub(crate) fn opens(&self) -> u64 {
        self.models.opens.load(Ordering::Relaxed)
    }

    /// Counts one open of a rank's model for a kernel generation ([`Self::opens`]).
    fn count_open(&self) {
        self.models.opens.fetch_add(1, Ordering::Relaxed);
    }

    /// The KV gauge of rank `index`, on a rank that keeps a cache.
    fn kv_gauge(&self, index: usize) -> Option<Arc<AtomicU64>> {
        self.ledger.kv_gauge(index)
    }

    /// Submits a per-rank worker control job across every rank of `groups` (or every rank for
    /// `None`) before waiting on any rank, returning each rank's value in rank order once every
    /// rank's job has ended.
    fn collect_ranks<T: Send + 'static>(
        &self,
        groups: Option<&[GroupId]>,
        submit: impl Fn(
            usize,
            &BoundRank,
        ) -> (
            Result<crate::worker::completion::Submission>,
            crossbeam_channel::Receiver<T>,
        ),
    ) -> Result<Vec<T>> {
        // Every rank's operation is passed on before any is waited for.
        let mut submitted = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            if let Some(groups) = groups
                && !rank.of(groups)
            {
                continue;
            }
            submitted.push(submit(index, rank));
        }

        // A failure is reported once every operation has ended, so the caller acts on it with
        // nothing of the change still running on any device.
        let mut values = Vec::with_capacity(submitted.len());
        let mut failure = None;
        for (submission, produced) in submitted {
            let ended = submission.and_then(|submission| match submission.wait() {
                Status::Success(_) => produced
                    .recv()
                    .map_err(|_| Error::State("a control operation ended without its value")),
                Status::Failed(fault) => Err(Error::Shared(fault)),
                Status::Cancelled => Err(Error::State(
                    "the rank's worker closed before it ran the operation",
                )),
            });

            match ended {
                Ok(value) => values.push(value),
                Err(error) => {
                    crate::error::merge_error(&mut failure, error);
                }
            }
        }

        match failure {
            Some(error) => Err(error),
            None => Ok(values),
        }
    }

    /// Runs a pure host-state operation on every rank's worker with zero GPU synchronization and
    /// no `&Background` capability.
    fn each_host<T: Send + 'static>(
        &self,
        label: &str,
        work: impl Fn(usize, &BoundRank) -> HostWork<T>,
    ) -> Result<Vec<T>> {
        self.collect_ranks(None, |index, rank| {
            let work = work(index, rank);
            let (value, produced) = crossbeam_channel::bounded(1);
            let submission = rank.worker().and_then(|worker| {
                worker.host(
                    format!("{label} on rank {}", rank.rank),
                    Box::new(move |runners: &mut [Box<dyn Runner>]| {
                        let _ = value.send(work(runners)?);
                        Ok(())
                    }),
                )
            });
            (submission, produced)
        })
    }

    /// Runs a non-blocking fenced control operation on every rank's worker: flushes pending device
    /// page-table writes, records a non-blocking [`platform::fence_streams`], and hands the combined
    /// `Event<Pending>` to `work` with no `&Background` capability so the worker immediately
    /// resumes online batches while the caller awaits GPU completion off-worker.
    fn each_fenced<T: Send + 'static>(
        &self,
        label: &str,
        work: impl Fn(usize, &BoundRank) -> FencedWork<T>,
    ) -> Result<Vec<T>> {
        self.each_of_fenced(None, label, work)
    }

    /// Runs a non-blocking fenced control operation on each rank of `groups` (every rank for
    /// `None`), returning each rank's value in rank order without blocking the serving worker on
    /// `cuEventSynchronize`.
    fn each_of_fenced<T: Send + 'static>(
        &self,
        groups: Option<&[GroupId]>,
        label: &str,
        work: impl Fn(usize, &BoundRank) -> FencedWork<T>,
    ) -> Result<Vec<T>> {
        self.collect_ranks(groups, |index, rank| {
            let work = work(index, rank);
            let (value, produced) = crossbeam_channel::bounded(1);
            let submission = rank.worker().and_then(|worker| {
                worker.fence(
                    format!("{label} on rank {}", rank.rank),
                    Box::new(
                        move |fence: platform::Event<platform::Pending>,
                              runners: &mut [Box<dyn Runner>]| {
                            let _ = value.send(work(fence, runners)?);
                            Ok(())
                        },
                    ),
                )
            });
            (submission, produced)
        })
    }

    /// Runs an exclusive quiesced operation on every rank's worker (passing `&Background` and the
    /// already-observed `Option<&platform::Quiet>`), strictly for in-place VA mutations where no
    /// online batch may launch until the mutation completes.
    fn each_quiesced<T: Send + 'static>(
        &self,
        label: &str,
        work: impl Fn(usize, &BoundRank) -> QuiescedWork<T>,
    ) -> Result<Vec<T>> {
        self.collect_ranks(None, |index, rank| {
            let work = work(index, rank);
            let (value, produced) = crossbeam_channel::bounded(1);
            let submission = rank.worker().and_then(|worker| {
                worker.control(
                    format!("{label} on rank {}", rank.rank),
                    Box::new(
                        move |background: &Background,
                              quiet: Option<&platform::Quiet>,
                              runners: &mut [Box<dyn Runner>]| {
                            // A weight binding that stopped waiting has nothing to be told.
                            let _ = value.send(work(background, quiet, runners)?);
                            Ok(())
                        },
                    ),
                )
            });
            (submission, produced)
        })
    }

    /// Sends `operation` to every peer link that holds a rank of `groups`, or to every link for
    /// `None`, before anything of this process's part is waited for, and returns where each
    /// responds with the link's first rank, in link order.
    ///
    /// # Errors
    ///
    /// A link that is lost.
    fn ask_peers(
        &self,
        groups: Option<&[GroupId]>,
        operation: impl Fn() -> DataOperation,
    ) -> Result<Vec<(u32, PendingResponse)>> {
        self.mesh.ask_peers(groups, operation)
    }

    /// The bytes each GPU's quota limit falls by when every rank's share of its GPU becomes
    /// `fractions`'s, by the rank's number, of this process's ranks then every peer's: the room
    /// the KV cache must leave on the GPU ([`cache_room`]) before the lower limit is reserved
    /// under ([`Self::set_fractions`]). A GPU whose share does not fall is not named.
    ///
    /// # Errors
    ///
    /// When a rank's device cannot be read, here or on a peer's host, or `fractions` names no
    /// share for a rank.
    pub(crate) fn lowered_limits(
        &self,
        fractions: &BTreeMap<u32, f64>,
    ) -> Result<BTreeMap<[u8; 16], u64>> {
        let responses = self.ask_peers(None, || DataOperation::LoweredLimits {
            fractions: fractions.clone(),
        })?;
        let here = self.lowered_here(fractions);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::LoweredLimits(limits) => Ok(limits),
            other => Err(other),
        });
        let (mut lowered, peers) = both(here, peers)?;
        for peer in peers {
            for (gpu, bytes) in peer {
                let held = lowered.entry(gpu).or_insert(0);
                *held = (*held).max(bytes);
            }
        }
        Ok(lowered)
    }

    /// [`Self::lowered_limits`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// As [`Self::lowered_limits`].
    pub(super) fn lowered_here(
        &self,
        fractions: &BTreeMap<u32, f64>,
    ) -> Result<BTreeMap<[u8; 16], u64>> {
        let mut lowered = BTreeMap::new();
        for rank in &self.ranks {
            let fraction = share(fractions, rank.rank)?;
            let total = rank.device.memory_info()?.total;
            let fall =
                quota_limit(total, rank.fraction()).saturating_sub(quota_limit(total, fraction));
            if fall > 0 {
                lowered.insert(rank.device_uuid()?, fall);
            }
        }
        Ok(lowered)
    }

    /// Every rank's share of its GPU from now on, `fractions`'s by the rank's number, this
    /// process's ranks then every peer's: each rank's reservation and its graph pools'
    /// reservations restate the limit, which the Storage Server holds the GPU's quota to. The
    /// caller gave back first what the lower limit leaves no room for ([`Self::lowered_limits`]).
    ///
    /// # Errors
    ///
    /// The quota's refusal of a rank's reservation under the new limit, or a rank whose device
    /// cannot be read, here or on a peer's host.
    pub(crate) fn set_fractions(&self, fractions: &BTreeMap<u32, f64>) -> Result<()> {
        self.mesh.run_with_undo(
            None,
            (
                || DataOperation::SetFractions {
                    fractions: fractions.clone(),
                },
                |reply| match reply {
                    OperatedReply::PreviousFractions(prev) => Ok(prev),
                    other => Err(other),
                },
            ),
            || self.set_fractions_here(fractions),
            |_, _| Ok(()),
            (
                |prev_local: &Vec<_>| self.rollback_fractions_here(prev_local),
                |prev_peer: &BTreeMap<u32, f64>| {
                    Ok((!prev_peer.is_empty())
                        .then(|| DataOperation::SetFractions {
                            fractions: prev_peer.clone(),
                        })
                        .into_iter()
                        .collect())
                },
            ),
        )?;
        Ok(())
    }

    /// [`Self::set_fractions`] of this process's ranks. Validates all local rank entries before
    /// mutating any rank, commits each Storage Server quota reservation before updating local
    /// state, and rolls back previously updated local ranks if any later rank fails.
    ///
    /// # Errors
    ///
    /// As [`Self::set_fractions`].
    pub(super) fn set_fractions_here(
        &self,
        fractions: &BTreeMap<u32, f64>,
    ) -> Result<Vec<(usize, f64, u64, u64)>> {
        let mut plan = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            let new_fraction = share(fractions, rank.rank)?.min(1.0);
            let old_fraction = rank.fraction();
            let total = rank.device.memory_info()?.total;
            let old_limit = quota_limit(total, old_fraction);
            let new_limit = quota_limit(total, new_fraction);
            plan.push((
                index,
                old_fraction,
                new_fraction,
                total,
                old_limit,
                new_limit,
            ));
        }

        let mut applied = Vec::with_capacity(plan.len());
        for (index, old_fraction, new_fraction, total, old_limit, new_limit) in plan {
            let rank = &self.ranks[index];
            // Restate the quota limit without touching `Item::Process` on the main rank
            // connection (the dedicated window connection owns `Item::Process`).
            if let Err(error) = rank
                .client
                .reserve(rank.device, total, new_limit, Vec::new())
            {
                let _ = self.rollback_fractions_here(&applied);
                return Err(error);
            }
            rank.set_fraction(new_fraction);
            lock(&rank.graphs).set_limit(new_limit);
            applied.push((index, old_fraction, total, old_limit));
        }
        Ok(applied)
    }

    /// Reverts local rank fractions, graph-pool limits, and Storage Server quota reservations
    /// recorded by [`Self::set_fractions_here`] after a local or peer failure.
    fn rollback_fractions_here(&self, applied: &[(usize, f64, u64, u64)]) -> Result<()> {
        let mut first = Ok(());
        for &(index, old_fraction, total, old_limit) in applied.iter().rev() {
            let rank = &self.ranks[index];
            rank.set_fraction(old_fraction);
            lock(&rank.graphs).set_limit(old_limit);
            if let Err(error) = rank
                .client
                .reserve(rank.device, total, old_limit, Vec::new())
                && first.is_ok()
            {
                first = Err(error);
            }
        }
        first
    }

    /// Runs `operation`, which the daemon commands on every rank, on every peer's ranks
    /// (`crate::process::operations::on_ranks` runs it on this process's), and returns each
    /// peer's reports, in rank order.
    ///
    /// # Errors
    ///
    /// The first peer's failure.
    pub(crate) fn on_peers(&self, operation: &RankOperation) -> Result<Vec<RankReports>> {
        let responses = self.ask_peers(None, || DataOperation::Rank(operation.clone()))?;
        collect_replies(responses, |reply| match reply {
            OperatedReply::Rank(reports) => Ok(reports),
            other => Err(other),
        })
    }

    /// Reserves what each rank's process holds beside its pools and the Storage Server's storages
    /// in its device's quota, as the ranks start to serve, the peers' ranks in their processes;
    /// [`Self::reserve_here`] is this process's part.
    ///
    /// # Errors
    ///
    /// As [`Self::reserve_here`], or a peer's failure.
    pub(crate) fn reserve_serving(&self, background: &Background) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::ReserveServing)?;
        let here = self.reserve_here(background);
        both(here, expect_unit(responses)).map(drop)
    }

    /// Reserves what the process holds on each of its ranks' devices beside their pools, private
    /// allocations, and the Storage Server's storages in the device's quota, as the ranks start
    /// to serve.
    fn reserve_here(&self, background: &Background) -> Result<()> {
        let _ = self
            .ledger
            .reserve_here(background, &self.ranks, |label, work| {
                self.each_fenced(label, work)
            })?;
        Ok(())
    }

    /// What each of this process's ranks reserved as its warm process in its GPU's quota
    /// ([`Self::reserve_serving`]), with the rank's device; none before the ranks reserved.
    pub(crate) fn warm_processes(&self) -> Vec<(DeviceId, u64)> {
        self.ledger.warm_processes(&self.ranks)
    }

    /// Each device on which this process now holds more beside its pools and the Storage
    /// Server's storages than its ranks reserved there as their warm process
    /// ([`Self::reserve_serving`]), with the bytes it holds and the warm figure.
    pub(crate) fn exceeding_reservation(&self) -> Result<Vec<(DeviceId, u64, u64)>> {
        self.ledger.exceeding_reservation(&self.ranks)
    }

    /// Settles this process's `Item::Process` on each device of its ranks to its exact measured
    /// NVML usage.
    pub(crate) fn settle_process(&self, background: &Background) -> Result<()> {
        self.ledger.settle_process(background, &self.ranks)
    }

    /// Re-settles exact `Item::Process` bytes on both local ranks and any remote peers after a
    /// co-resident predecessor epoch retires.
    pub(crate) fn settle_process_all(&self, background: &Background) -> Result<()> {
        self.settle_process(background)?;
        if self.mesh.has_peers() {
            let responses = self.ask_peers(None, || DataOperation::SettleProcess)?;
            expect_unit(responses)?;
        }
        Ok(())
    }

    /// States, at the end of an update (`ended`, which names it), the GPU's ledger beside the
    /// driver on each device of the ranks.
    pub(crate) fn state_ledger(&self, ended: &str) {
        self.ledger.record_ledger(&self.ranks, ended, true);
    }

    /// Refreshes the per-device unaccounted-memory baseline after post-retirement process
    /// settlement (`ended`) without warning on the co-resident to solo baseline transition.
    pub(crate) fn refresh_ledger_baseline(&self, ended: &str) {
        self.ledger.record_ledger(&self.ranks, ended, false);
    }

    /// Why this epoch must end, once a change of its mappings failed part of the way.
    pub(crate) fn poisoned(&self) -> Option<String> {
        lock(&self.models.poisoned).clone()
    }

    /// The target the ranks serve now.
    pub(super) fn target(&self) -> Target {
        lock(&self.models.target).clone()
    }

    /// What every peer's rank serves, in rank order; none on an epoch of one process.
    ///
    /// # Errors
    ///
    /// A peer's failure.
    pub(crate) fn served_by_peers(&self) -> Result<Vec<Served>> {
        let responses = self.ask_peers(None, || DataOperation::ServingOrder)?;
        Ok(collect_replies(responses, |reply| match reply {
            OperatedReply::ServingOrder(order) => Ok(order),
            other => Err(other),
        })?
        .into_iter()
        .flatten()
        .map(|(group, encodes, keys)| (GroupId(group), encodes, keys))
        .collect())
    }

    /// Whether this epoch spans peer processes on other hosts.
    pub(crate) fn has_peers(&self) -> bool {
        self.mesh.has_peers()
    }

    /// Broadcasts an out-of-band cancellation for generation `generation` to every peer process so
    /// peers parked in `PeerModules` (`await_staged` / `await_prepare` / `stage_*_and_wait`) wake
    /// immediately when the scheduler node or another peer fails, discards, or rolls back.
    pub(crate) fn cancel_peer_prepare(&self, generation: u64, reason: &str) {
        if self.mesh.is_empty() {
            return;
        }
        self.mesh.notify_peers(|| {
            crate::executor::messages::MainProcessRequest::cancel_prepare(generation, reason)
        });
    }

    /// Waits for every peer to finish compiling and reading generation `generation`'s modules from
    /// disk off-boundary, returning whether any peer needs a CUDA driver load inside the scheduler
    /// node's batch boundary. Fails fast on the first peer error and immediately cancels all other
    /// peers' waits for `generation`.
    pub(crate) fn await_peer_modules(&self, generation: u64) -> Result<bool> {
        if self.mesh.is_empty() {
            return Ok(false);
        }
        let responses = self.ask_peers(None, || DataOperation::AwaitModules { generation })?;
        match collect_replies_fail_fast(responses, |reply| match reply {
            OperatedReply::Bool(needs) => Ok(needs),
            other => Err(other),
        }) {
            Ok(flags) => Ok(flags.into_iter().any(|needs| needs)),
            Err(error) => {
                self.cancel_peer_prepare(generation, &error.to_string());
                Err(error)
            }
        }
    }

    /// Loads previously staged modules for generation `generation` on every peer while the
    /// scheduler node holds a batch boundary.
    pub(crate) fn load_peer_modules(&self, generation: u64) -> Result<()> {
        if self.mesh.is_empty() {
            return Ok(());
        }
        let responses = self.ask_peers(None, || DataOperation::LoadModules { generation })?;
        expect_unit(responses)
    }

    /// Waits for every peer to measure generation `generation`'s shapes and returns the bytes each
    /// of the peers' GPUs (by UUID) needs room for in the deployment's quota: what those shapes
    /// map of their own (`DataOperation::AwaitRoom`). A peer whose runners keep their shapes names
    /// no GPU. Every peer that named one waits, without raising its quota, until
    /// [`Self::peer_room_made`] or a cancellation. Asked only once every peer's first phase
    /// ([`Self::await_peer_modules`] and [`Self::load_peer_modules`]) ended, since a peer measures
    /// its shapes with the modules it loads there. Fails fast on the first peer error and
    /// immediately cancels all other peers' waits for `generation`.
    pub(crate) fn await_peer_room(&self, generation: u64) -> Result<BTreeMap<[u8; 16], u64>> {
        if self.mesh.is_empty() {
            return Ok(BTreeMap::new());
        }
        let responses = self.ask_peers(None, || DataOperation::AwaitRoom { generation })?;
        match collect_replies_fail_fast(responses, |reply| match reply {
            OperatedReply::Room(needed) => Ok(needed),
            other => Err(other),
        }) {
            // Each GPU belongs to one process, so the peers' figures do not overlap.
            Ok(needs) => Ok(needs.into_iter().flatten().collect()),
            Err(error) => {
                self.cancel_peer_prepare(generation, &error.to_string());
                Err(error)
            }
        }
    }

    /// Tells every peer that each GPU it named in [`Self::await_peer_room`] for generation
    /// `generation` has the room it asked for (`DataOperation::RoomMade`), so its preparation
    /// raises its quota for its shapes. A peer that named none has nothing to wake.
    pub(crate) fn peer_room_made(&self, generation: u64) -> Result<()> {
        if self.mesh.is_empty() {
            return Ok(());
        }
        let responses = self.ask_peers(None, || DataOperation::RoomMade { generation })?;
        expect_unit(responses)
    }

    /// Waits for every peer to finish off-boundary preparation staging for generation `generation`,
    /// returning whether any peer needs to run worker preparation inside the scheduler node's
    /// quiescent batch boundary. Fails fast on the first peer error and immediately cancels all
    /// other peers' waits for `generation`.
    pub(crate) fn await_peer_prepare(&self, generation: u64) -> Result<bool> {
        if self.mesh.is_empty() {
            return Ok(false);
        }
        let responses = self.ask_peers(None, || DataOperation::AwaitPrepare { generation })?;
        match collect_replies_fail_fast(responses, |reply| match reply {
            OperatedReply::Bool(needs) => Ok(needs),
            other => Err(other),
        }) {
            Ok(flags) => Ok(flags.into_iter().any(|needs| needs)),
            Err(error) => {
                self.cancel_peer_prepare(generation, &error.to_string());
                Err(error)
            }
        }
    }

    /// Runs previously staged worker preparation (and any combined CUDA module load) for
    /// generation `generation` on every peer while the scheduler node holds a quiescent batch
    /// boundary.
    pub(crate) fn prepare_peer_workers(&self, generation: u64) -> Result<()> {
        if self.mesh.is_empty() {
            return Ok(());
        }
        let responses = self.ask_peers(None, || DataOperation::PrepareWorkers { generation })?;
        expect_unit(responses)
    }

    /// Reclaims evicted GPU module images and retired page-locked buffers on every peer while the
    /// scheduler node holds a quiescent batch boundary.
    pub(crate) fn reclaim_peers(&self) -> Result<()> {
        if self.mesh.is_empty() {
            return Ok(());
        }
        let responses = self.ask_peers(None, || DataOperation::Reclaim)?;
        expect_unit(responses)
    }

    /// What this process's ranks serve, in rank order; a rank whose worker closed serves none.
    pub(super) fn served_here(&self) -> Vec<Served> {
        self.ranks
            .iter()
            .filter_map(|rank| {
                let group = rank.worker.upgrade()?.group();
                let serving = lock(&rank.serving);
                Some(served(group, rank.encodes, &serving))
            })
            .collect()
    }

    /// Where each rank's loads took its weights from since the rank started, as the process's
    /// metrics report it.
    pub(crate) fn weights(&self) -> Vec<WeightLoad> {
        self.ledger.weights()
    }

    /// What the ranks' devices map now, one entry per device in the order of its first rank,
    /// read from published gauges without locking any rank, pool, or cache.
    pub(crate) fn memory(&self) -> Vec<DeviceMemory> {
        self.ledger.memory()
    }

    /// Suspends the graph pools of every rank between two of its worker's jobs.
    ///
    /// If local suspension fails after any peer succeeded, or any peer fails after local
    /// suspension succeeded, rolls back every succeeded side via `RestoreGraphs` /
    /// [`Self::restore_here`] so no host is left suspended asymmetrically.
    pub(crate) fn suspend_graphs(&self) -> Result<()> {
        self.mesh
            .run_with_undo(
                None,
                (
                    || DataOperation::SuspendGraphs,
                    |reply| match reply {
                        OperatedReply::Unit => Ok(()),
                        other => Err(other),
                    },
                ),
                || self.suspend_here(),
                |_, _| Ok(()),
                (
                    |&did_suspend| {
                        if did_suspend {
                            self.restore_here().map(drop)
                        } else {
                            Ok(())
                        }
                    },
                    |_| Ok(vec![DataOperation::RestoreGraphs]),
                ),
            )
            .map(drop)
    }

    /// Suspends this process's local graph pools on every rank's worker.
    fn suspend_local_ranks(&self) -> Result<()> {
        self.each_quiesced("suspending the graph pools", |_, rank| {
            let graphs = Arc::clone(&rank.graphs);
            Box::new(
                move |background: &Background,
                      quiet: Option<&platform::Quiet>,
                      _: &mut [Box<dyn Runner>]| {
                    let mut graphs = lock(&graphs);
                    match quiet {
                        Some(quiet) if quiet.device() == graphs.device() => {
                            graphs.suspend(background, quiet)?;
                        }
                        _ => {
                            let quiet = platform::quiesce(background, graphs.device())?;
                            graphs.suspend(background, &quiet)?;
                        }
                    }
                    crate::profiling::storage_remapped();
                    Ok(())
                },
            )
        })
        .map(drop)
    }

    /// Restores this process's local graph pools on every rank's worker (a no-op on pools that are
    /// not suspended), recomputing derived weight tables when `stale` is true.
    fn restore_local_ranks(&self, stale: bool) -> Result<()> {
        self.each_quiesced("restoring the graph pools", |_, rank| {
            let graphs = Arc::clone(&rank.graphs);
            Box::new(
                move |background: &Background,
                      quiet: Option<&platform::Quiet>,
                      runners: &mut [Box<dyn Runner>]| {
                    {
                        let mut graphs = lock(&graphs);
                        match quiet {
                            Some(quiet) if quiet.device() == graphs.device() => {
                                graphs.restore(background, quiet)?;
                            }
                            _ => {
                                let quiet = platform::quiesce(background, graphs.device())?;
                                graphs.restore(background, &quiet)?;
                            }
                        }
                    }
                    crate::profiling::storage_remapped();

                    if stale {
                        for runner in runners.iter_mut() {
                            runner.weights_changed()?;
                        }
                    }
                    Ok(())
                },
            )
        })
        .map(drop)
    }

    /// [`Self::suspend_graphs`] on this process's ranks. Flips `graphs_suspended` to `true` ONLY
    /// after every rank completes suspension, and restores any partially suspended local rank on
    /// error. Returns `true` when this call transitioned from active to suspended.
    fn suspend_here(&self) -> Result<bool> {
        if self.graphs_suspended.load(Ordering::Acquire) {
            return Ok(false);
        }

        if let Err(error) = self.suspend_local_ranks() {
            if let Err(undo_error) = self.restore_local_ranks(false) {
                tracing::warn!(
                    %undo_error,
                    "restoring partially suspended local graph pools after suspend failure failed"
                );
            }
            return Err(error);
        }

        self.graphs_suspended.store(true, Ordering::Release);
        tracing::info!("the graph pools gave their storage back at unchanged addresses");
        Ok(true)
    }

    /// Restores what [`Self::suspend_graphs`] gave back, at the addresses the graphs hold, and
    /// has the runners recompute what they derive from weights that changed meanwhile.
    ///
    /// On split local/peer failure, re-suspends every host that restored so graph-pool state stays
    /// consistent across all hosts.
    pub(crate) fn restore_graphs(&self) -> Result<()> {
        self.mesh
            .run_with_undo(
                None,
                (
                    || DataOperation::RestoreGraphs,
                    |reply| match reply {
                        OperatedReply::Unit => Ok(()),
                        other => Err(other),
                    },
                ),
                || self.restore_here(),
                |_, _| Ok(()),
                (
                    |prev_stale| {
                        let Some(stale) = *prev_stale else {
                            return Ok(());
                        };
                        let res = self.suspend_here().map(drop);
                        if stale {
                            self.derived_stale.store(true, Ordering::Release);
                        }
                        res
                    },
                    |_| Ok(vec![DataOperation::SuspendGraphs]),
                ),
            )
            .map(drop)
    }

    /// [`Self::restore_graphs`] on this process's ranks. Clears `graphs_suspended` and
    /// `derived_stale` ONLY after every rank completes restoration, re-suspending any
    /// partially restored local rank on error. Returns `Some(prev_stale)` when this call
    /// transitioned from suspended to restored, or `None` when already active.
    fn restore_here(&self) -> Result<Option<bool>> {
        if !self.graphs_suspended.load(Ordering::Acquire) {
            return Ok(None);
        }

        let stale = self.derived_stale.load(Ordering::Acquire);
        if let Err(error) = self.restore_local_ranks(stale) {
            if let Err(undo_error) = self.suspend_local_ranks() {
                tracing::warn!(
                    %undo_error,
                    "re-suspending partially restored local graph pools after restore failure failed"
                );
            }
            return Err(error);
        }

        self.derived_stale.store(false, Ordering::Release);
        self.graphs_suspended.store(false, Ordering::Release);
        tracing::info!("the graph pools took their storage back at the addresses the graphs hold");
        Ok(Some(stale))
    }

    /// Instantiates every graph of the warm-up, on every rank, the peers' included
    /// ([`Self::instantiate_here`]), before the KV cache takes the quota past its fewest segments
    /// (`crate::process::epoch::settle_warm`): an epoch update's target only once its predecessor
    /// exited (`crate::process::epoch::settle`).
    ///
    /// # Errors
    ///
    /// As [`Self::instantiate_here`], or a peer's failure.
    pub(crate) fn instantiate_graphs(&self, background: &Background) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::InstantiateGraphs)?;
        let here = self.instantiate_here(background);
        both(here, expect_unit(responses)).map(drop)
    }

    /// [`Self::instantiate_graphs`] on this process's ranks.
    ///
    /// Extracts lightweight uninstantiated template handles on each rank's worker thread in
    /// microseconds (zero CUDA/NVML/RPC calls inside `hlse.worker.control`), runs per-graph
    /// `cuGraphInstantiateWithFlags` and `MeasuredWindow` sampling off-worker on this control
    /// thread in round-robin rank order under `crate::heap::on_capture_side` (preserving
    /// `EpochContext::current()`, ensuring at most one GPU holds `lock_device_window` and
    /// Storage Server `WindowBegin` at any instant, and stopping immediately on the first error
    /// or `epoch_shutting_down()`), and installs completed executables back in microseconds.
    fn instantiate_here(&self, background: &Background) -> Result<()> {
        if self.ranks.is_empty() {
            return Ok(());
        }

        // Phase 1: extract uninstantiated templates off each rank's runners on the worker thread
        // without calling CUDA, NVML, or Storage Server RPCs.
        let planned = self.each_host("preparing warm-up graph templates", |_, rank| {
            let (number, device) = (rank.rank, rank.device);
            Box::new(move |runners: &mut [Box<dyn Runner>]| {
                let mut per_runner = Vec::new();
                for (runner_index, runner) in runners.iter().enumerate() {
                    let items = runner.graphs().plan_instantiate()?;
                    if !items.is_empty() {
                        per_runner.push((runner_index, items));
                    }
                }
                Ok((number, device, per_runner))
            })
        })?;

        if planned
            .iter()
            .all(|(_, _, per_runner)| per_runner.is_empty())
        {
            return Ok(());
        }

        let mut meta = Vec::with_capacity(planned.len());
        let mut per_rank_plans = Vec::with_capacity(planned.len());
        for (number, device, per_runner) in planned {
            let before = platform::private::process_bytes(device);
            meta.push((number, device, before));
            per_rank_plans.push(per_runner);
        }

        // Phase 2: instantiate off-worker sequentially in round-robin rank order on this control
        // thread (keeping `EpochContext::current()` intact and holding at most one GPU's
        // `MeasuredWindow` / Storage Server `WindowBegin` at a time).
        let ready = crate::heap::on_capture_side(|| {
            execute_instantiations_round_robin(
                per_rank_plans,
                crate::process::control::host::epoch_shutting_down,
                |_rank_idx, item| item.execute(background),
                |rank_idx| {
                    let (number, device, before) = meta[rank_idx];
                    let took = platform::private::process_bytes(device).saturating_sub(before);
                    tracing::info!(
                        rank = number,
                        device = device.0,
                        took,
                        "the warm-up instantiated its graphs"
                    );
                },
            )
        })?;

        // Phase 3: install the instantiated executables and measured costs back into each rank's
        // runners in microseconds.
        let ready: Vec<Mutex<Option<_>>> = ready.into_iter().map(|v| Mutex::new(Some(v))).collect();
        self.each_host("installing instantiated warm-up graphs", |index, _| {
            let done = lock(&ready[index]).take().unwrap_or_default();
            Box::new(move |runners: &mut [Box<dyn Runner>]| {
                for (runner_index, items) in done {
                    if let Some(runner) = runners.get(runner_index) {
                        runner.graphs().install_instantiated(items);
                    }
                }
                Ok(())
            })
        })?;
        Ok(())
    }

    /// The runner id of `worker`'s rank whose graph pool region starts at `address`, when the
    /// worker serves a rank of this process and its pool holds that region.
    pub(crate) fn runner_of(
        &self,
        worker: &Arc<Worker>,
        address: u64,
    ) -> Option<crate::runner::RunnerId> {
        let rank = self.ranks.iter().find(|rank| {
            rank.worker
                .upgrade()
                .is_some_and(|held| Arc::ptr_eq(&held, worker))
        })?;

        lock(&rank.graphs).runner_of(address)
    }

    /// Maps on the device of `worker`'s rank a region of `bytes` for its runner `runner`'s shape
    /// under kernel generation `generation` (`GraphPool::open_region`).
    ///
    /// # Errors
    ///
    /// A worker of no rank of this process, or the pool's refusal.
    pub(crate) fn open_region(
        &self,
        background: &Background,
        worker: &Arc<Worker>,
        runner: crate::runner::RunnerId,
        generation: u64,
        bytes: u64,
    ) -> Result<platform::Lease> {
        let rank = self
            .ranks
            .iter()
            .find(|rank| {
                rank.worker
                    .upgrade()
                    .is_some_and(|held| Arc::ptr_eq(&held, worker))
            })
            .ok_or(Error::State("the worker serves no rank of this process"))?;

        lock(&rank.graphs).open_region(background, runner, generation, bytes)
    }

    /// Kernel generation `generation` committed: on every rank of this process, each region it
    /// mapped becomes its runner's and the replaced one is given back
    /// (`GraphPool::commit_regions`). A peer gives its own back as its process commits.
    ///
    /// # Errors
    ///
    /// The first pool's refusal; every rank's are given back all the same.
    pub(crate) fn commit_regions(&self, background: &Background, generation: u64) -> Result<()> {
        self.each_pool(|pool| pool.commit_regions(background, generation))
    }

    /// Gives back every region kernel generation `generation` mapped on this process's ranks
    /// (`GraphPool::release_regions`).
    ///
    /// # Errors
    ///
    /// The first pool's refusal; every rank's are given back all the same.
    pub(crate) fn release_regions(&self, background: &Background, generation: u64) -> Result<()> {
        self.each_pool(|pool| pool.release_regions(background, generation))
    }

    /// Gives back every region a kernel generation before `generation` mapped on this process's
    /// ranks (`GraphPool::release_regions_before`).
    ///
    /// # Errors
    ///
    /// The first pool's refusal; every rank's are given back all the same.
    pub(crate) fn release_regions_before(
        &self,
        background: &Background,
        generation: u64,
    ) -> Result<()> {
        self.each_pool(|pool| pool.release_regions_before(background, generation))
    }

    /// Calls `operation` on every rank's graph pool, whatever an earlier one returned, and
    /// returns the first error.
    fn each_pool(&self, operation: impl Fn(&mut GraphPool) -> Result<()>) -> Result<()> {
        let mut first = Ok(());
        for rank in &self.ranks {
            let result = operation(&mut lock(&rank.graphs));
            if first.is_ok() {
                first = result;
            }
        }
        first
    }

    /// Executes a peer data-plane operation owned by this binding and returns its typed
    /// [`OperatedReply`], or returns `Err(operation)` when the operation belongs to another
    /// subsystem.
    pub(crate) fn run_data_operation(
        &self,
        background: &Background,
        operation: DataOperation,
    ) -> anyhow::Result<std::result::Result<OperatedReply, DataOperation>> {
        use DataOperation as Op;

        let reply = match operation {
            Op::ReleaseSegments {
                groups,
                region,
                from,
                bounded_mapped,
            } => {
                let released = self.release_segments_bounded(
                    background,
                    &groups,
                    region,
                    from,
                    bounded_mapped.unwrap_or(from),
                )?;
                let devices: Vec<u32> = released
                    .into_iter()
                    .flat_map(|(_, devices)| devices)
                    .collect();
                if !devices.is_empty() {
                    let _ = self.release_free_slabs_for_devices(background, &devices, u64::MAX);
                }
                OperatedReply::Devices(devices)
            }
            Op::CreateSegments { groups, region, to } => {
                OperatedReply::Tables(self.create_segments(background, &groups, region, to)?)
            }
            Op::ImportSegments { groups, region, to } => {
                OperatedReply::Tables(self.import_segments(background, &groups, region, to)?)
            }
            Op::SegmentTables { groups, region } => {
                OperatedReply::Tables(self.segment_tables(&groups, region)?)
            }
            Op::Places { groups } => OperatedReply::Places(self.places_here(groups.as_deref())),
            Op::FittingSegments { groups, region } => {
                OperatedReply::Reach(self.fitting_here(&groups, region)?)
            }
            Op::DeviceRooms { groups, region } => {
                OperatedReply::DeviceRooms(self.device_rooms(&groups, region)?)
            }
            Op::DualPoolUnits { groups, region } => {
                OperatedReply::DualPool(self.dual_pool_units(&groups, region)?)
            }
            Op::PremapDualBuffers { groups, region } => {
                OperatedReply::DualPool(self.premap_dual_buffers(background, &groups, region)?)
            }
            Op::MapFreeSegments {
                groups,
                region,
                count,
            } => {
                let (pool, mapped) =
                    match self.map_free_segments_here(background, &groups, region, count)? {
                        Some((pool, mapped)) => (Some(pool), mapped),
                        None => (None, 0),
                    };
                OperatedReply::MappedFree { pool, mapped }
            }
            Op::MigrateDualSegments {
                groups,
                target_region,
                count,
            } => OperatedReply::DualPool(self.migrate_dual_segments(
                background,
                &groups,
                target_region,
                count,
            )?),
            Op::DualLayout { groups, region } => {
                OperatedReply::DualLayout(self.dual_layout(&groups, region)?)
            }
            Op::ParkDualSegments {
                groups,
                region,
                count,
            } => OperatedReply::DualPool(
                self.park_dual_segments(background, &groups, region, count)?,
            ),
            Op::UnparkDualSegments {
                groups,
                region,
                count,
            } => OperatedReply::DualPool(
                self.unpark_dual_segments_here(background, &groups, region, count)?,
            ),
            Op::RehomeDualSegments { groups, region } => {
                OperatedReply::DualPool(self.rehome_dual_segments(background, &groups, region)?)
            }
            Op::RelocateDualSegments { groups, region } => {
                OperatedReply::DualPool(self.relocate_dual_segments(background, &groups, region)?)
            }
            Op::FinishRelocateDualSegments { groups, region } => OperatedReply::DualPool(
                self.finish_relocate_dual_segments(background, &groups, region)?,
            ),
            Op::SetDualRwDemand {
                groups,
                region,
                demand_segments,
            } => {
                self.set_dual_rw_demand(&groups, region, demand_segments)?;
                OperatedReply::Unit
            }
            Op::GrowStepPages { max_chunks } => OperatedReply::Count(
                self.grow_step_pages_here_bounded(background, max_chunks.map(|n| n as usize))?,
            ),
            Op::TrimPredecessorIdleTail { needed_by_gpu } => {
                let outcome = crate::process::control::host::trim_latest_predecessor_idle_tail(
                    background,
                    &needed_by_gpu,
                )
                .map_err(|error| {
                    if crate::error::has_partial_unmap(&error) {
                        Error::Fatal(format!("{error:#}"))
                    } else {
                        Error::Invalid(format!("{error:#}"))
                    }
                })?;
                OperatedReply::IdleTrim {
                    freed_bytes: outcome.freed_bytes,
                    already_satisfied: outcome.already_satisfied,
                }
            }
            Op::MapStepChunks { groups, chunks } => {
                self.map_step_chunks_here(background, &groups, &chunks)?;
                OperatedReply::Unit
            }
            Op::StepChunkShortfalls { groups, chunk } => {
                OperatedReply::Room(self.step_chunk_shortfalls_here(&groups, chunk)?)
            }
            Op::PreMapStepChunkIfRoom { groups, chunk } => OperatedReply::Count(
                self.premap_step_chunk_here_if_room(background, &groups, chunk)?,
            ),
            Op::ReleaseStepChunks { groups, chunks } => {
                let (devices, bytes) =
                    self.release_step_chunks_here(background, &groups, &chunks)?;
                OperatedReply::StepReleased { devices, bytes }
            }
            Op::StepChunks { groups } => OperatedReply::StepChunks(self.step_chunks_here(&groups)),
            Op::LoweredLimits { fractions } => {
                OperatedReply::LoweredLimits(self.lowered_here(&fractions)?)
            }
            Op::SetFractions { fractions } => {
                let applied = self.set_fractions_here(&fractions)?;
                let previous: BTreeMap<u32, f64> = applied
                    .into_iter()
                    .map(|(index, old_fraction, _, _)| (self.ranks[index].rank, old_fraction))
                    .collect();
                OperatedReply::PreviousFractions(previous)
            }
            Op::Sleep => OperatedReply::Tables(self.sleep(background)?),
            Op::SuspendGraphs => {
                self.suspend_graphs()?;
                OperatedReply::Unit
            }
            Op::RestoreGraphs => {
                self.restore_graphs()?;
                OperatedReply::Unit
            }
            Op::ReserveServing => {
                self.reserve_serving(background)?;
                OperatedReply::Unit
            }
            Op::SettleProcess => {
                self.settle_process(background)?;
                OperatedReply::Unit
            }
            Op::InstantiateGraphs => {
                self.instantiate_graphs(background)?;
                OperatedReply::Unit
            }
            Op::CommitExperts { order } => {
                OperatedReply::WeightsUpdated(self.commit_experts(background, &order)?)
            }
            Op::ServingOrder => {
                let wire: Vec<(u8, bool, Vec<String>)> = self
                    .served_here()
                    .into_iter()
                    .map(|(group, encodes, keys)| (group.0, encodes, keys))
                    .collect();
                OperatedReply::ServingOrder(wire)
            }
            Op::AddedWeights {
                builtins,
                package,
                built,
            } => {
                // The scheduler node's modules are installed rather than built again here. The
                // ranks' meta open reads the target's kernel sources by digest from this host,
                // which the leader had hold them before it asked the question.
                crate::modules::installed(&builtins, Some(&built.0))?;
                if let Some(package) = package.as_ref() {
                    crate::modules::installed(package, built.1.as_ref())?;
                }
                OperatedReply::AddedWeights(
                    self.added_here(background, (&builtins, package.as_ref()))?,
                )
            }
            other => return Ok(Err(other)),
        };
        Ok(Ok(reply))
    }
}

/// The scheduler node's binding starts and ends its sanitizer's members by relaying each to
/// every peer, whose engine starts or ends its own (`crate::process::sanitizer::SanitizerMember`).
impl crate::process::sanitizer::MemberHosts for WeightBinding {
    fn start_members(&self, start: &crate::process::sanitizer::MemberStart) -> anyhow::Result<()> {
        let responses = self.ask_peers(None, || {
            DataOperation::StartSanitizerMember(Box::new(start.clone()))
        })?;
        Ok(expect_unit(responses)?)
    }

    fn end_members(&self, instance: u64) {
        let ended = self
            .ask_peers(None, || DataOperation::EndSanitizerMember { instance })
            .and_then(expect_unit);
        // A peer whose link is lost ends with the epoch, and its member with it (its lifeline).
        if let Err(error) = ended {
            tracing::warn!(instance, %error, "a peer did not end its sanitizer member");
        }
    }
}

/// Per-rank list of `(runner_index, items)` batches carried between worker extraction, off-worker
/// instantiation, and worker installation.
type RankRunnerItems<T> = Vec<(usize, Vec<T>)>;

/// Executes planned warm-up instantiations sequentially in round-robin order across ranks on the
/// calling off-worker control thread (preserving `EpochContext::current()`).
///
/// Running single-threaded prevents multiple ranks from holding per-GPU `lock_device_window` and
/// Storage Server `WindowBegin` locks concurrently while serialized behind `GRAPH_DRIVER_LOCK`,
/// and round-robin interleaving spaces consecutive measurement windows on each GPU apart. Checks
/// `shutting_down()` before every item and fails fast on the first error or shutdown.
fn execute_instantiations_round_robin<T, U>(
    per_rank: Vec<RankRunnerItems<T>>,
    mut shutting_down: impl FnMut() -> bool,
    mut run: impl FnMut(usize, T) -> Result<U>,
    mut on_rank_done: impl FnMut(usize),
) -> Result<Vec<RankRunnerItems<U>>> {
    let rank_count = per_rank.len();
    let mut queues: Vec<std::collections::VecDeque<(usize, T)>> = Vec::with_capacity(rank_count);
    let mut outputs: Vec<BTreeMap<usize, Vec<U>>> =
        (0..rank_count).map(|_| BTreeMap::new()).collect();
    let mut remaining = 0usize;

    for (rank_idx, runners) in per_rank.into_iter().enumerate() {
        let mut queue = std::collections::VecDeque::new();
        for (runner_idx, items) in runners {
            for item in items {
                queue.push_back((runner_idx, item));
            }
        }
        remaining += queue.len();
        if queue.is_empty() {
            on_rank_done(rank_idx);
        }
        queues.push(queue);
    }

    while remaining > 0 {
        for (rank_idx, queue) in queues.iter_mut().enumerate() {
            let Some((runner_idx, item)) = queue.pop_front() else {
                continue;
            };
            if shutting_down() {
                return Err(Error::State("epoch shutting down"));
            }
            let built = run(rank_idx, item)?;
            outputs[rank_idx].entry(runner_idx).or_default().push(built);
            remaining -= 1;
            if queue.is_empty() {
                on_rank_done(rank_idx);
            }
        }
    }

    Ok(outputs
        .into_iter()
        .map(|runners| runners.into_iter().collect())
        .collect())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod instantiate_tests {
    use super::{Error, execute_instantiations_round_robin};

    #[test]
    fn round_robin_interleaves_ranks_fails_fast_and_aborts_on_shutdown() {
        // 1. Round-robin interleaving across 3 ranks with uneven counts + empty rank 3.
        let plans = vec![
            vec![(0, vec!["r0a", "r0b"]), (1, vec!["r0c"])],
            vec![(0, vec!["r1a"])],
            vec![(0, vec!["r2a", "r2b"])],
            vec![],
        ];
        let mut order = Vec::new();
        let mut finished_ranks = Vec::new();
        let result = execute_instantiations_round_robin(
            plans,
            || false,
            |rank, item| {
                order.push((rank, item));
                Ok(format!("{item}_ok"))
            },
            |rank| finished_ranks.push(rank),
        )
        .unwrap();

        assert_eq!(
            order,
            vec![
                (0, "r0a"),
                (1, "r1a"),
                (2, "r2a"),
                (0, "r0b"),
                (2, "r2b"),
                (0, "r0c"),
            ]
        );
        assert_eq!(finished_ranks, vec![3, 1, 2, 0]);
        assert_eq!(
            result,
            vec![
                vec![
                    (0, vec!["r0a_ok".to_owned(), "r0b_ok".to_owned()]),
                    (1, vec!["r0c_ok".to_owned()]),
                ],
                vec![(0, vec!["r1a_ok".to_owned()])],
                vec![(0, vec!["r2a_ok".to_owned(), "r2b_ok".to_owned()])],
                vec![],
            ]
        );

        // 2. Fail-fast on first error stops immediately without touching remaining ranks/items.
        let plans = vec![
            vec![(0, vec!["r0a", "r0b"])],
            vec![(0, vec!["r1a", "r1b"])],
            vec![(0, vec!["r2a"])],
        ];
        let mut executed = Vec::new();
        let err = execute_instantiations_round_robin(
            plans,
            || false,
            |rank, item| {
                executed.push((rank, item));
                if item == "r1a" {
                    Err(Error::State("injected instantiation failure"))
                } else {
                    Ok(())
                }
            },
            |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected instantiation failure"));
        assert_eq!(executed, vec![(0, "r0a"), (1, "r1a")]);

        // 3. Shutdown check before every item aborts immediately without executing further graphs.
        let plans = vec![vec![(0, vec!["r0a", "r0b"])], vec![(0, vec!["r1a"])]];
        let mut seen = Vec::new();
        let mut checks = 0usize;
        let err = execute_instantiations_round_robin(
            plans,
            || {
                checks += 1;
                checks > 1
            },
            |rank, item| {
                seen.push((rank, item));
                Ok(())
            },
            |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("epoch shutting down"));
        assert_eq!(seen, vec![(0, "r0a")]);
    }
}
