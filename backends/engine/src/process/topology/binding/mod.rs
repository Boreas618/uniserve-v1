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
mod models;
mod segments;

pub(crate) use self::experts::WeightsUpdated;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use crate::executor::messages::{
    AdapterReport, DataOperation, ExpertAllocation, OperatedReply, RankOperation, RankReports,
};
use crate::executor::peers::{PendingResponse, Remote, operated};
use crate::storage::capacity::CapacityPlanner;
use crate::storage::client::{ReclaimGpuInfo, StorageClient, quota_limit};
use crate::storage::graph_pool::{GraphPool, Usage};
use crate::storage::pool::KvStorage;
use crate::storage::pool::host_pages::HostParts;
use crate::storage::pool::info::CacheTable;
use crate::storage::reload::{MetaWeights, Reload, paired};
use crate::storage::weights::WeightStore;
use crate::worker::completion::Status;
use platform::{DeviceId, Nvml, Stream};
use proto::request::wire::{DeviceMemory, PoolMemory, WeightLoad};
use service::lock;
use storage::StorageTag;
use storage::runtime::GroupId;
use weights::WeightKey;

use crate::runner::Runner;
use crate::worker::{Error, Result, Worker};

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
    /// The tokens a step drafts (`speculative_config.num_draft_tokens`): the model loads its
    /// drafter for drafts above zero, and a model whose state holds a window per request sizes
    /// it by them.
    pub drafts: u32,
    /// The rule by which the model accepts its drafts (`speculative_config.rejection_sample_method`,
    /// `draft_sample_method` and `synthetic_acceptance_length`): the model reads them when it
    /// opens, so a rule of its own is another load.
    pub rejection_sampling: (
        proto::config::RejectionSampleMethod,
        proto::config::DraftSampleMethod,
        Option<f32>,
    ),
    /// The directory of the drafter released as a checkpoint of its own
    /// (`speculative_config.model_dir`), which the checkpoint composes as its `drafter`
    /// component; `None` for a model that drafts with the drafter its own checkpoint carries.
    /// The model reads it when it opens, so another drafter is another load.
    pub drafter: Option<PathBuf>,
    /// The deployment's root package whose module's model the rank loads; `None` for the
    /// engine's own family.
    pub package: Option<proto::config::Package>,
    /// The built-in packages of the same generation, whose module the rank's model registry
    /// layers `package`'s over.
    pub builtins: proto::config::Package,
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
            drafts: config.speculative.num_draft_tokens,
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
            builtins: config.builtins.clone(),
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
    /// RAII guard keeping this device's private VMM budget callback and exclusive measurement
    /// window hook registered for the life of the rank.
    /// Keeps this rank's private VMM and measurement-window accounting hook registered until the
    /// rank closes (multiplexed across co-resident `EpochSlot`s on the same GPU).
    pub _private: Option<Arc<crate::storage::client::SlotAccountingGuard>>,
    /// How the rank loads its model.
    pub model: Arc<dyn ModelLoad>,
    /// The weights the rank serves, in its load's order, each with whether the model writes it
    /// after the load.
    pub serving: Vec<(WeightKey, bool)>,
    /// Whether the rank computes encoder outputs, which the identity of its group's encoding
    /// ranks' weights keys ([`encoder_identities`]).
    pub encodes: bool,
}

impl Rank {
    /// The rank's worker, until the epoch closed it.
    fn worker(&self) -> Result<Arc<Worker>> {
        self.worker
            .upgrade()
            .ok_or(Error::State("the rank's worker has closed"))
    }

    /// Whether the rank is one of the worker groups `groups`, as its worker's block tables
    /// number its group in the session. A rank whose worker closed is of none.
    fn of(&self, groups: &[GroupId]) -> bool {
        self.worker
            .upgrade()
            .is_some_and(|worker| groups.contains(&worker.group()))
    }
}

/// What a control operation computes on one rank: called on the rank's worker thread with its
/// runners, once the device has passed everything they issued.
type Work<T> = Box<dyn FnOnce(&mut [Box<dyn Runner>]) -> Result<T> + Send>;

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

/// What one rank's process holds in its GPU's quota beside its pools, private allocations, and the
/// Storage Server's storages, as `Item::Process`. The process's first rank on a device holds the
/// device's figures and its other ranks there none, since NVML states the process whole.
#[derive(Clone, Copy)]
struct Reservation {
    /// The process as measured when the rank started to serve: the budget within which the
    /// process keeps unreferenced module images for a re-attach
    /// ([`WeightBinding::exceeding_reservation`]).
    warm: u64,
    /// What `Item::Process` reserves for the process now: exact measured bytes with no standing
    /// reserve.
    process: u64,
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

/// The weight binding of one process: every rank it holds.
pub(crate) struct WeightBinding {
    ranks: Vec<Mutex<Rank>>,
    /// The links to the epoch's other main processes, each with the worker groups it holds ranks
    /// of, in the order of their first ranks; none on a peer and on an epoch of one process.
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
    /// Peer GPU UUID -> index in `remotes`, populated from relayed peer reclaim signals and
    /// `device_rooms` replies so reclaim queries and `Request::Reclaimed` route to the GPU's
    /// owning host Storage Server.
    peer_gpus: Mutex<BTreeMap<[u8; 16], usize>>,
    /// What the ranks serve now.
    target: Mutex<Target>,
    /// The models a kernel generation of other drafts loaded on the ranks, until its commit or
    /// its release ([`models`]).
    models: Mutex<Option<models::Drafting>>,
    experts: Mutex<Option<Experts>>,
    /// Signalled when copies that ran leave [`Experts::Copying`], which an abort waits on: the
    /// copies own their storage until they end.
    experts_copied: Condvar,
    /// Each rank's adapters, by the slot the daemon assigned.
    adapters: Mutex<BTreeMap<u32, Vec<Adapter>>>,
    /// Whether the graph pools are suspended, which only a restore reverses.
    suspended: AtomicBool,
    /// The weights changed while the graph pools were suspended: what the runners derive from
    /// them is computed in the pools, so the restore recomputes it.
    derived_stale: AtomicBool,
    /// A mapping change failed part of the way: the rank's weights are no one checkpoint's, and
    /// the epoch ends rather than computing with them.
    poisoned: Mutex<Option<String>>,
    /// What each rank's process reserves, in rank order, once the ranks serve.
    reserved: Mutex<Vec<Reservation>>,
    /// What each rank's device maps, in rank order, as its owners publish it.
    gauges: Vec<Gauge>,
    /// How many times a rank's model was opened for a kernel generation, over meta weights
    /// ([`Self::meta_models`]) or on the device ([`Self::load_models`]), since the binding was
    /// made: a generation update reports the opens it took as this count's growth across it.
    opens: AtomicU64,
    /// The bytes the driver stated in use on each device beyond what the GPU's ledger counted,
    /// at the end of the last update ([`Self::state_ledger`]).
    unaccounted: Mutex<BTreeMap<DeviceId, i64>>,
    /// Process-shared mappings of temporary switch-time host parts attached during reclaim.
    host_parts: Arc<HostParts>,
    /// Whether this epoch launched beside a live predecessor: defers background cold bucket
    /// captures out of `reserve_serving()` until the predecessor's device storage retires so cold
    /// capture never contends with co-resident serving, promotion, or drain.
    defer_cold: bool,
    /// Ensures deferred background cold capture is queued at most once per engine lifetime.
    cold_started: AtomicBool,
}

/// What one rank's device maps, published by the owners of that memory at each change, so the
/// process's metrics read it without taking the rank ([`WeightBinding::memory`]).
struct Gauge {
    /// The device's pools, which their reservation publishes at every reservation.
    pools: Arc<Usage>,
    /// The bytes the rank's KV cache maps on the device, on a rank that keeps one: published by
    /// the binding when it opens over the cache and after every change of the cache's segments,
    /// which only the binding makes ([`WeightBinding::release_segments`],
    /// [`WeightBinding::create_segments`] and a sleep).
    kv: Option<Arc<AtomicU64>>,
    /// The rank's number and device, and the weights it serves from, whose counters state where
    /// its loads took their weights from ([`WeightBinding::weights`]).
    rank: (u32, DeviceId),
    weights: Arc<WeightStore>,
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

/// Each peer's typed reply of an operation, in the order of `responses`, once every one responded.
///
/// # Errors
///
/// The first peer's failure, or a reply of an unexpected [`OperatedReply`] variant.
fn collect_replies<T>(
    responses: Vec<(u32, PendingResponse)>,
    extract: impl Fn(OperatedReply) -> std::result::Result<T, OperatedReply>,
) -> Result<Vec<T>> {
    let mut values = Vec::with_capacity(responses.len());
    let mut failure = None;
    for (rank, response) in responses {
        let value = operated(rank, &response).and_then(|reply| {
            extract(reply).map_err(|other| {
                Error::Invalid(format!(
                    "rank {rank}'s engine process responded to an operation with unexpected reply \
                     kind `{}`",
                    other.kind_name()
                ))
            })
        });
        match value {
            Ok(value) => values.push(value),
            Err(error) => {
                failure.get_or_insert(error);
            }
        }
    }

    match failure {
        Some(error) => Err(error),
        None => Ok(values),
    }
}

/// Expects every peer in `responses` to acknowledge an operation with [`OperatedReply::Unit`].
fn expect_unit(responses: Vec<(u32, PendingResponse)>) -> Result<()> {
    collect_replies(responses, |reply| match reply {
        OperatedReply::Unit => Ok(()),
        other => Err(other),
    })
    .map(drop)
}

/// `here`, this process's part of an operation, and `there`, the peers', once both ended: the
/// first failure, or both values.
fn both<T, U>(here: Result<T>, there: Result<U>) -> Result<(T, U)> {
    Ok((here?, there?))
}

/// Every rank's segment table, this process's (`here`) then each peer's (`responses`), in rank
/// order.
fn joined_tables(
    here: Result<Vec<Option<CacheTable>>>,
    responses: Vec<(u32, PendingResponse)>,
) -> Result<Vec<Option<CacheTable>>> {
    let peers = collect_replies(responses, |reply| match reply {
        OperatedReply::Tables(tables) => Ok(tables),
        other => Err(other),
    });
    let (mut tables, peers) = both(here, peers)?;
    tables.extend(peers.into_iter().flatten());
    Ok(tables)
}

/// The room `rank`'s device has ([`Room::of`]).
/// The share `fractions` states for rank `rank`.
fn share(fractions: &BTreeMap<u32, f64>, rank: u32) -> Result<f64> {
    fractions
        .get(&rank)
        .copied()
        .ok_or_else(|| Error::Invalid(format!("the shares of the GPUs name no rank {rank}")))
}

fn room_of(rank: &Rank) -> Result<Room> {
    let (quota, _) = rank.client.usage(rank.device)?;
    let slab_free = crate::process::control::host::current_runtime().map_or(0, |runtime| {
        runtime.slab_pool().stats(rank.device).free_bytes
    });
    let free = rank.device.memory_info()?.free.saturating_add(slab_free);

    Ok(Room::of(&quota, free, rank.client.epoch()))
}

/// The room `rank`'s KV cache may take on its device ([`room_of`]).
fn cache_room(rank: &Rank) -> Result<Room> {
    room_of(rank)
}

/// The graph pools of a process's ranks on one device.
type DevicePools = Vec<Arc<Mutex<GraphPool>>>;

/// The bytes this process holds on `device` beside `pools`, its private VMM allocations, and the
/// Storage Server's storages ([`process_bytes`]). Each pool is locked only while its mapped bytes
/// are read.
pub(crate) fn measure(
    nvml: &Nvml,
    device: DeviceId,
    pools: &[Arc<Mutex<GraphPool>>],
) -> Result<u64> {
    let mapped = pools.iter().map(|pool| lock(pool).mapped()).sum();
    CapacityPlanner::process_bytes(nvml, device, mapped)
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
    model.load(target, &meta).map_err(Error::Invalid)?;
    let derived = crate::storage::derive::derive(weights, &meta.into_loads(), &[], host)?;
    if derived.derived > 0 {
        tracing::info!(
            device = %weights.device(),
            derived = derived.derived,
            derived_bytes = derived.bytes,
            "the reload derived weights from the copies the host's GPUs retain"
        );
    }

    let load = Reload::new(weights, serving)?;
    let loaded = match model.load(target, &load) {
        Ok(()) => load.finish(),
        Err(refusal) => Err(Error::Invalid(refusal)),
    };

    if loaded.is_err() {
        weights.abandon();
    }
    loaded
}

impl WeightBinding {
    /// The weight binding over `ranks`, which serve `target`, and the ranks of the peers behind
    /// `remotes`, the links to the epoch's other main processes with the worker groups each holds
    /// ranks of, in the order of their first ranks.
    pub(crate) fn new(
        ranks: Vec<Rank>,
        target: Target,
        remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
    ) -> Self {
        let gauges = ranks
            .iter()
            .map(|rank| Gauge {
                pools: lock(&rank.graphs).gauge(),
                kv: rank
                    .cache
                    .as_ref()
                    .map(|cache| Arc::new(AtomicU64::new(lock(cache).mapped_bytes()))),
                rank: (rank.rank, rank.device),
                weights: Arc::clone(&rank.weights),
            })
            .collect();

        Self {
            gauges,
            ranks: ranks.into_iter().map(Mutex::new).collect(),
            remotes,
            peer_gpus: Mutex::new(BTreeMap::new()),
            target: Mutex::new(target),
            models: Mutex::new(None),
            experts: Mutex::new(None),
            experts_copied: Condvar::new(),
            adapters: Mutex::new(BTreeMap::new()),
            suspended: AtomicBool::new(false),
            derived_stale: AtomicBool::new(false),
            poisoned: Mutex::new(None),
            reserved: Mutex::new(Vec::new()),
            opens: AtomicU64::new(0),
            unaccounted: Mutex::new(BTreeMap::new()),
            host_parts: Arc::new(HostParts::default()),
            defer_cold: false,
            cold_started: AtomicBool::new(false),
        }
    }

    /// Defers background cold bucket capture out of [`Self::reserve_serving`] until
    /// [`Self::warm_up_cold`] is triggered after the predecessor's device storage retires.
    pub(crate) fn defer_cold_warmup(mut self, defer: bool) -> Self {
        self.defer_cold = defer;
        self
    }

    /// How many times a rank's model was opened for a kernel generation since the binding was
    /// made: what a generation update counts its opens by.
    pub(crate) fn opens(&self) -> u64 {
        self.opens.load(Ordering::Relaxed)
    }

    /// Counts one open of a rank's model for a kernel generation ([`Self::opens`]).
    fn count_open(&self) {
        self.opens.fetch_add(1, Ordering::Relaxed);
    }

    /// The KV gauge of rank `index`, on a rank that keeps a cache ([`Gauge::kv`]).
    fn kv_gauge(&self, index: usize) -> Option<Arc<AtomicU64>> {
        self.gauges.get(index).and_then(|gauge| gauge.kv.clone())
    }

    /// Runs the operation `work` makes for each rank, given its index, as a control operation
    /// named `label` on the rank's worker, and returns each rank's value in rank order.
    ///
    /// # Errors
    ///
    /// As [`Self::each_of`].
    fn each<T: Send + 'static>(
        &self,
        label: &str,
        work: impl Fn(usize, &Rank) -> Work<T>,
    ) -> Result<Vec<T>> {
        self.each_of(None, label, work)
    }

    /// Runs the operation `work` makes for each rank of the worker groups `groups` (every rank
    /// for `None`), given its index among all ranks, as a control operation named `label` on the
    /// rank's worker, and returns each such rank's value in rank order.
    ///
    /// # Errors
    ///
    /// The first rank's failure, once every rank's operation has ended: a rank whose worker
    /// closed, an operation that failed, or a worker that closed before it ran the operation.
    fn each_of<T: Send + 'static>(
        &self,
        groups: Option<&[GroupId]>,
        label: &str,
        work: impl Fn(usize, &Rank) -> Work<T>,
    ) -> Result<Vec<T>> {
        // Every rank's operation is passed on before any is waited for.
        let mut submitted = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            let rank = lock(rank);
            if let Some(groups) = groups
                && !rank.of(groups)
            {
                continue;
            }
            let work = work(index, &rank);
            let (value, produced) = crossbeam_channel::bounded(1);

            let submission = rank.worker().and_then(|worker| {
                worker.control(
                    format!("{label} on rank {}", rank.rank),
                    Box::new(move |runners: &mut [Box<dyn Runner>]| {
                        // A weight binding that stopped waiting has nothing to be told.
                        let _ = value.send(work(runners)?);
                        Ok(())
                    }),
                )
            });
            submitted.push((submission, produced));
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
                    failure.get_or_insert(error);
                }
            }
        }

        match failure {
            Some(error) => Err(error),
            None => Ok(values),
        }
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
        self.remotes
            .iter()
            .filter(|(held, _)| {
                groups.is_none_or(|groups| held.iter().any(|group| groups.contains(group)))
            })
            .map(|(_, remote)| Ok((remote.rank(), remote.operate(operation())?)))
            .collect()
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
            let rank = lock(rank);
            let fraction = share(fractions, rank.rank)?;
            let total = rank.device.memory_info()?.total;
            let fall =
                quota_limit(total, rank.fraction).saturating_sub(quota_limit(total, fraction));
            if fall > 0 {
                lowered.insert(rank.device.uuid()?.0, fall);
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
        let responses = self.ask_peers(None, || DataOperation::SetFractions {
            fractions: fractions.clone(),
        })?;
        let here = self.set_fractions_here(fractions);
        both(here, expect_unit(responses))?;
        Ok(())
    }

    /// [`Self::set_fractions`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// As [`Self::set_fractions`].
    pub(super) fn set_fractions_here(&self, fractions: &BTreeMap<u32, f64>) -> Result<()> {
        for rank in &self.ranks {
            let mut rank = lock(rank);
            rank.fraction = share(fractions, rank.rank)?.min(1.0);
            let total = rank.device.memory_info()?.total;
            let limit = quota_limit(total, rank.fraction);
            lock(&rank.graphs).set_limit(limit);
            // Restate the quota limit without touching `Item::Process` on the main rank
            // connection (the dedicated window connection owns `Item::Process`).
            rank.client.reserve(rank.device, total, limit, Vec::new())?;
        }
        Ok(())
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
    pub(crate) fn reserve_serving(&self) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::ReserveServing)?;
        let here = self.reserve_here();
        both(here, expect_unit(responses)).map(drop)
    }

    /// The graph pools of this process's ranks on each of their devices: what every measurement of
    /// the process on the device subtracts alongside `created_bytes` and `private::nvml_counted_bytes`
    /// ([`measure`]).
    fn device_pools(&self) -> BTreeMap<DeviceId, DevicePools> {
        let mut devices: BTreeMap<DeviceId, DevicePools> = BTreeMap::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            devices
                .entry(rank.device)
                .or_default()
                .push(Arc::clone(&rank.graphs));
        }
        devices
    }

    /// Reserves what the process holds on each of its ranks' devices beside their pools, private
    /// allocations, and the Storage Server's storages in the device's quota, as the ranks start
    /// to serve: its CUDA context, loaded modules, instantiated graphs, and communicators,
    /// measured once the worker has passed every job before it. The process's first rank on a
    /// device settles the exact measured figure via its exclusive measurement window and its other
    /// ranks there none, since NVML states the process whole.
    fn reserve_here(&self) -> Result<()> {
        let mut reserved = lock(&self.reserved);
        // A weight binding of no rank has no process storage to measure.
        if !reserved.is_empty() || self.ranks.is_empty() {
            return Ok(());
        }

        let nvml = Arc::new(Nvml::init()?);
        let devices = self.device_pools();
        let measured = self.each("measuring the process's device storage", |_, rank| {
            let nvml = Arc::clone(&nvml);
            let device = rank.device;
            let pools = devices.get(&device).cloned().unwrap_or_default();

            Box::new(move |_: &mut [Box<dyn Runner>]| {
                let _ = platform::reclaim::flush();
                measure(&nvml, device, &pools)
            })
        })?;

        // The figure is the process's whole on the device: the first of its ranks there reserves
        // it, and the others none.
        let mut counted = BTreeSet::new();
        let reservations: Vec<Reservation> = self
            .ranks
            .iter()
            .zip(measured)
            .map(|(rank, process)| {
                let device = lock(rank).device;
                if !counted.insert(device) {
                    return Reservation {
                        warm: 0,
                        process: 0,
                    };
                }
                Reservation {
                    warm: process,
                    process,
                }
            })
            .collect();
        for (rank, reservation) in self.ranks.iter().zip(&reservations) {
            let rank = lock(rank);
            tracing::info!(
                device = rank.device.0,
                process = reservation.process,
                private = platform::private::reserved_bytes(rank.device),
                "the serving rank settles its process's exact device storage"
            );
            if reservation.process > 0 || !platform::private::has_accounting(rank.device) {
                self.reserve(&rank, reservation.process)?;
            }
        }

        *reserved = reservations;
        drop(reserved);

        // Cold starts with exclusive GPU ownership queue remaining cold startup buckets now that
        // hot graphs are instantiated and warm storage is settled. Co-resident replacements defer
        // cold capture until the predecessor's device storage retires (`Self::warm_up_cold`).
        if !self.defer_cold {
            self.start_local_warm_up_cold();
        }
        Ok(())
    }

    /// Queues background cold bucket captures on this process's local workers at most once.
    fn start_local_warm_up_cold(&self) {
        if self.cold_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let workers: Vec<Arc<Worker>> = self
            .ranks
            .iter()
            .filter_map(|rank| lock(rank).worker.upgrade())
            .collect();
        for worker in workers {
            if let Err(error) = worker.warm_up_cold() {
                tracing::warn!(%error, "could not queue background cold warm-up captures");
            }
        }
    }

    /// Queues deferred background cold bucket captures across this process and every peer once the
    /// predecessor's device storage has retired. Idempotent across repeated calls.
    pub(crate) fn warm_up_cold(&self) {
        if self.cold_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let workers: Vec<Arc<Worker>> = self
            .ranks
            .iter()
            .filter_map(|rank| lock(rank).worker.upgrade())
            .collect();
        for worker in workers {
            if let Err(error) = worker.warm_up_cold() {
                tracing::warn!(%error, "could not queue background cold warm-up captures");
            }
        }
        if !self.remotes.is_empty()
            && let Err(error) = self
                .ask_peers(None, || DataOperation::WarmUpCold)
                .and_then(expect_unit)
        {
            tracing::warn!(%error, "a peer did not queue background cold warm-up captures");
        }
    }

    /// Propagates the head's serving-idle state to this process's local workers without blocking.
    pub(crate) fn set_serving_idle_local(&self, idle: bool) {
        for rank in &self.ranks {
            if let Some(worker) = lock(rank).worker.upgrade() {
                worker.set_serving_idle(idle);
            }
        }
    }

    /// Relays the head's serving-idle transition to every peer's workers.
    pub(crate) fn set_serving_idle_peers(&self, idle: bool) {
        if self.remotes.is_empty() {
            return;
        }
        if let Err(error) = self
            .ask_peers(None, || DataOperation::ServingIdle { idle })
            .and_then(expect_unit)
        {
            tracing::warn!(
                idle,
                %error,
                "a peer did not apply serving-idle state for background cold planning"
            );
        }
    }

    /// What each of this process's ranks reserved as its warm process in its GPU's quota
    /// ([`Self::reserve_serving`]), with the rank's device; none before the ranks reserved.
    pub(crate) fn warm_processes(&self) -> Vec<(DeviceId, u64)> {
        let reserved = lock(&self.reserved);
        self.ranks
            .iter()
            .zip(reserved.iter())
            .map(|(rank, reservation)| (lock(rank).device, reservation.warm))
            .collect()
    }

    /// The index of the first of this process's ranks on each of their devices: the rank whose
    /// reservation holds the process's figures there ([`Reservation`]).
    fn first_ranks(&self) -> BTreeMap<DeviceId, usize> {
        let mut first = BTreeMap::new();
        for (index, rank) in self.ranks.iter().enumerate() {
            first.entry(lock(rank).device).or_insert(index);
        }
        first
    }

    /// The process measured on each device of its ranks ([`measure`]), with the device's
    /// reservation; none before the ranks reserved. Measured on the calling thread, so the
    /// caller measures once the storages it accounts for are allocated or released.
    ///
    /// # Errors
    ///
    /// When NVML cannot state the process's storage on a device.
    fn measure_reserved(&self) -> Result<Vec<(DeviceId, Reservation, u64)>> {
        let reserved: Vec<(DeviceId, Reservation)> = {
            let reservations = lock(&self.reserved);
            self.first_ranks()
                .into_iter()
                .filter_map(|(device, index)| Some((device, *reservations.get(index)?)))
                .collect()
        };
        if reserved.is_empty() {
            return Ok(Vec::new());
        }

        let nvml = Nvml::init()?;
        let devices = self.device_pools();
        reserved
            .into_iter()
            .map(|(device, reservation)| {
                let pools = devices.get(&device).cloned().unwrap_or_default();
                let process = measure(&nvml, device, &pools)?;
                Ok((device, reservation, process))
            })
            .collect()
    }

    /// Each device on which this process now holds more beside its pools and the Storage
    /// Server's storages than its ranks reserved there as their warm process
    /// ([`Self::reserve_serving`]), with the bytes it holds and the warm figure. The warm figure
    /// is the budget for unreferenced module images a generation left: the process keeps them
    /// for a re-attach only within it, and their bytes are charged in the GPU's quota with the
    /// rest of the process ([`Self::settle_process`]). Measured as the reservation was
    /// ([`measure`]), so the caller measures at a quiescent batch boundary once deferred releases
    /// are flushed. None before the ranks reserved, when no reservation states a budget.
    ///
    /// # Errors
    ///
    /// When NVML cannot state the process's storage on a device.
    pub(crate) fn exceeding_reservation(&self) -> Result<Vec<(DeviceId, u64, u64)>> {
        Ok(self
            .measure_reserved()?
            .into_iter()
            .filter(|(_, reservation, process)| *process > reservation.warm)
            .map(|(device, reservation, process)| (device, process, reservation.warm))
            .collect())
    }

    /// Settles this process's `Item::Process` on each device of its ranks to its exact measured
    /// NVML usage (entering each device's exclusive measurement window, flushing deferred
    /// releases, and settling via `WindowEnd`) after a generation boundary released superseded
    /// graphs and trimmed CUDA graph memory or after a co-resident same-PID predecessor retired.
    pub(crate) fn settle_process(&self) -> Result<()> {
        let mut reserved = lock(&self.reserved);
        if reserved.is_empty() {
            return Ok(());
        }
        let _ = platform::reclaim::flush();
        let nvml = Nvml::init()?;
        let devices = self.device_pools();
        for (device, index) in self.first_ranks() {
            let Some(reservation) = reserved.get_mut(index) else {
                continue;
            };
            let pools = devices.get(&device).cloned().unwrap_or_default();
            if platform::private::has_accounting(device) {
                let prior = platform::private::process_bytes(device);
                let window = platform::private::MeasuredWindow::enter(
                    device,
                    platform::private::StorageTag::Process,
                    prior,
                )?;
                let measured = measure(&nvml, device, &pools)?;
                window.settle_total(measured)?;
                if measured != reservation.process {
                    tracing::info!(
                        device = device.0,
                        before = reservation.process,
                        after = measured,
                        "settled exact process device storage"
                    );
                }
                reservation.process = measured;
                reservation.warm = reservation.warm.min(measured);
            } else {
                let measured = measure(&nvml, device, &pools)?;
                if measured < reservation.process {
                    self.reserve(&lock(&self.ranks[index]), measured)?;
                    reservation.process = measured;
                    reservation.warm = reservation.warm.min(measured);
                }
            }
        }
        Ok(())
    }

    /// Re-settles exact `Item::Process` bytes on both local ranks and any remote peers after a
    /// co-resident predecessor epoch retires.
    pub(crate) fn settle_process_all(&self) -> Result<()> {
        self.settle_process()?;
        if !self.remotes.is_empty() {
            let responses = self.ask_peers(None, || DataOperation::SettleProcess)?;
            expect_unit(responses)?;
        }
        Ok(())
    }

    /// States, at the end of an update (`ended`, which names it), the GPU's ledger beside the
    /// driver on each device of the ranks: the bytes every quota of the GPU counts
    /// ([`StorageClient::gpu_ledger`]), the bytes the driver states in use (`cuMemGetInfo`), and
    /// the bytes in use the ledger does not count. Every device allocation of every process on
    /// the GPU is to be charged to its ledger, so the difference is a fixed cost of the device
    /// (the driver's own), and an update after which unaccounted memory (`max(0, used - ledger)`)
    /// grew left device memory no one accounts for: that update is named with a warning.
    ///
    /// Negative differences (`ledger > used`, for example while two same-PID epochs briefly
    /// overlap) mean zero unaccounted device memory; shrinking a negative over-count toward zero
    /// is never reported as unaccounted growth.
    ///
    /// The two figures are read one after the other while the device serves, so an allocation
    /// charged between them shows as a passing difference that the next update's line
    /// corrects; a leak stays.
    pub(crate) fn state_ledger(&self, ended: &str) {
        self.record_ledger(ended, true);
    }

    /// Refreshes the per-device unaccounted-memory baseline after post-retirement process
    /// settlement (`ended`) without warning on the co-resident to solo baseline transition.
    pub(crate) fn refresh_ledger_baseline(&self, ended: &str) {
        self.record_ledger(ended, false);
    }

    fn record_ledger(&self, ended: &str, warn_on_growth: bool) {
        let mut devices: BTreeMap<DeviceId, Arc<StorageClient>> = BTreeMap::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            devices
                .entry(rank.device)
                .or_insert_with(|| Arc::clone(&rank.client));
        }

        let mut unaccounted = lock(&self.unaccounted);
        for (device, client) in devices {
            let measured = client.gpu_ledger(device).and_then(|ledger| {
                let info = device.memory_info()?;
                Ok((ledger, info.total.saturating_sub(info.free)))
            });
            let (ledger, used) = match measured {
                Ok(measured) => measured,
                Err(error) => {
                    tracing::warn!(
                        device = device.0,
                        ended,
                        %error,
                        "the GPU's ledger and the driver's use were not read at an update's end"
                    );
                    continue;
                }
            };
            let previous = unaccounted.get(&device).copied();
            let (difference, unaccounted_now, grown) =
                ledger_unaccounted_step(used, ledger, previous);
            unaccounted.insert(device, unaccounted_now);
            tracing::info!(
                device = device.0,
                ended,
                ledger,
                used,
                difference,
                unaccounted = unaccounted_now,
                grown,
                "the GPU's ledger beside the driver's use at an update's end"
            );
            if warn_on_growth && let Some(grown) = grown.filter(|grown| *grown > 0) {
                tracing::warn!(
                    device = device.0,
                    ended,
                    grown,
                    difference,
                    unaccounted = unaccounted_now,
                    "the device memory the GPU's ledger does not count grew over this update"
                );
            }
        }
    }

    /// States `process` bytes as `rank`'s process (`Item::Process`) in its GPU's quota.
    ///
    /// Routes through `device`'s registered exclusive measurement window (`WindowEnd`) whenever
    /// available so `Item::Process` is owned solely by the dedicated window connection and never
    /// leaves a stale peak on the main rank connection.
    fn reserve(&self, rank: &Rank, process: u64) -> Result<()> {
        if platform::private::has_accounting(rank.device) {
            let prior = platform::private::process_bytes(rank.device);
            let window = platform::private::MeasuredWindow::enter(
                rank.device,
                platform::private::StorageTag::Process,
                prior,
            )?;
            window.settle_total(process)?;
            return Ok(());
        }

        let total = rank.device.memory_info()?.total;
        rank.client.reserve(
            rank.device,
            total,
            quota_limit(total, rank.fraction),
            vec![(StorageTag::Process, process)],
        )?;
        Ok(())
    }

    /// Why this epoch must end, once a change of its mappings failed part of the way.
    pub(crate) fn poisoned(&self) -> Option<String> {
        lock(&self.poisoned).clone()
    }

    /// The target the ranks serve now.
    pub(super) fn target(&self) -> Target {
        lock(&self.target).clone()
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
        !self.remotes.is_empty()
    }

    /// Waits for every peer to finish compiling and reading generation `generation`'s modules from
    /// disk off-boundary, returning whether any peer needs a CUDA driver load inside the scheduler
    /// node's batch boundary.
    pub(crate) fn await_peer_modules(&self, generation: u64) -> Result<bool> {
        if self.remotes.is_empty() {
            return Ok(false);
        }
        let responses = self.ask_peers(None, || DataOperation::AwaitModules { generation })?;
        Ok(collect_replies(responses, |reply| match reply {
            OperatedReply::Bool(needs) => Ok(needs),
            other => Err(other),
        })?
        .into_iter()
        .any(|needs| needs))
    }

    /// Loads previously staged modules for generation `generation` on every peer while the
    /// scheduler node holds a batch boundary.
    pub(crate) fn load_peer_modules(&self, generation: u64) -> Result<()> {
        if self.remotes.is_empty() {
            return Ok(());
        }
        let responses = self.ask_peers(None, || DataOperation::LoadModules { generation })?;
        expect_unit(responses)
    }

    /// Reclaims evicted GPU module images and retired page-locked buffers on every peer while the
    /// scheduler node holds a quiescent batch boundary.
    pub(crate) fn reclaim_peers(&self) -> Result<()> {
        if self.remotes.is_empty() {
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
                let rank = lock(rank);
                let group = rank.worker.upgrade()?.group();
                Some(served(group, rank.encodes, &rank.serving))
            })
            .collect()
    }

    /// What the ranks' devices map now, one entry per device in the order of its first rank, as
    /// the process's metrics report it: the limit of the GPU's quota the mappings are reserved
    /// against, the bytes each pool of the device's allocators maps (`GraphPool::usage`), and
    /// the bytes the planes of the ranks' KV regions map, as the pool [`KV_POOL`]. The ranks of
    /// one device add up.
    ///
    /// Every figure is a gauge its owner published at its last change ([`Gauge`]), so the
    /// control thread that takes the sample once a second takes no rank, pool or cache, which
    /// their owners hold across long work, and states every rank.
    /// Where each rank's loads took its weights from since the rank started, as the process's
    /// metrics report it: the bytes read from the checkpoint, the bytes the Storage Server
    /// derived on the rank's GPU from the host's retained copies, and the weights published from
    /// reads. Each store's counters take its lock only for the read.
    pub(crate) fn weights(&self) -> Vec<WeightLoad> {
        self.gauges
            .iter()
            .map(|gauge| {
                let (rank, device) = gauge.rank;
                WeightLoad {
                    rank,
                    device: u32::try_from(device.0).unwrap_or(u32::MAX),
                    checkpoint_bytes: gauge.weights.checkpoint_bytes(),
                    derived_bytes: gauge.weights.derived_bytes(),
                    published: gauge.weights.published() as u64,
                }
            })
            .collect()
    }

    pub(crate) fn memory(&self) -> Vec<DeviceMemory> {
        let mut devices: Vec<DeviceMemory> = Vec::new();
        for gauge in &self.gauges {
            let mut stated = gauge.pools.report();
            if let Some(kv) = &gauge.kv {
                stated.pools.push(PoolMemory {
                    pool: KV_POOL.to_owned(),
                    mapped: kv.load(Ordering::Relaxed),
                });
            }

            match devices
                .iter_mut()
                .find(|device| device.device == stated.device)
            {
                Some(device) => {
                    for pool in stated.pools {
                        match device.pools.iter_mut().find(|held| held.pool == pool.pool) {
                            Some(held) => held.mapped += pool.mapped,
                            None => device.pools.push(pool),
                        }
                    }
                }
                None => devices.push(stated),
            }
        }
        devices
    }

    /// Suspends the graph pools of every rank between two of its worker's jobs: what a sleep
    /// gives back beside the cache, and what a load the free storage does not hold takes. The
    /// pools' reservation in the quota drops with them. The caller has paused the schedulers,
    /// since nothing may replay a graph until the restore.
    ///
    /// # Errors
    ///
    /// When a device refuses; the pools suspended before stay so, and a restore brings them back.
    pub(crate) fn suspend_graphs(&self) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::SuspendGraphs)?;
        let here = self.suspend_here();
        both(here, expect_unit(responses)).map(drop)
    }

    /// [`Self::suspend_graphs`] on this process's ranks.
    fn suspend_here(&self) -> Result<()> {
        if self.suspended.swap(true, Ordering::AcqRel) {
            return Ok(());
        }

        self.each("suspending the graph pools", |_, rank| {
            let graphs = Arc::clone(&rank.graphs);
            Box::new(move |_: &mut [Box<dyn Runner>]| {
                let mut graphs = lock(&graphs);
                // The worker runs this between two jobs; the observation states that the device
                // ran every use the rank gave it, which the region permission map asks of each
                // block it suspends.
                let quiet = platform::quiesce(graphs.device())?;
                graphs.suspend(&quiet)?;
                crate::profiling::storage_remapped();
                Ok(())
            })
        })?;

        tracing::info!("the graph pools gave their storage back at unchanged addresses");
        Ok(())
    }

    /// Restores what [`Self::suspend_graphs`] gave back, at the addresses the graphs hold, and
    /// has the runners recompute what they derive from weights that changed meanwhile. Each
    /// graph's executable is instantiated again before its next replay.
    ///
    /// # Errors
    ///
    /// When a device or the quota refuses, naming the pool; the restore may be tried again, and
    /// the schedulers stay paused until it succeeded.
    pub(crate) fn restore_graphs(&self) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::RestoreGraphs)?;
        let here = self.restore_here();
        both(here, expect_unit(responses)).map(drop)
    }

    /// [`Self::restore_graphs`] on this process's ranks.
    fn restore_here(&self) -> Result<()> {
        if !self.suspended.load(Ordering::Acquire) {
            return Ok(());
        }

        let stale = self.derived_stale.load(Ordering::Acquire);
        self.each("restoring the graph pools", |_, rank| {
            let graphs = Arc::clone(&rank.graphs);
            Box::new(move |runners: &mut [Box<dyn Runner>]| {
                {
                    let mut graphs = lock(&graphs);
                    // Nothing replayed since the suspension; a refused restore suspends the pools
                    // restored before it again under this observation.
                    let quiet = platform::quiesce(graphs.device())?;
                    graphs.restore(&quiet)?;
                }
                crate::profiling::storage_remapped();

                if stale {
                    for runner in runners.iter_mut() {
                        runner.weights_changed()?;
                    }
                }
                Ok(())
            })
        })?;

        self.derived_stale.store(false, Ordering::Release);
        self.suspended.store(false, Ordering::Release);
        tracing::info!("the graph pools took their storage back at the addresses the graphs hold");
        Ok(())
    }

    /// Instantiates every graph of the warm-up, on every rank, the peers' included
    /// ([`Self::instantiate_here`]), before the KV cache takes the quota past its fewest segments
    /// (`crate::process::epoch::settle_warm`): an epoch update's target only once its predecessor
    /// exited (`crate::process::epoch::settle`).
    ///
    /// # Errors
    ///
    /// As [`Self::instantiate_here`], or a peer's failure.
    pub(crate) fn instantiate_graphs(&self) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::InstantiateGraphs)?;
        let here = self.instantiate_here();
        both(here, expect_unit(responses)).map(drop)
    }

    /// [`Self::instantiate_graphs`] on this process's ranks. Individual `cuGraphInstantiate` calls
    /// serialize through `platform::driver_gate::enter_background()` inside [`Graphs::instantiate`]
    /// so co-resident serving collectives retain strict priority without blind sleeping.
    fn instantiate_here(&self) -> Result<()> {
        self.each("instantiating the warm-up's graphs", |_, rank| {
            let (number, device) = (rank.rank, rank.device);
            Box::new(move |runners: &mut [Box<dyn Runner>]| {
                let before = platform::private::process_bytes(device);
                // The driver's host memory of the warm-up's graphs lies in the capture arena with
                // that of every later generation's, so the boundary that replaces them returns it
                // (`crate::heap`); the worker allocates in its own arena again once they are done.
                crate::heap::on_capture_side(|| {
                    runners
                        .iter()
                        .try_for_each(|runner| runner.graphs().instantiate())
                })?;
                let took = platform::private::process_bytes(device).saturating_sub(before);
                tracing::info!(
                    rank = number,
                    device = device.0,
                    took,
                    "the warm-up instantiated its graphs"
                );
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
        let rank = self.ranks.iter().map(|rank| lock(rank)).find(|rank| {
            rank.worker
                .upgrade()
                .is_some_and(|held| Arc::ptr_eq(&held, worker))
        })?;
        let graphs = Arc::clone(&rank.graphs);
        drop(rank);

        lock(&graphs).runner_of(address)
    }

    /// Maps on the device of `worker`'s rank a region of `bytes` for its runner `runner`'s shape
    /// under kernel generation `generation` (`GraphPool::open_region`).
    ///
    /// # Errors
    ///
    /// A worker of no rank of this process, or the pool's refusal.
    pub(crate) fn open_region(
        &self,
        worker: &Arc<Worker>,
        runner: crate::runner::RunnerId,
        generation: u64,
        bytes: u64,
    ) -> Result<platform::Lease> {
        let rank = self
            .ranks
            .iter()
            .map(|rank| lock(rank))
            .find(|rank| {
                rank.worker
                    .upgrade()
                    .is_some_and(|held| Arc::ptr_eq(&held, worker))
            })
            .ok_or(Error::State("the worker serves no rank of this process"))?;
        let graphs = Arc::clone(&rank.graphs);
        drop(rank);

        lock(&graphs).open_region(runner, generation, bytes)
    }

    /// Kernel generation `generation` committed: on every rank of this process, each region it
    /// mapped becomes its runner's and the replaced one is given back
    /// (`GraphPool::commit_regions`). A peer gives its own back as its process commits.
    ///
    /// # Errors
    ///
    /// The first pool's refusal; every rank's are given back all the same.
    pub(crate) fn commit_regions(&self, generation: u64) -> Result<()> {
        self.each_pool(|pool| pool.commit_regions(generation))
    }

    /// Gives back every region kernel generation `generation` mapped on this process's ranks
    /// (`GraphPool::release_regions`).
    ///
    /// # Errors
    ///
    /// The first pool's refusal; every rank's are given back all the same.
    pub(crate) fn release_regions(&self, generation: u64) -> Result<()> {
        self.each_pool(|pool| pool.release_regions(generation))
    }

    /// Gives back every region a kernel generation before `generation` mapped on this process's
    /// ranks (`GraphPool::release_regions_before`).
    ///
    /// # Errors
    ///
    /// The first pool's refusal; every rank's are given back all the same.
    pub(crate) fn release_regions_before(&self, generation: u64) -> Result<()> {
        self.each_pool(|pool| pool.release_regions_before(generation))
    }

    /// Calls `operation` on every rank's graph pool, whatever an earlier one returned, and
    /// returns the first error.
    fn each_pool(&self, operation: impl Fn(&mut GraphPool) -> Result<()>) -> Result<()> {
        let mut first = Ok(());
        for rank in &self.ranks {
            let graphs = Arc::clone(&lock(rank).graphs);
            let result = operation(&mut lock(&graphs));
            if first.is_ok() {
                first = result;
            }
        }
        first
    }

    /// Executes a peer data-plane operation owned by this binding and returns its named-field
    /// MessagePack encoding (`service::msgpack::encode`), or returns `Err(operation)` when the
    /// operation belongs to another subsystem.
    pub(crate) fn run_data_operation(
        &self,
        operation: DataOperation,
    ) -> anyhow::Result<std::result::Result<Vec<u8>, DataOperation>> {
        use DataOperation as Op;

        let encoded = match operation {
            Op::ReleaseSegments {
                groups,
                region,
                from,
                bounded_mapped,
            } => {
                let released = self.release_segments_bounded(
                    &groups,
                    region,
                    from,
                    bounded_mapped.unwrap_or(from),
                )?;
                let devices: Vec<u32> = released
                    .into_iter()
                    .flat_map(|(_, devices)| devices)
                    .collect();
                service::msgpack::encode(&devices)
            }
            Op::CreateSegments { groups, region, to } => {
                service::msgpack::encode(&self.create_segments(&groups, region, to)?)
            }
            Op::ImportSegments { groups, region, to } => {
                service::msgpack::encode(&self.import_segments(&groups, region, to)?)
            }
            Op::SegmentTables { groups, region } => {
                service::msgpack::encode(&self.segment_tables(&groups, region)?)
            }
            Op::Places { groups } => service::msgpack::encode(&self.places_here(groups.as_deref())),
            Op::FittingSegments { groups, region } => {
                service::msgpack::encode(&self.fitting_here(&groups, region)?)
            }
            Op::DeviceRooms { groups, region } => {
                service::msgpack::encode(&self.device_rooms(&groups, region)?)
            }
            Op::DualPoolUnits { groups, region } => {
                service::msgpack::encode(&self.dual_pool_units(&groups, region)?)
            }
            Op::PremapDualBuffers { groups, region } => {
                service::msgpack::encode(&self.premap_dual_buffers(&groups, region)?)
            }
            Op::MapFreeSegments {
                groups,
                region,
                count,
            } => service::msgpack::encode(&self.map_free_segments(&groups, region, count)?),
            Op::MigrateDualSegments {
                groups,
                target_region,
                count,
            } => service::msgpack::encode(&self.migrate_dual_segments(
                &groups,
                target_region,
                count,
            )?),
            Op::DualReclaimInfo { groups, region } => {
                service::msgpack::encode(&self.dual_reclaim_info(&groups, region)?)
            }
            Op::ParkDualSegments {
                groups,
                region,
                count,
            } => service::msgpack::encode(&self.park_dual_segments(&groups, region, count)?),
            Op::RehomeDualSegments { groups, region } => {
                service::msgpack::encode(&self.rehome_dual_segments(&groups, region)?)
            }
            Op::SetDualRwDemand {
                groups,
                region,
                demand_segments,
            } => {
                self.set_dual_rw_demand(&groups, region, demand_segments)?;
                service::msgpack::encode(&())
            }
            Op::LoweredLimits { fractions } => {
                service::msgpack::encode(&self.lowered_here(&fractions)?)
            }
            Op::SetFractions { fractions } => {
                service::msgpack::encode(&self.set_fractions_here(&fractions)?)
            }
            Op::Sleep => service::msgpack::encode(&self.sleep()?),
            Op::SuspendGraphs => service::msgpack::encode(&self.suspend_graphs()?),
            Op::RestoreGraphs => service::msgpack::encode(&self.restore_graphs()?),
            Op::ReserveServing => service::msgpack::encode(&self.reserve_serving()?),
            Op::SettleProcess => {
                self.settle_process()?;
                service::msgpack::encode(&())
            }
            Op::WarmUpCold => {
                self.start_local_warm_up_cold();
                service::msgpack::encode(&())
            }
            Op::ServingIdle { idle } => {
                self.set_serving_idle_local(idle);
                service::msgpack::encode(&())
            }
            Op::InstantiateGraphs => service::msgpack::encode(&self.instantiate_graphs()?),
            Op::CommitExperts { order } => service::msgpack::encode(&self.commit_experts(&order)?),
            Op::ServingOrder => {
                let wire: Vec<(u8, bool, Vec<String>)> = self
                    .served_here()
                    .into_iter()
                    .map(|(group, encodes, keys)| (group.0, encodes, keys))
                    .collect();
                service::msgpack::encode(&wire)
            }
            other => return Ok(Err(other)),
        };
        encoded
            .map(Ok)
            .map_err(|error| anyhow::anyhow!("encoding the operation's value: {error}"))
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

/// Computes the signed `used - ledger` difference, true unaccounted device memory
/// (`max(0, used - ledger)`), and growth in unaccounted memory since `previous_unaccounted`.
///
/// Negative differences (`ledger > used`) mean zero unaccounted device memory, so narrowing a
/// transient over-count toward zero is never reported as unaccounted growth.
fn ledger_unaccounted_step(
    used: u64,
    ledger: u64,
    previous_unaccounted: Option<i64>,
) -> (i64, i64, Option<i64>) {
    let difference = used as i64 - ledger as i64;
    let unaccounted = difference.max(0);
    let grown = previous_unaccounted.map(|before| unaccounted - before);
    (difference, unaccounted, grown)
}

#[cfg(test)]
mod tests;
