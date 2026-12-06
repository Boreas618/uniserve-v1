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
//! Each returns its ranks' segment tables ([`crate::memory::pool::info::CacheTable`]), whose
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
use crate::memory::client::{StorageClient, quota_limit};
use crate::memory::division::{self, process_bytes};
use crate::memory::graph_pool::{GraphPool, Usage};
use crate::memory::pool::KvCacheMemory;
use crate::memory::pool::info::CacheTable;
use crate::memory::reload::{MetaWeights, Reload, paired};
use crate::memory::room::{self, DeviceRoom};
use crate::memory::weights::WeightStore;
use crate::worker::completion::Status;
use nn::WeightKey;
use platform::{DeviceId, Nvml, Stream};
use proto::request::wire::{DeviceMemory, PoolMemory, WeightLoad};
use service::lock;
use storage::StorageTag;
use storage::runtime::GroupId;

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
        weights: &dyn nn::RetainedWeights,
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
        weights: &dyn nn::RetainedWeights,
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
    /// reservation states with it (`WorkerGroupConfig::device_fraction`), with `lent` added.
    pub fraction: f64,
    /// The part of `fraction` an epoch update lends the deployment's quota beside the share of
    /// the device the deployment states: the serving engine's while the update raised its limit,
    /// a target's from its start until it returned the lend. The warm processes and the graph
    /// pools may take it; the KV cache never grows into it ([`cache_room`]), so the serving
    /// cache keeps its size through an update and the lend can be returned.
    pub lent: f64,
    /// The rank's Storage Server client.
    pub client: Arc<StorageClient>,
    /// The weights the rank serves from, which a second load publishes beside.
    pub weights: Arc<WeightStore>,
    /// The rank's KV cache, on a rank that keeps one.
    pub cache: Option<Arc<Mutex<KvCacheMemory>>>,
    /// The device's graph and resident pools.
    pub graphs: Arc<Mutex<GraphPool>>,
    /// A stream of the device that only the weight binding's control operations issue on: the
    /// resets of the units of segments created again.
    pub stream: Stream,
    /// The device bytes of the rank's communicators that NVML attributes to no process, as their
    /// owner states them: what a measurement of the process adds to NVML's figure.
    pub unattributed: u64,
    /// The graphs part of the rank's standing update room: the device bytes the instantiations
    /// of every graph its runners serve take (`Graphs::update_bytes`), measured once the start
    /// instantiated them ([`WeightBinding::instantiate_graphs`]). A generation update that keeps the runners' shapes instantiates its
    /// graphs beside the serving ones in it. The driver holds it from the warm-up on, which
    /// instantiates every graph a second time and releases the copies, whose memory the driver
    /// keeps for later instantiations (`Graphs::instantiate`): the measurement of the process
    /// counts it, so the KV cache never grows into it and an update finds it without giving
    /// back a segment ([`WeightBinding::update_rooms`]). The room's other part, the planning region, is
    /// device memory the process holds from the worker's start (`Graphs::planning`), which the
    /// measurement counts too.
    pub update_reserve: u64,
    /// The growth part of the rank's standing update room: the device bytes a generation
    /// allocates beside serving outside its graphs, reserved in the GPU's quota as part of the
    /// process's `StorageTag::Process` and left free on the device, so the KV cache never grows into
    /// it ([`WeightBinding::reserve_serving`]). It is the sum of three measured figures: the
    /// bytes the rank's kernel modules took when its start loaded them (`modules`), which a
    /// generation of other kernel sources loads again beside the serving ones, the storage of
    /// its runners' serving shapes (`storage`, `Runner::shape_storage`), which a generation of
    /// other graph options of the same extents allocates again beside serving, and the storage
    /// its package's constants took (`published`), which a generation of another package
    /// publishes again beside the serving ones and is lent out of the reservation for
    /// ([`WeightBinding::lend_published`]).
    pub growth_reserve: Growth,
    /// The bytes of the device's `StorageTag::Process` lent to the storages of the generation this
    /// engine prepares ([`WeightBinding::lend_published`]): out of its quota's reservations
    /// under an unchanged limit, and not the KV cache's room ([`cache_room`]). Every rank of the
    /// device states the device's figure; zero once the update ended
    /// ([`WeightBinding::settle_process`]).
    pub lent_bytes: u64,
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

pub(crate) use crate::memory::room::{ProcessUse, Room, UpdateRoom};

/// The growth part of a rank's standing update room ([`Rank::growth_reserve`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Growth {
    /// The device bytes the rank's kernel modules took at its start (NVML's figure of the
    /// process on the device across the load).
    pub modules: u64,
    /// The device bytes its runners' serving shapes allocate beside their regions, measured once
    /// the start instantiated their graphs ([`WeightBinding::instantiate_graphs`]).
    pub storage: u64,
    /// The device bytes its start's load published for the constants its deployment package
    /// copied from the host while it opened, at what their allocations take
    /// (`WeightStore::package_bytes`).
    pub published: u64,
}

impl Growth {
    /// The bytes the growth part holds.
    pub(crate) fn bytes(self) -> u64 {
        self.modules
            .saturating_add(self.storage)
            .saturating_add(self.published)
    }
}

/// What one rank's process holds in its GPU's quota beside its pools and the Storage Server's
/// storages, as `StorageTag::Process`. The process's first rank on a device holds the device's figures
/// and its other ranks there none, since NVML states the process whole.
#[derive(Clone, Copy)]
struct Reservation {
    /// The process as measured when the rank started to serve: the budget within which the
    /// process keeps unreferenced module images for a re-attach
    /// ([`WeightBinding::exceeding_reservation`]).
    warm: u64,
    /// The growth parts of the standing update rooms of the process's ranks on the device
    /// ([`Rank::growth_reserve`]), which the reservation holds beside what the process measures.
    growth: u64,
    /// What `StorageTag::Process` reserves for the process now: the warm figure with the growth part
    /// at first, raised to what the process measures when a generation's preparation allocated
    /// past it ([`WeightBinding::charge_process`]), and set to what the process measures with
    /// the growth part once a commit, rollback or discard released the superseded storages
    /// ([`WeightBinding::settle_process`]): the GPU's quota counts what the process holds on the
    /// device through every generation update with the room the next one takes, and a growth
    /// the quota cannot hold fails the update instead of passing the quota unseen.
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
    tensors: BTreeMap<String, nn::Tensor>,
}

/// The weight binding of one process: every rank it holds.
pub(crate) struct WeightBinding {
    ranks: Vec<Mutex<Rank>>,
    /// The links to the epoch's other main processes, each with the worker groups it holds ranks
    /// of, in the order of their first ranks; none on a peer and on an epoch of one process.
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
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
    let free = rank.device.memory_info()?.free;

    Ok(Room::of(&quota, free, rank.client.epoch()))
}

/// The room `rank`'s KV cache may take on its device: the quota's room ([`room_of`]) without the
/// bytes of the limit an epoch update lends (`Rank::lent`) and the bytes of the device's
/// `StorageTag::Process` lent to the storages of the generation the engine prepares
/// (`Rank::lent_bytes`), which the cache never grows into. A cache that holds more than the
/// share leaves shows the excess as `Room::quota_deficit`: what it gives back before the lend
/// can be returned.
///
/// # Errors
///
/// When the rank's quota or device cannot be read.
fn cache_room(rank: &Rank) -> Result<Room> {
    let room = room_of(rank)?;
    if rank.lent <= 0.0 && rank.lent_bytes == 0 {
        return Ok(room);
    }
    let epoch = if rank.lent > 0.0 {
        lent_bytes(rank.device.memory_info()?.total, rank.fraction, rank.lent)
    } else {
        0
    };
    Ok(room.lending(epoch.saturating_add(rank.lent_bytes)))
}

/// The bytes of a quota limit of `fraction` of a device of `total` bytes that the `lent` part of
/// it holds: the limit less the limit of the share beside the lend.
fn lent_bytes(total: u64, fraction: f64, lent: f64) -> u64 {
    quota_limit(total, fraction).saturating_sub(quota_limit(total, (fraction - lent).max(0.0)))
}

/// The pools of a process's ranks on one device, and the bytes a measurement of the process adds
/// to NVML's figure there: those ranks' communicators' that NVML attributes to no process, their
/// process-owned writable tables and their standing update rooms' graphs part
/// (`Rank::update_reserve`).
type DevicePools = (Vec<Arc<Mutex<GraphPool>>>, u64);

/// The bytes this process holds on `device` beside `pools`, those of every rank of the process
/// there, and the Storage Server's storages, with `unattributed` added
/// ([`process_bytes`]). Each pool is locked only while its mapped bytes are read.
pub(crate) fn measure(
    nvml: &Nvml,
    device: DeviceId,
    pools: &[Arc<Mutex<GraphPool>>],
    unattributed: u64,
) -> Result<u64> {
    let mapped = pools.iter().map(|pool| lock(pool).mapped()).sum();
    process_bytes(nvml, device, mapped, unattributed)
}

/// What `cache`'s memory of the device region `region` is made of and how many of its segments
/// exist: its KV planes (`KvCacheMemory::segment_table`); none for memory that
/// is not split or a region that is none of the cache's.
fn segment_table(cache: &KvCacheMemory, region: u8) -> Option<CacheTable> {
    cache.segment_table(region).map(|(table, _)| table)
}

/// Publishes the bytes `cache` maps on the device to the rank's KV gauge `gauge` ([`Gauge`]),
/// after a change of the cache's segments.
fn publish(gauge: Option<&AtomicU64>, cache: &KvCacheMemory) {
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
    host: (usize, crate::memory::derive::host::HostShare),
) -> Result<Vec<(WeightKey, bool)>> {
    // The weights of the target that copies of what the host's GPUs retain give whole (an
    // expert this rank does not hold, from the peer GPU that does) are derived on this rank's
    // GPU before the load, which then maps them; the rest it rearranges or reads.
    let meta = MetaWeights::new();
    model.load(target, &meta).map_err(Error::Invalid)?;
    let derived = crate::memory::derive::derive(weights, &meta.into_loads(), &[], host)?;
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
        }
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

    /// What a generation update asks of every rank's device, this process's (`extra`, each
    /// rank's bytes beside what serves, by its device) then each peer's, in rank order
    /// ([`UpdateRoom`]); a peer measures its own runners under `options`, the generation's graph
    /// options where they differ from the serving ones, and counts every graph of a runner they
    /// keep the shape of.
    ///
    /// # Errors
    ///
    /// When a rank's quota or device cannot be read, here or on a peer's host.
    pub(crate) fn update_rooms(
        &self,
        options: Option<&proto::config::GraphOptions>,
        extra: impl Fn(DeviceId) -> u64,
    ) -> Result<Vec<UpdateRoom>> {
        let responses = self.ask_peers(None, || DataOperation::UpdateRoom {
            options: options.cloned(),
        })?;
        let here = self.update_rooms_here(extra);
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::UpdateRooms(rooms) => Ok(rooms),
            other => Err(other),
        });
        let (mut rooms, peers) = both(here, peers)?;
        rooms.extend(peers.into_iter().flatten());
        Ok(rooms)
    }

    /// [`Self::update_rooms`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// When a rank's quota or device cannot be read.
    pub(crate) fn update_rooms_here(
        &self,
        extra: impl Fn(DeviceId) -> u64,
    ) -> Result<Vec<UpdateRoom>> {
        // The standing update rooms of each device's ranks, which their process reserves in the
        // GPU's quota: the graphs part, which the driver holds for instantiations, and the growth
        // part, which the device keeps free.
        let mut reserves: BTreeMap<DeviceId, (u64, u64)> = BTreeMap::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            let (graphs, growth) = reserves.entry(rank.device).or_default();
            *graphs += rank.update_reserve;
            *growth += rank.growth_reserve.bytes();
        }

        let mut rooms = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            let rank = lock(rank);
            let room = room_of(&rank)?;
            let reserve = reserves.get(&rank.device).copied().unwrap_or_default();

            rooms.push(UpdateRoom::of(
                rank.device.uuid()?.0,
                extra(rank.device),
                &room,
                reserve,
            ));
        }
        Ok(rooms)
    }

    /// The bytes the part of each GPU's quota limit the KV cache may fill falls by when every
    /// rank's share of its GPU becomes `fractions`'s, by the rank's number, of this process's
    /// ranks then every peer's: the room the KV cache must leave on the GPU ([`cache_room`])
    /// before the lower limit is reserved under ([`Self::set_fractions`]). The lend beside the
    /// share (`Rank::lent`) is none of the cache's, so a lend that ends with the share unchanged
    /// names no GPU. A GPU whose share does not fall is not named.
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
            let held = (rank.fraction - rank.lent).max(0.0);
            let fall = quota_limit(total, held).saturating_sub(quota_limit(total, fraction));
            if fall > 0 {
                lowered.insert(rank.device.uuid()?.0, fall);
            }
        }
        Ok(lowered)
    }

    /// Every rank's share of its GPU from now on, `fractions`'s by the rank's number, and the
    /// fraction `lent` an epoch update lends the quota beside it (`Rank::lent`, zero once the
    /// update ended), this process's ranks then every peer's: each rank's reservation and its
    /// graph pools' reservations restate the limit of the share with the lend, which the Storage
    /// Server holds the GPU's quota to. The caller gave back first what the lower limit leaves
    /// no room for ([`Self::lowered_limits`]).
    ///
    /// # Errors
    ///
    /// The quota's refusal of a rank's reservation under the new limit, or a rank whose device
    /// cannot be read, here or on a peer's host.
    pub(crate) fn set_fractions(&self, fractions: &BTreeMap<u32, f64>, lent: f64) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::SetFractions {
            fractions: fractions.clone(),
            lent,
        })?;
        let here = self.set_fractions_here(fractions, lent);
        both(here, expect_unit(responses))?;
        Ok(())
    }

    /// [`Self::set_fractions`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// As [`Self::set_fractions`].
    pub(super) fn set_fractions_here(
        &self,
        fractions: &BTreeMap<u32, f64>,
        lent: f64,
    ) -> Result<()> {
        let reserved = lock(&self.reserved).clone();
        for (index, rank) in self.ranks.iter().enumerate() {
            let mut rank = lock(rank);
            let held = share(fractions, rank.rank)?;
            // A lend past the whole device is what the device holds beside the share.
            rank.fraction = (held + lent.max(0.0)).min(1.0);
            rank.lent = rank.fraction - held;
            let total = rank.device.memory_info()?.total;
            lock(&rank.graphs).set_limit(quota_limit(total, rank.fraction));
            if let Some(reservation) = reserved.get(index) {
                self.reserve(&rank, reservation.process)?;
            }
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

    /// The pools of this process's ranks on each of their devices, with the bytes of those
    /// ranks' communicators that NVML attributes to no process and their process-owned writable
    /// tables (which `Storage::retainable` includes in `platform::created_bytes` even though they
    /// are not published to the Storage Server): what every measurement of the process on the
    /// device takes out of NVML's figure and adds back to it ([`measure`]). The standing update
    /// rooms' graphs part (`Rank::update_reserve`) is in NVML's figure already: the driver holds
    /// it from the warm-up on (`Graphs::instantiate`).
    fn device_pools(&self) -> BTreeMap<DeviceId, DevicePools> {
        let mut devices: BTreeMap<DeviceId, DevicePools> = BTreeMap::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            let (pools, unattributed) = devices.entry(rank.device).or_default();
            pools.push(Arc::clone(&rank.graphs));
            *unattributed = unattributed
                .saturating_add(rank.unattributed)
                .saturating_add(rank.weights.table_bytes());
        }
        devices
    }

    /// Reserves what the process holds on each of its ranks' devices beside their pools and the
    /// Storage Server's storages in the device's quota, as the ranks start to serve: its CUDA
    /// context, its kernels and its communicators, measured once the worker has passed every job
    /// before it. The process's first rank on a device reserves the figure and its other ranks
    /// there none, since NVML states the process whole. From here on the quota binds the whole
    /// rank, so a storage that would take the deployment past it is refused at the Storage Server
    /// and not found out by the device.
    ///
    /// Reserved once: a process that already reserved keeps its figures, and a standby reserves
    /// when it is promoted, because until then the quota counts what it maps of its predecessor.
    ///
    /// # Errors
    ///
    /// When a rank's process does not fit its quota, or NVML cannot state the process's storage.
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
            let (pools, unattributed) = devices.get(&device).cloned().unwrap_or_default();

            Box::new(move |_: &mut [Box<dyn Runner>]| measure(&nvml, device, &pools, unattributed))
        })?;

        // The growth parts of the standing update rooms of each device's ranks, which the
        // process's reservation there holds beside what it measures.
        let mut growths: BTreeMap<DeviceId, u64> = BTreeMap::new();
        for rank in &self.ranks {
            let rank = lock(rank);
            *growths.entry(rank.device).or_default() += rank.growth_reserve.bytes();
        }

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
                        growth: 0,
                        process: 0,
                    };
                }
                let growth = growths.get(&device).copied().unwrap_or(0);
                Reservation {
                    warm: process,
                    growth,
                    process: process.saturating_add(growth),
                }
            })
            .collect();
        for (rank, reservation) in self.ranks.iter().zip(&reservations) {
            let rank = lock(rank);
            // The process's figure counts the rank's standing update room: its planning region
            // as device memory the process holds, its graphs part as `update_reserve`, which the
            // driver holds, and its growth part, which the reservation adds.
            tracing::info!(
                device = rank.device.0,
                process = reservation.process,
                update_reserve = rank.update_reserve,
                growth_modules = rank.growth_reserve.modules,
                growth_storage = rank.growth_reserve.storage,
                growth_published = rank.growth_reserve.published,
                "the serving rank reserves its process's device storage"
            );
            self.reserve(&rank, reservation.process)?;
        }

        *reserved = reservations;
        Ok(())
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
                let (pools, unattributed) = devices.get(&device).cloned().unwrap_or_default();
                let process = measure(&nvml, device, &pools, unattributed)?;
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

    /// What the process holds on each GPU of its ranks, this process's then every peer's,
    /// beside what its `StorageTag::Process` reservation charges there now ([`ProcessUse`]): what a
    /// generation's preparation measures once it allocated its storages, before it reports the
    /// generation prepared (`crate::process::operations::charge_process`). None for a process
    /// whose ranks have not reserved, which its first reservation measures whole.
    ///
    /// # Errors
    ///
    /// When NVML or the driver cannot state a device's figures, here or on a peer's host.
    pub(crate) fn process_use(&self) -> Result<Vec<ProcessUse>> {
        let responses = self.ask_peers(None, || DataOperation::ProcessUse)?;
        let here = self.process_use_here();
        let peers = collect_replies(responses, |reply| match reply {
            OperatedReply::ProcessUse(uses) => Ok(uses),
            other => Err(other),
        });
        let (mut uses, peers) = both(here, peers)?;
        uses.extend(peers.into_iter().flatten());
        Ok(uses)
    }

    /// [`Self::process_use`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// As [`Self::process_use`].
    fn process_use_here(&self) -> Result<Vec<ProcessUse>> {
        self.measure_reserved()?
            .into_iter()
            .map(|(device, reservation, measured)| {
                Ok(ProcessUse {
                    gpu: device.uuid()?.0,
                    measured,
                    charged: reservation.process,
                    standing: reservation.growth,
                })
            })
            .collect()
    }

    /// Reserves, on each GPU `processes` names by its identity, the bytes it states as the
    /// `StorageTag::Process` of the process whose ranks run there, this process's then every peer's.
    /// An epoch's ranks on one GPU are threads of one process, so the GPU names the process.
    /// Nothing is given back for a raise: the quota holds it or refuses it.
    ///
    /// # Errors
    ///
    /// The quota's refusal of a reservation, or a device that cannot be read, here or on a peer's
    /// host; the reservations made before it stand.
    pub(crate) fn charge_process(&self, processes: &BTreeMap<[u8; 16], u64>) -> Result<()> {
        let responses = self.ask_peers(None, || DataOperation::ChargeProcess {
            processes: processes.clone(),
        })?;
        let here = self.charge_here(processes);
        both(here, expect_unit(responses))?;
        Ok(())
    }

    /// [`Self::charge_process`] of this process's ranks.
    ///
    /// # Errors
    ///
    /// As [`Self::charge_process`].
    fn charge_here(&self, processes: &BTreeMap<[u8; 16], u64>) -> Result<()> {
        let mut reserved = lock(&self.reserved);
        for (device, index) in self.first_ranks() {
            let Some(reservation) = reserved.get_mut(index) else {
                continue;
            };
            let Some(&process) = processes.get(&device.uuid()?.0) else {
                continue;
            };
            if process == reservation.process {
                continue;
            }

            tracing::info!(
                device = device.0,
                process,
                charged = reservation.process,
                warm = reservation.warm,
                "the process's reservation in the GPU's quota follows what it measures"
            );
            self.reserve(&lock(&self.ranks[index]), process)?;
            reservation.process = process;
        }
        Ok(())
    }

    /// Lowers this process's `StorageTag::Process` on each device of its ranks to what it measures now
    /// with the growth part of its ranks' standing update rooms there, which the next update
    /// takes, where that figure is below what it charges: at a quiescent batch boundary after a
    /// generation's commit, rollback or discard, once the superseded generation's releases are
    /// flushed (`generation::reclaim_local`, which every process of the epoch runs on its own
    /// ranks). The reservation falls by what those releases freed, and the KV cache grows into
    /// the quota it gives back once the update ended.
    ///
    /// A device whose figure passes what the process charges (storage the process allocated
    /// after the generation's preparation charged it) is not raised here: the quota's room for
    /// the raise is made by the KV cache's tail once the boundary ended, and only then is the
    /// reservation raised (`crate::process::operations::settle_raises`), so the raise never
    /// takes the room the quota keeps for the Transfer Server's context.
    ///
    /// # Errors
    ///
    /// When NVML cannot state the process's storage, or the quota refuses the figure.
    pub(crate) fn settle_process(&self) -> Result<()> {
        // The update ended: what the generation's storages were lent of the reservations is
        // returned by the rise that follows (`ProcessUse::settle_raise` counts it), and the
        // cache's room no longer holds it apart.
        for rank in &self.ranks {
            lock(rank).lent_bytes = 0;
        }

        let processes: BTreeMap<[u8; 16], u64> = self
            .measure_reserved()?
            .into_iter()
            .filter(|(_, reservation, measured)| {
                measured.saturating_add(reservation.growth) < reservation.process
            })
            .map(|(device, reservation, measured)| {
                Ok((
                    device.uuid()?.0,
                    measured.saturating_add(reservation.growth),
                ))
            })
            .collect::<Result<_>>()?;
        self.charge_here(&processes)
    }

    /// Lends the storages of the generation this engine prepares the room its load asks for on
    /// each GPU of this process's ranks that `devices` names (the bytes absolute, as a
    /// [`room::RoomAsk`] states them): what the GPU's quota lacks for the ask is taken out of the
    /// process's `StorageTag::Process` there, within the published part of its ranks' standing update
    /// rooms not lent yet ([`Growth::published`]), under an unchanged limit. The device's
    /// `Rank::lent_bytes` rises first, so the KV cache never grows into the room between the
    /// lower and the allocation it serves ([`cache_room`]); a lower is always within the quota.
    /// The lend lasts until the update ends: the boundary that settles the reservations clears
    /// it ([`Self::settle_process`]), and the rise after it restores the reservation
    /// (`crate::process::operations::settle_raises`).
    ///
    /// # Errors
    ///
    /// A GPU whose quota lacks more than the published part not lent yet, naming the GPU, the
    /// bytes the load asked, what the quota lacks and what the part still holds; nothing is lent
    /// on that GPU. A quota or device that cannot be read, or the Storage Server's refusal.
    pub(crate) fn lend_published(&self, devices: &[DeviceRoom]) -> Result<()> {
        let mut reserved = lock(&self.reserved);
        for (device, first) in self.first_ranks() {
            let gpu = device.uuid()?.0;
            let Some(&(_, asked)) = devices.iter().find(|(named, _)| *named == gpu) else {
                continue;
            };
            // A process that has not reserved holds nothing to lend.
            let Some(reservation) = reserved.get_mut(first) else {
                continue;
            };

            // The device's ranks: their published parts sum to what the device's reservation
            // holds for a generation's storages, and each states the device's lend.
            let on_device: Vec<&Mutex<Rank>> = self
                .ranks
                .iter()
                .filter(|rank| lock(rank).device == device)
                .collect();
            let published: u64 = on_device
                .iter()
                .map(|rank| lock(rank).growth_reserve.published)
                .sum();
            let (lent, room) = {
                let rank = lock(&self.ranks[first]);
                (rank.lent_bytes, room_of(&rank)?)
            };

            let unspent = published.saturating_sub(lent);
            let lend = room.lend(asked, unspent).map_err(|lacking| {
                Error::Unsupported(format!(
                    "the load needs {asked} bytes of GPU {}'s quota, which lacks {lacking} of \
                     them beside the serving generation, past the {unspent} bytes the standing \
                     update room's published part still holds ({published} bytes, {lent} lent): \
                     the generation publishes more than its rank's start did, and the KV cache \
                     gives a generation no room",
                    gpu.iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>()
                ))
            })?;
            if lend == 0 {
                continue;
            }

            for rank in &on_device {
                lock(rank).lent_bytes = lent.saturating_add(lend);
            }
            let process = reservation.process.saturating_sub(lend);
            if let Err(error) = self.reserve(&lock(&self.ranks[first]), process) {
                for rank in &on_device {
                    lock(rank).lent_bytes = lent;
                }
                return Err(error);
            }
            tracing::info!(
                device = device.0,
                asked,
                lend,
                lent = lent.saturating_add(lend),
                published,
                process,
                "a generation's storages are lent room out of the process's reservation"
            );
            reservation.process = process;
        }
        Ok(())
    }

    /// States, at the end of an update (`ended`, which names it), the GPU's ledger beside the
    /// driver on each device of the ranks: the bytes every quota of the GPU counts
    /// ([`StorageClient::gpu_ledger`]), the bytes the driver states in use (`cuMemGetInfo`), and
    /// the bytes in use the ledger does not count. Every device allocation of every process on
    /// the GPU is to be charged to its ledger, so the difference is a fixed cost of the device
    /// (the driver's own), and an update after which it grew left device memory no one
    /// accounts for: that update is named with a warning.
    ///
    /// The two figures are read one after the other while the device serves, so an allocation
    /// charged between them shows as a passing difference that the next update's line
    /// corrects; a leak stays.
    pub(crate) fn state_ledger(&self, ended: &str) {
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
            let difference = used as i64 - ledger as i64;
            let grown = unaccounted
                .insert(device, difference)
                .map(|before| difference - before);
            tracing::info!(
                device = device.0,
                ended,
                ledger,
                used,
                difference,
                grown,
                "the GPU's ledger beside the driver's use at an update's end"
            );
            if let Some(grown) = grown.filter(|grown| *grown > 0) {
                tracing::warn!(
                    device = device.0,
                    ended,
                    grown,
                    difference,
                    "the device memory the GPU's ledger does not count grew over this update"
                );
            }
        }
    }

    /// States `process` bytes as `rank`'s process (`StorageTag::Process`) in its GPU's quota.
    fn reserve(&self, rank: &Rank, process: u64) -> Result<()> {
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

    /// [`Self::instantiate_graphs`] on this process's ranks, each on its worker, all at once:
    /// every graph not yet instantiated, both executables of each (`Graphs::instantiate`), so no
    /// replay instantiates one on the serving thread. Each rank's standing update room is then
    /// the bytes its graphs' instantiations took ([`Rank::update_reserve`]) and, in its growth
    /// part, the storage of its runners' serving shapes ([`Rank::growth_reserve`]).
    ///
    /// The cost of the instantiation is measured, not projected: what the device's free memory
    /// fell by across it, both executables of each graph and the copies whose memory the driver
    /// keeps, which the rank logs as `took`. A start instantiates before its KV cache takes the
    /// quota past its fewest segments, and a successor epoch only once its predecessor exited
    /// (`crate::process::epoch::settle`), so no cache segment is given back while any graph of the
    /// device is instantiated.
    ///
    /// # Errors
    ///
    /// A rank whose instantiation the driver refuses, or whose device cannot be read.
    fn instantiate_here(&self) -> Result<()> {
        let reserves = self.each("instantiating the warm-up's graphs", |_, rank| {
            let (number, device) = (rank.rank, rank.device);
            Box::new(move |runners: &mut [Box<dyn Runner>]| {
                let free = device.memory_info()?.free;
                // The driver's host memory of the warm-up's graphs lies in the capture arena with
                // that of every later generation's, so the boundary that replaces them returns it
                // (`crate::heap`); the worker allocates in its own arena again once they are done.
                crate::heap::on_capture_side(|| {
                    runners
                        .iter()
                        .try_for_each(|runner| runner.graphs().instantiate())
                })?;
                // What the instantiation took of the device, both executables of each graph.
                let took = free.saturating_sub(device.memory_info()?.free);
                tracing::info!(
                    rank = number,
                    device = device.0,
                    took,
                    "the warm-up instantiated its graphs"
                );
                let graphs = runners
                    .iter()
                    .map(|runner| runner.graphs().update_bytes(None))
                    .sum::<u64>();
                let storage = runners
                    .iter()
                    .map(|runner| runner.shape_storage())
                    .sum::<u64>();
                Ok((graphs, storage))
            })
        })?;

        for (rank, (graphs, storage)) in self.ranks.iter().zip(reserves) {
            let mut rank = lock(rank);
            rank.update_reserve = graphs;
            rank.growth_reserve.storage = storage;
        }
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
            } => {
                let released = self.release_segments(&groups, region, from)?;
                let devices: Vec<u32> = released
                    .into_iter()
                    .flat_map(|(_, devices)| devices)
                    .collect();
                service::msgpack::encode(&devices)
            }
            Op::CreateSegments { groups, region, to } => {
                service::msgpack::encode(&self.create_segments(&groups, region, to)?)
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
            Op::WarmRooms { regions } => service::msgpack::encode(&self.warm_rooms_here(&regions)?),
            Op::LoweredLimits { fractions } => {
                service::msgpack::encode(&self.lowered_here(&fractions)?)
            }
            Op::SetFractions { fractions, lent } => {
                service::msgpack::encode(&self.set_fractions_here(&fractions, lent)?)
            }
            Op::Sleep => service::msgpack::encode(&self.sleep()?),
            Op::SuspendGraphs => service::msgpack::encode(&self.suspend_graphs()?),
            Op::RestoreGraphs => service::msgpack::encode(&self.restore_graphs()?),
            Op::ReserveServing => service::msgpack::encode(&self.reserve_serving()?),
            Op::ProcessUse => service::msgpack::encode(&self.process_use_here()?),
            Op::ChargeProcess { processes } => {
                service::msgpack::encode(&self.charge_here(&processes)?)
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

/// The scheduler node's binding starts and ends its shadow sandbox's members by relaying each to
/// every peer, whose engine starts or ends its own (`crate::process::shadow::ShadowMember`).
impl crate::process::shadow::MemberHosts for WeightBinding {
    fn start_members(&self, start: &crate::process::shadow::MemberStart) -> anyhow::Result<()> {
        let responses = self.ask_peers(None, || {
            DataOperation::StartShadowMember(Box::new(start.clone()))
        })?;
        Ok(expect_unit(responses)?)
    }

    fn end_members(&self, instance: u64) {
        let ended = self
            .ask_peers(None, || DataOperation::EndShadowMember { instance })
            .and_then(expect_unit);
        // A peer whose link is lost ends with the epoch, and its member with it (its lifeline).
        if let Err(error) = ended {
            tracing::warn!(instance, %error, "a peer did not end its shadow sandbox member");
        }
    }
}

#[cfg(test)]
mod tests;
