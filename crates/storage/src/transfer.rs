//! Transfer regions, spans, links, unit layouts, and lent handoff records.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::handshake::{Child, ErrorKind, Scope};
use crate::quota::Quota;
use crate::records::{
    Access, FabricHandle, HostStorage, Key, Location, StorageRecord, TensorRecord,
};

/// Storage a transfer copies from or into, as its client names it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Region {
    /// The storage of the retained tensor `key`, which a scope of the
    /// caller's deployment holds. Offsets count from the tensor's first
    /// byte, and a copy may reach every byte of the storage from there (the
    /// other tensors packed in it included). Only an exclusive tensor is
    /// written: a read-only tensor is immutable. A key with copies at
    /// several locations names the copy at `at`; `None` names the key's
    /// only copy.
    Tensor { key: Key, at: Option<Location> },
    /// Rank `rank`'s part of the host region `region` of the caller's
    /// deployment's buffer pool ([`Request::HostPart`]); offsets count from
    /// unit 0, at `unit × bytes` for the part's bytes of a unit.
    Part { region: String, rank: u32 },
    /// A device allocation of another host that shares this host's NVLink
    /// fabric (multi-node NVLink): its 64-byte fabric handle, which the
    /// process that created the allocation exported, its GPU and size, and
    /// the byte offsets count from `offset`. The handle imports only while
    /// that process holds the allocation: CUDA exports no fabric handle
    /// from an allocation imported through its POSIX descriptor, which is
    /// how the Storage Server and its Transfer Server hold storage, and a
    /// fabric handle stops importing once its creator released the
    /// allocation. Copies import the handle into this host's Transfer
    /// Server.
    Fabric {
        handle: FabricHandle,
        gpu: [u8; 16],
        bytes: u64,
        offset: u64,
    },
    /// Storage of another host that this host's Transfer Server READs or
    /// WRITEs over `transport` (NIXL, or Mooncake Transfer Engine): `region`, a
    /// retained tensor or a host region's part of the caller's deployment, as
    /// a client of that host names it, at the Storage Server listening at
    /// `endpoint` (that server's [`Request::Status`], `peer`). Offsets count as
    /// they do in `region`. A span's source lies on another host, and this host
    /// posts a READ, or its destination does, of a span whose source is this
    /// host's, and this host posts a WRITE; never both. That host's server
    /// checks the region and its Transfer Server registers it with the
    /// transport once the task runs, so a region of another deployment, or a
    /// span past its end, fails the task instead of refusing it.
    Remote {
        endpoint: String,
        region: Box<Region>,
        transport: scheduling::kv::Transport,
    },
}

/// One copy of a transfer: `rows` rows of `bytes` bytes, row `r` from
/// `source_offset + r * source_pitch` of `source` to `destination_offset +
/// r * destination_pitch` of `destination`. One row copies `bytes` bytes
/// and its pitches are unused; rows at a pitch, each at least `bytes`, copy
/// a strided region as one span (a column of a row-major matrix, a part of
/// every expert's rows), which the Transfer Server runs as pitched copies.
/// The spans of a task run in no fixed order, so no span writes bytes
/// another span of the task reads or writes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub source: Region,
    pub source_offset: u64,
    pub destination: Region,
    pub destination_offset: u64,
    pub bytes: u64,
    pub rows: u64,
    pub source_pitch: u64,
    pub destination_pitch: u64,
}

impl Span {
    /// The bytes the span copies: its rows' bytes.
    pub fn copied(&self) -> u64 {
        self.bytes.saturating_mul(self.rows)
    }
}

/// The order in which the tasks on one link take their turns, highest
/// first. A link runs a chunk of the highest priority that has one, and the
/// tasks of one priority in the order they were submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// What an epoch's promotion waits for: the data the in-flight requests
    /// wrote after the next epoch's store was warmed.
    Promotion,
    /// Warming the next epoch's store while the executing epoch runs: the
    /// pages the in-flight requests filled, copied ahead of the promotion.
    Warming,
    /// Weight moves and every other copy no promotion waits for.
    Background,
    /// What a request waits for at its admission: the pages a scheduler
    /// reads from another host's pools for a prompt. Such a load is short
    /// and bounded per request, so it ranks above a promotion, whose copies
    /// yield to it between chunks.
    Request,
}

impl Priority {
    /// The number of priorities.
    pub const COUNT: usize = 4;

    /// Every priority, highest first.
    pub const ORDER: [Priority; Self::COUNT] = [
        Priority::Request,
        Priority::Promotion,
        Priority::Warming,
        Priority::Background,
    ];

    /// The priority's position in [`Self::ORDER`]: 0 is the highest.
    pub fn rank(self) -> usize {
        match self {
            Priority::Request => 0,
            Priority::Promotion => 1,
            Priority::Warming => 2,
            Priority::Background => 3,
        }
    }
}

/// One end of a [`Link`]: host storage, the storage of one GPU, or storage of
/// another host.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkEnd {
    Host,
    /// The GPU with this UUID.
    Device {
        gpu: [u8; 16],
    },
    /// Storage of another host, which a READ reaches through the network
    /// adapters: the host whose Storage Server listens at `endpoint`, and
    /// there the GPU `gpu`, or host storage when `None`.
    Remote {
        endpoint: String,
        gpu: Option<[u8; 16]>,
    },
}

/// The path a copy takes, from the storage it reads to the storage it writes.
/// The Transfer Server copies by its host's calibration, which states each
/// link within the host and the rate of copies from another host into each
/// end here; it cuts copies into chunks by the bandwidth, and keeps a byte
/// budget per link.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Link {
    pub source: LinkEnd,
    pub destination: LinkEnd,
}

/// A change of links' byte budgets, which the head of the executing epoch
/// makes when its scheduler steps slow down while transfers run.
///
/// A link's budget is a share of its bandwidth, whole at first. The policy is part of this
/// interface, so the Transfer Server that applies it and every client that prepares around it read
/// one definition: a halving divides the share by two down to [`Throttle::FLOOR`], and a
/// restoration grows it back by [`Throttle::RESTORE_PER_SECOND`] of the bandwidth per second
/// until it is whole, so a head's once-a-second statistics see each step of the recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Throttle {
    /// Halve each link's budget, down to [`Throttle::FLOOR`]; a restoration under way stops.
    Halve,
    /// Raise each link's budget back to its bandwidth, by [`Throttle::RESTORE_PER_SECOND`] of it
    /// per second.
    Restore,
}

impl Throttle {
    /// The least share of its bandwidth a halved link keeps.
    pub const FLOOR: f64 = 1.0 / 64.0;

    /// The share of its bandwidth a restored link's budget regains per second.
    pub const RESTORE_PER_SECOND: f64 = 1.0 / 8.0;

    /// The halvings that take a whole budget to [`Throttle::FLOOR`].
    pub fn halvings_to_floor() -> u32 {
        // The floor is a power of two: its exponent is exact.
        (1.0 / Self::FLOOR).log2().ceil() as u32
    }

    /// The longest restoration: from [`Throttle::FLOOR`] back to the whole bandwidth.
    pub fn restoration() -> Duration {
        Duration::from_secs_f64((1.0 - Self::FLOOR) / Self::RESTORE_PER_SECOND)
    }
}

/// How a transfer task ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Every span was copied.
    Complete,
    /// The task was cancelled; its destinations hold any part of the spans.
    Cancelled,
    /// A span could not be copied, or the Transfer Server ended; its
    /// destinations hold any part of the spans. `failure` states why, and
    /// `message` tells it.
    Failed {
        failure: TaskFailure,
        message: String,
    },
}

/// Why a transfer task failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskFailure {
    /// A copy on this host failed: a mapping or registration of its storage,
    /// a GPU context or stream, or a READ the network or the other host
    /// failed.
    Copy,
    /// The Storage Server of another host a source lies on could not be
    /// reached, or its connection failed.
    Unreachable,
    /// Another host's Storage Server refused to expose a source, for the
    /// reason its error kind states.
    Refused { kind: ErrorKind },
    /// The Transfer Server ended while the task ran.
    Ended,
}

/// One allocation of the server's, as the server names it to its Transfer
/// Server, or an allocation of another host the Transfer Server imports.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Allocation {
    /// The storage the server numbers `storage`.
    Storage { storage: u64 },
    /// A device allocation of another host of the NVLink fabric, `bytes`
    /// long, on the GPU `gpu`, by its fabric handle.
    Fabric {
        handle: FabricHandle,
        gpu: [u8; 16],
        bytes: u64,
    },
    /// The region `region` of `deployment` at the Storage Server of another
    /// host listening at `endpoint`, as a [`Region::Remote`] names it: the
    /// Transfer Server has that server expose it over `transport`
    /// ([`Request::Expose`]) and READs or WRITEs it.
    Remote {
        endpoint: String,
        deployment: String,
        region: Box<Region>,
        transport: scheduling::kv::Transport,
    },
}

/// One copy the server gives its Transfer Server: a [`Span`] with its
/// regions resolved to allocations, and offsets from their first byte (from
/// the region's first byte, for another host's region), with the span's
/// rows and pitches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Move {
    pub source: Allocation,
    pub source_offset: u64,
    pub destination: Allocation,
    pub destination_offset: u64,
    pub bytes: u64,
    pub rows: u64,
    pub source_pitch: u64,
    pub destination_pitch: u64,
}

/// A link's bandwidth as its host's calibration states it: a link within the
/// host, or a link from another host's storage, which the Transfer Server
/// reports once a task first copies over it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkBandwidth {
    pub link: Link,
    pub bytes_per_second: u64,
}

/// A range of storage a Transfer Server registered with its NIXL agent, as a
/// peer's READ names it: NIXL finds the registration in the agent's
/// metadata by the range's key, address and length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registration {
    /// Host storage, or the GPU with this UUID, of the registering host.
    pub end: LinkEnd,
    /// The key the agent registered the range under, which no other
    /// registration of the agent takes, so that a peer that loaded the
    /// metadata of a registration since undone at the same address does not
    /// mistake it for this one.
    pub key: u64,
    /// The address of the range's first byte in the registering process.
    pub address: u64,
    /// The range's length in bytes.
    pub bytes: u64,
    /// The fabric handle of the device allocation the range lies in, when
    /// its creator recorded one ([`StorageRecord::fabric`]): a reader whose
    /// GPU imports it copies the range over the NVLink fabric rather than
    /// READ it.
    pub fabric: Option<FabricExport>,
}

/// A device allocation's fabric handle, as an exposure names it: the
/// allocation's length, which an import maps whole, and the offset of the
/// exposed range's first byte in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FabricExport {
    pub handle: FabricHandle,
    pub bytes: u64,
    pub offset: u64,
}

/// Where one run of a buffer pool region's units lies in one rank, for one
/// field of a unit: for each unit `u` in `first..first + count`, `bytes`
/// bytes at `offset + (u - first) * bytes` of the retained exclusive tensor
/// `key` at `location`. This is the content of a rank's cache plane run
/// (`engine::memory::cache::info::CachePlaneRun`), with the GPU stated as the location.
///
/// A unit is not one byte range: its value planes, flags, scales and state
/// planes are fields of their own. The runs of one field hold that field's
/// bytes of every unit once, and two ranks of one layout name the same
/// fields at the same bytes per unit, so a unit copies between them field
/// by field, from the run of one holding the unit to the run of the other.
/// A field is named by what a unit holds, never by its region: a crossing
/// (`crate::runtime::Request::Replicate`) copies a unit from one region into
/// another (one rank's product buffer into another's), reading for each
/// field the destination's runs name the source's run of that field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRun {
    pub field: String,
    pub key: Key,
    pub location: Location,
    pub first: u32,
    pub count: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// The fields of a KV region's unit, as a rank names its [`UnitRun`]s: each storage holds the
/// cells of every column, field `{name}/{column}` being one column's cells, one per unit.
pub mod planes {
    /// The key and the value planes: a cell is one layer's `[block_size, kv_heads, head_dim]`
    /// of one page, row-major, the rank's heads `kv_head_offset ..` of the layer's.
    pub const VALUES: [&str; 2] = ["prefix_cache.key.values", "prefix_cache.value.values"];
    /// Whether a plane was written: one byte a cell.
    pub const FLAGS: [&str; 2] = [
        "prefix_cache.key.initialized",
        "prefix_cache.value.initialized",
    ];
    /// The FP8 scale of a plane: one F32 a cell, over the rank's heads of the plane.
    pub const SCALES: [&str; 2] = ["prefix_cache.key.scale", "prefix_cache.value.scale"];
    /// The index keys a layer keeps beside its keys and values, which every rank holds whole.
    pub const INDEX_KEYS: &str = "prefix_cache.index_key.values";

    /// The field of column `column` of the storage `name`.
    pub fn field(name: &str, column: u32) -> String {
        format!("{name}/{column}")
    }
}

/// How one rank lays out its part of a KV region's units ([`Request::Place`]): what a handoff
/// between replicas of two layouts reshards a page's heads by. Layer `k` of a page, in a
/// class's column order, lies in column `k % columns` of the page's unit `k / columns`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitLayout {
    /// Columns of one unit.
    pub columns: u32,
    /// Per class whose pages lie in the region, how a page of it lies on this rank.
    pub classes: Vec<PageLayout>,
}

/// How one rank holds a page of one attention class.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageLayout {
    /// The class, as the session's layout numbers it.
    pub class: u8,
    /// Tokens of one page.
    pub block_size: u32,
    /// The global ids of the class's layers, in column order.
    pub layers: Vec<u32>,
    /// Key and value heads the rank holds of each layer, from `kv_head_offset` on, of the
    /// layer's `total_kv_heads`.
    pub kv_heads: u32,
    pub kv_head_offset: u32,
    pub total_kv_heads: u32,
    /// Bytes of one head of one token: its elements times their size.
    pub head_bytes: u32,
    /// Whether the planes store FP8 with one scale per plane.
    pub quantized: bool,
    /// Bytes of one layer's index keys of one page; zero for layers that keep none.
    pub index_bytes: u64,
}

impl PageLayout {
    /// The units one page takes in a region of `columns` columns.
    pub fn units(&self, columns: u32) -> u32 {
        (self.layers.len() as u32).div_ceil(columns.max(1))
    }
}

/// The blocks a lent owner holds ([`Request::Borrow`]) and where the ranks of its group hold
/// their units: per class and position, the block's runs by the names of their regions; per
/// rank part, its place of the region those runs lie in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lent {
    pub blocks: Vec<(u8, u32, Vec<NamedRun>)>,
    pub ranks: Vec<LentRank>,
}

/// A run of units by the name of its region: the region, the first unit and the count.
pub type NamedRun = (String, u32, u32);

/// Where one rank of a lent owner's group holds its part of the units of a region: on the host
/// whose Storage Server listens at `endpoint` (`None` for the host that responds), in the runs
/// it placed there, laid out as `layout` states.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LentRank {
    pub region: String,
    pub part: u32,
    pub endpoint: Option<String>,
    pub runs: Vec<UnitRun>,
    pub layout: Option<UnitLayout>,
}

/// The device storage the Transfer Server's CUDA context takes on one GPU,
/// as NVML attributes it to the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBytes {
    pub gpu: [u8; 16],
    pub bytes: u64,
}

impl From<Location> for LinkEnd {
    /// The end of a link a copy of storage at `location` runs over: its GPU, or host storage.
    fn from(location: Location) -> Self {
        match location {
            Location::Device { gpu } => Self::Device { gpu },
            Location::Host { .. } => Self::Host,
        }
    }
}

/// The tensors a [`Request::Get`] found, over `storages`, which they name by
/// index, and the keys it did not find.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tensors {
    pub tensors: Vec<TensorRecord>,
    pub storages: Vec<StorageRecord>,
    pub missing: Vec<Key>,
}

/// The quotas a [`Request::Quota`] or a [`Request::Usage`] names, what the
/// host admits of new host storage, and, for a [`Request::Usage`], what the
/// tasks of the asking deployment copied, by priority.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub quotas: Vec<Quota>,
    pub host: HostStorage,
    pub tasks: Vec<TaskTotal>,
}

/// What a server holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Listing {
    pub tensors: Vec<TensorListing>,
    /// Bytes of device storages per GPU (by UUID) and per scope that holds a
    /// tensor in them; a storage shared by scopes counts for each.
    pub device_bytes: Vec<ScopeBytes>,
    /// Bytes of host storages, per scope.
    pub host_bytes: Vec<ScopeBytes>,
    /// The deployments claimed, and whether their head is connected.
    pub deployments: Vec<DeploymentListing>,
    /// Whether the Mooncake connector is connected.
    pub connector: bool,
    /// The child processes the server runs, as their supervisor sees them.
    pub children: Vec<ChildListing>,
    /// The Transfer Server, while it is connected.
    pub transfer: Option<TransferListing>,
    /// Every deployment's quota of every GPU the server reserves.
    pub quotas: Vec<Quota>,
    /// The buffer pool of every deployment that opened a session.
    pub buffer_pools: Vec<BufferPoolListing>,
}

/// A child process of the server, its Mooncake connector or its Transfer Server, in a
/// [`Listing`]: the server starts it again when it ends, waiting the longer the more often it
/// ended in a row without connecting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildListing {
    pub child: Child,
    /// The running process.
    pub pid: Option<u32>,
    /// How many processes in a row ended before they connected.
    pub failures: u32,
    /// How the last process ended (its exit status), once one did.
    pub ended: Option<String>,
    /// While none runs, the time until the next starts, in milliseconds.
    pub restart_in_ms: Option<u64>,
}

/// One deployment's buffer pool in a [`Listing`]: what it holds and what
/// waits (`specs/buffer-pool.md` §8).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferPoolListing {
    pub deployment: String,
    /// Per region and class, the blocks observed in each state; free units
    /// are in no block.
    pub blocks: Vec<BlockCount>,
    /// Every worker group of an open session, with what waits on it.
    pub groups: Vec<GroupListing>,
    /// Every request whose copies are in flight.
    pub copies: Vec<CopyListing>,
}

/// The blocks of one region and class observed in one state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockCount {
    pub region: String,
    /// The class, as the sessions number it; `None` for slot rows.
    pub class: Option<u8>,
    pub state: BlockState,
    pub blocks: u32,
}

/// What a block is observed as, from who holds it: an entry of the cache
/// (shared), an owner, a waiting commit or a copy writing it (private), or
/// only deferred releases and ended copies (retired). The first that
/// applies is the state, in the order declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockState {
    Shared,
    Private,
    Retired,
}

/// One worker group of a session: the `completed` word as the buffer pool
/// last read it, and the stamps its deferred work waits for, in order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupListing {
    pub epoch: u64,
    pub group: u8,
    pub completed: u64,
    pub waiting: Vec<(u64, Waiting)>,
}

/// What deferred work does when its stamp is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Waiting {
    Release,
    Commit,
    Lend,
    Finish,
    /// A crossing (`storage::runtime::Request::Replicate`).
    Replicate,
}

/// The copies one request started, while they are in flight: an
/// worker's copies, whose `Finish` they wait for, or a task's, which ends
/// by its deadline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyListing {
    /// The epoch of the session, or `None` once its session closed.
    pub epoch: Option<u64>,
    pub scheduler: u16,
    pub request: u64,
    pub copies: u32,
    /// The task's deadline in nanoseconds of the host's monotonic clock;
    /// `None` for a worker's copies.
    pub deadline: Option<u64>,
}

/// The Transfer Server in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferListing {
    /// Its process id.
    pub pid: i32,
    /// The links its host's calibration states, and those from other hosts a task copied over;
    /// empty until it reported them.
    pub links: Vec<LinkBandwidth>,
    /// The device storage its CUDA context takes on each GPU it uses.
    pub contexts: Vec<ContextBytes>,
    /// The tasks it runs.
    pub tasks: Vec<TaskListing>,
}

/// One transfer task in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskListing {
    pub task: u64,
    pub deployment: String,
    /// The update a head's task serves; `None` for a task the Storage Server runs for itself.
    pub update: Option<u64>,
    pub priority: Priority,
    /// The bytes of all its spans.
    pub bytes: u64,
    /// The bytes copied so far.
    pub copied: u64,
    /// Whether it is being cancelled.
    pub cancelled: bool,
}

/// What the transfer tasks of one deployment at one priority copied on a
/// host since its Storage Server started (a restart in place passes the totals
/// over): the tasks the deployment's heads and workers submitted and the
/// weight moves the server made for it, ended or running.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskTotal {
    pub priority: Priority,
    /// The bytes of every span of the tasks submitted.
    pub bytes: u64,
    /// The bytes of them copied so far: those of every task that ended,
    /// cancelled or failed ones included, and the progress the running
    /// ones reported.
    pub copied: u64,
}

/// One retained tensor in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorListing {
    pub key: Key,
    pub name: String,
    pub scopes: Vec<Scope>,
    /// The `(scope, epoch)` pairs that retain the tensor.
    pub retainers: Vec<Retainer>,
    pub location: Location,
    /// Bytes of the tensor's storage.
    pub storage_bytes: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub access: Access,
    /// The process id of the tensor's writer, for an exclusive tensor that
    /// has one.
    pub writer: Option<i32>,
}

/// Storage bytes one scope of one epoch holds on one location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeBytes {
    /// The GPU's UUID for device bytes; `None` for host bytes.
    pub gpu: Option<[u8; 16]>,
    pub scope: Scope,
    /// The epoch whose scope holds the bytes.
    pub epoch: u64,
    pub bytes: u64,
}

/// One use that keeps a tensor: a scope of one epoch.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Retainer {
    pub scope: Scope,
    pub epoch: u64,
}

/// One claimed deployment in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeploymentListing {
    pub deployment: String,
    pub head_connected: bool,
}
