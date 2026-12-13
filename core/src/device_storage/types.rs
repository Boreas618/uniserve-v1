use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::key::Key;

verus! {

/// Identifier of a deployment managed by the Storage Server.
pub type DeploymentId = u32;
/// Identifier of a connected head (a daemon's claiming connection or an engine's main process).
pub type HeadId = u64;
/// Identifier of a worker process: the server's number of its connection, never reused.
pub type ProcId = u64;
/// Scope name identifier inside a deployment.
pub type ScopeId = u32;
/// Engine epoch number.
pub type EpochId = u64;
/// Claimant role within an epoch (e.g., head vs updater).
pub type ClaimantId = u8;
/// Content address of a tensor's bytes.
pub type TensorKey = Key;
/// Physical location identifier (GPU id or host id).
pub type LocationId = u32;
/// Backing storage identifier, assigned by the machine.
pub type StorageId = u64;
/// Reservation item identifier (graph pool, staging, workspace, ...).
pub type ItemId = u8;
/// Map of `(location, item)` reservation slots to positive byte counts.
pub type SlotMap = Vec<((LocationId, ItemId), u64)>;
/// Per-epoch named scopes grouped by claimant (`dep[d].named`).
pub type NamedScopes = Vec<(EpochId, Vec<(ClaimantId, Vec<ScopeId>)>)>;
/// Two-level tensor retention index grouped by `(deployment, epoch)` then `(scope, access_bit)`.
pub(crate) type RetainedIndex =
    DenseMap<(DeploymentId, EpochId), DenseMap<(ScopeId, u8), DenseMap<TensorId, ()>>>;

/// The three physical accounting domains of [`DeviceStorage`].
///
/// Verus quota inequalities (`QuotaBound` and `DeviceBound`) inspect only this 3-class domain;
/// diagnostic breakdown for logs and `/metrics` lives in [`StorageTag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum QuotaClass {
    /// Physical device storage retained by the Storage Server (weights, KV cache segments,
    /// exclusive storages): derived from retained storages and counted in both deployment quota
    /// and calibrated whole-device room.
    ServerRetained,
    /// Process- or Transfer-Server-owned reservation counted inside deployment quota and
    /// calibrated whole-device room.
    ProcessQuota,
    /// Auxiliary process storage counted only against calibrated whole-device room (outside its
    /// deployment's quota limit, e.g. colocated shadow/sanitizer sandbox).
    DeviceRoomOnly,
}

impl QuotaClass {
    /// Whether this accounting domain counts against its deployment's quota limit.
    pub fn in_quota(self) -> (res: bool)
        ensures
            res == (self != QuotaClass::DeviceRoomOnly),
    {
        !matches!(self, QuotaClass::DeviceRoomOnly)
    }

    /// Whether a process reserves this domain itself rather than the server deriving it from
    /// retained storages.
    pub fn of_process(self) -> (res: bool)
        ensures
            res == (self != QuotaClass::ServerRetained),
    {
        !matches!(self, QuotaClass::ServerRetained)
    }
}
/// A tensor's identity: its key and the location of its copy.
pub type TensorId = (TensorKey, LocationId);
/// An engine's session with its deployment's buffer pool: its epoch and launch generation.
pub type SessionId = (DeploymentId, EpochId, u64);

/// Tensor access class matching `storage::Sharing` (`Shared` = `"ro"`, `Private` = `"x"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum TensorAccess {
    Shared,
    Private,
}

/// Mode requested by a worker `Get`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GetMode {
    Read,
    Write,
    Standby,
}

/// Shoot-down lifecycle of a worker process: `Failed` is a fence whose process did not leave its
/// GPUs in time, which keeps its access and refuses every request that waits for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum RevocationState {
    None,
    Killing,
    Done,
    Failed,
}

/// Connection lifecycle of a worker process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum ProcLifecycle {
    Idle,
    Launched,
    Connected,
    Closed,
}

/// Static identity of a worker process (`ProcOf[p]` in `DeviceStorage.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct ProcIdentity {
    pub deployment: DeploymentId,
    pub scope: ScopeId,
    pub generation: u64,
}

/// Dynamic state of a worker process.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct ProcState {
    pub identity: ProcIdentity,
    pub lifecycle: ProcLifecycle,
    pub epoch: EpochId,
    pub claim: u64,
    pub alive: bool,
    pub shoot: RevocationState,
    pub reservations: SlotMap,
}

/// Retainer tuple `(deployment, scope, epoch)`.
pub type Retainer = (DeploymentId, ScopeId, EpochId);

/// State of one deployment (`dep[d]` in `DeviceStorage.tla`). `secret` is the token of the
/// current claim, drawn by the backend from the kernel's random source: a process reaches the
/// deployment's storage only by stating it, and the machine resolves it to `claim`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct DeploymentState {
    pub claim: u64,
    pub secret: u128,
    pub head: Option<HeadId>,
    pub epochs: Vec<EpochId>,
    pub published: Vec<EpochId>,
    pub discarded: Vec<EpochId>,
    pub named: NamedScopes,
}

/// Who a pending allocation is for: the worker that asked for it, which puts tensors in it, a
/// weight move, whose copy fills it, or a worker's derivation, whose Transfer Server task fills
/// it and whose key the ledger puts in it once every copy landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum StorageHolder {
    Proc(ProcId),
    Move,
    Derive(ProcId),
}

/// What a storage being derived holds once its copies landed: the read-only key it is derived
/// for, the tensors its copies read (each retained by the worker's scope and epoch), the key's
/// DLPack record (name, dtype, shape, strides), which the machine carries and never reads, and
/// the tag of the request it answers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Derivation {
    pub key: TensorKey,
    /// Logical byte length of the derived tensor (`<=` its physical storage's `size`).
    pub len: u64,
    pub sources: Vec<TensorId>,
    pub meta: Vec<u8>,
    pub tag: u64,
}

/// Lifecycle of a storage: its allocator creates it, then it waits empty for its holder, then
/// it holds tensors until its last tensor goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum StorageState {
    Allocating(StorageHolder),
    Allocated(StorageHolder),
    Retained,
}

/// State of one retained tensor `(key, location)`: the ledger's facts, and `meta`, the bytes
/// of its DLPack record (name, dtype, shape, strides), which the machine carries and never
/// reads.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct TensorRecord {
    pub access: TensorAccess,
    pub retainers: Vec<Retainer>,
    pub publisher: (DeploymentId, EpochId),
    pub writer: Option<ProcId>,
    pub standby: Vec<ProcId>,
    pub storage: StorageId,
    pub wrote: Vec<ProcId>,
    /// Byte offset of the tensor's first byte in its storage.
    pub offset: u64,
    /// Byte length of the tensor in its storage.
    pub len: u64,
    pub meta: Vec<u8>,
}

/// State of one backing storage allocation. `size` is the allocation's size as its allocator
/// observed it (the Transfer Server's VMM allocation, the server's memfd), or the size asked for
/// while it is being created.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct StorageRecord {
    pub location: LocationId,
    pub size: u64,
    pub owner: DeploymentId,
    pub state: StorageState,
    /// The GPU a weight move's host copy came from, which a restore returns it to.
    pub origin: Option<LocationId>,
    /// The derivation a storage held for one ([`StorageHolder::Derive`]) completes.
    pub derivation: Option<Derivation>,
}

/// Everything a [`DeviceStorage`] holds, as plain data: what crosses an exec of the Storage
/// Server's process ([`DeviceStorage::image`], [`DeviceStorage::restore`]). Outputs not yet
/// taken are not part of it: an image is taken once every output was carried out.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Image {
    pub heads: Vec<(HeadId, (DeploymentId, bool))>,
    pub deployments: Vec<(DeploymentId, DeploymentState)>,
    pub procs: Vec<(ProcId, ProcState)>,
    pub tensors: Vec<((TensorKey, LocationId), TensorRecord)>,
    pub storages: Vec<(StorageId, StorageRecord)>,
    pub limits: Vec<((DeploymentId, LocationId, EpochId), u64)>,
    pub lost: Vec<(Retainer, SlotMap)>,
    pub weights_only: Vec<(DeploymentId, EpochId)>,
    pub ts_reservations: SlotMap,
    pub gpu_locations: Vec<LocationId>,
    /// The room of each calibrated GPU.
    pub device_room: Vec<(LocationId, u64)>,
    /// Per-deployment, per-GPU caps on outside-quota reservations (`StorageTag::Sanitizer`).
    pub outside_limits: Vec<((DeploymentId, LocationId), u64)>,
    pub locations: Vec<LocationId>,
    pub sessions: Vec<(SessionId, (HeadId, bool))>,
    pub next_storage: u64,
}

/// One tensor of a worker's `Put`: it lies at `offset`, `len` bytes long, in storage `storage`,
/// an allocation the worker was granted and has not put yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Put {
    pub key: TensorKey,
    pub access: TensorAccess,
    pub storage: StorageId,
    pub offset: u64,
    pub len: u64,
    pub meta: Vec<u8>,
}

/// Inputs to [`DeviceStorage`]. Those that report how an output ended (`Allocated`, `Fenced`,
/// ...) hold a value only consuming that output constructs.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    HeadConnect {
        head: HeadId,
        deployment: DeploymentId,
    },
    HeadDisconnect {
        head: HeadId,
    },
    /// The head connection `to` takes its deployment's claim over from `from`, the connection
    /// that holds it (`Request::TakeClaim`): `to` becomes the deployment's head, and the claim,
    /// its epochs and everything they hold stay as they are. `from` stays connected, holding
    /// nothing of the claim, until its connection closes.
    HeadMove {
        from: HeadId,
        to: HeadId,
    },
    /// `secret`: a fresh token from the kernel's random source, which becomes the claim's token
    /// when the head claims the deployment anew.
    Claim {
        head: HeadId,
        claimant: ClaimantId,
        scopes: Vec<ScopeId>,
        epoch: EpochId,
        retire: Vec<EpochId>,
        secret: u128,
    },
    Unclaim {
        head: HeadId,
        epoch: EpochId,
        scopes: Vec<ScopeId>,
    },
    Publish {
        head: HeadId,
        epochs: Vec<EpochId>,
    },
    KeepWeights {
        head: HeadId,
        epochs: Vec<EpochId>,
        keep_exclusive: Vec<TensorKey>,
    },
    /// A worker's hello: `token` is the claim token it states, `None` when it states none.
    LaunchProc {
        proc_id: ProcId,
        identity: ProcIdentity,
        epoch: EpochId,
        token: Option<u128>,
    },
    ConnectProc {
        proc_id: ProcId,
    },
    DisconnectProc {
        proc_id: ProcId,
    },
    ProcDied {
        proc_id: ProcId,
    },
    /// A fence ended: [`Kill::exited`] or [`Kill::failed`].
    Fenced(Fenced),
    /// A worker asks for `bytes` of storage at `location`; `tag` names its request for the
    /// response.
    Allocate {
        proc_id: ProcId,
        location: LocationId,
        bytes: u64,
        tag: u64,
    },
    /// An allocation ended: [`Allocate::done`] or [`Allocate::failed`].
    Allocated(Allocated),
    /// A worker asks for a non-empty batch of storages of `sizes` bytes at `location` atomically;
    /// `tag` names its request for the response. Either every storage is admitted together against
    /// quota and GPU room or none is.
    AllocateBatch {
        proc_id: ProcId,
        location: LocationId,
        sizes: Vec<u64>,
        tag: u64,
    },
    /// A batch allocation ended: [`AllocateBatch::done`] or [`AllocateBatch::failed`].
    AllocatedBatch(AllocatedBatch),
    /// `proc_id` publishes `tensors` in allocations it was granted and has not put yet. The put
    /// names `storages` besides the storages its tensors lie in: each is such an allocation, and
    /// a named allocation no tensor lies in once the put is taken is freed.
    Put {
        proc_id: ProcId,
        tensors: Vec<Put>,
        storages: Vec<StorageId>,
    },
    /// The copies of `keys` at the locations `at` lists (every location when empty).
    Get {
        proc_id: ProcId,
        keys: Vec<TensorKey>,
        at: Vec<LocationId>,
        mode: GetMode,
    },
    /// Retain the copies of `keys` at `at` (every location when empty) for the caller's scope in
    /// its epoch, and release every other tensor the scope retains in the epoch.
    Retain {
        proc_id: ProcId,
        keys: Vec<TensorKey>,
        at: Vec<LocationId>,
    },
    /// End the caller's scope+epoch retention of `keys` at `at` (every location when empty) alone,
    /// leaving every other tensor retained by the scope in its epoch untouched (`O(|keys|)`).
    Unretain {
        proc_id: ProcId,
        keys: Vec<TensorKey>,
        at: Vec<LocationId>,
    },
    Promote {
        proc_id: ProcId,
        keys: Vec<TensorKey>,
    },
    ReleaseWrite {
        proc_id: ProcId,
        keys: Vec<TensorKey>,
    },
    Reserve {
        proc_id: ProcId,
        gpu: LocationId,
        limit: Option<u64>,
        items: Vec<(ItemId, u64)>,
    },
    TransferServerReserve {
        gpu: LocationId,
        items: Vec<(ItemId, u64)>,
    },
    TransferServerReset,
    /// A head moves `epoch`'s weights it alone retains on GPUs to host storage at `host`.
    Offload {
        head: HeadId,
        epoch: EpochId,
        host: LocationId,
        tag: u64,
    },
    /// A head moves `epoch`'s weights an offload left in host storage back to their GPUs.
    Restore {
        head: HeadId,
        epoch: EpochId,
        tag: u64,
    },
    /// A move's copy ended: [`Move::done`] or [`Move::failed`].
    Moved(Moved),
    /// A worker derives the read-only `key` at `location`, with physical storage size `bytes` and
    /// logical tensor byte length `len` (`len <= bytes`), from the read-only tensors `sources` of
    /// this host its scope and epoch retains: the server creates a storage of `bytes` physical
    /// bytes, counted on the quota at once, which a Transfer Server task fills; the key is put in
    /// it with length `len` and the worker's retainer only once every copy landed
    /// ([`Input::Derived`]). A derivation whose copies read another host's storage alone names no
    /// source here: that host's server answers for those bytes, and the copies' end decides the
    /// derivation. `meta` is the key's DLPack record; `tag` names the request for the response.
    Derive {
        proc_id: ProcId,
        key: TensorKey,
        location: LocationId,
        bytes: u64,
        len: u64,
        sources: Vec<TensorId>,
        meta: Vec<u8>,
        tag: u64,
    },
    /// A derivation's copy ended: [`Derive::done`] or [`Derive::failed`].
    Derived(Derived),
    /// An engine's main process opens its session under the claim token it states.
    OpenSession {
        head: HeadId,
        epoch: EpochId,
        generation: u64,
        token: Option<u128>,
    },
    CloseSession {
        head: HeadId,
        epoch: EpochId,
        generation: u64,
    },
    /// A session's open or close ended: [`Open::refused`] or [`Close::closed`].
    Session(SessionEnd),
    /// Set the room of GPU `gpu` to `bytes`, the bytes the server found free there at its start;
    /// accepted once per GPU while what the ledger counts there fits.
    Calibrate {
        gpu: LocationId,
        bytes: u64,
    },
    /// Set deployment `deployment`'s outside-quota reservation limit (`StorageTag::Sanitizer`) on GPU
    /// `gpu` to `bytes` (`0` clears the cap; a positive cap is accepted while current outside
    /// reservations for `(deployment, gpu)` fit).
    SetOutsideLimit {
        deployment: DeploymentId,
        gpu: LocationId,
        bytes: u64,
    },
    /// Forget every process and head nothing refers to any more.
    Prune,
}

/// How a fence ended. Only [`Kill::exited`] and [`Kill::failed`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Fenced {
    pub(crate) proc_id: ProcId,
    pub(crate) exited: bool,
}

/// How an allocation ended. Only [`Allocate::done`] and [`Allocate::failed`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Allocated {
    pub(crate) storage: StorageId,
    pub(crate) bytes: Option<u64>,
}

/// How a batch allocation ended. Only [`AllocateBatch::done`] and [`AllocateBatch::failed`]
/// construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct AllocatedBatch {
    pub(crate) storages: Vec<StorageId>,
    pub(crate) bytes: Option<Vec<u64>>,
}

/// How a move's copy ended. Only [`Move::done`] and [`Move::failed`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Moved {
    pub(crate) source: StorageId,
    pub(crate) target: StorageId,
    pub(crate) bytes: Option<u64>,
    pub(crate) tag: u64,
}

/// How a derivation's copy ended. Only [`Derive::done`] and [`Derive::failed`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Derived {
    pub(crate) storage: StorageId,
    pub(crate) bytes: Option<u64>,
}

/// How a session's open or close ended. Only [`Open::refused`] and [`Close::closed`] construct
/// one.
#[derive(Debug, PartialEq, Eq)]
pub struct SessionEnd {
    pub(crate) session: SessionId,
    pub(crate) closed: bool,
}

/// End the process `proc_id` (and its process group) and report once it exited and no GPU lists
/// it, or once it failed to leave by the deadline: its access passes on only then.
#[derive(Debug, PartialEq, Eq)]
pub struct Kill {
    pub(crate) proc_id: ProcId,
}

impl Kill {
    pub fn proc_id(&self) -> ProcId {
        self.proc_id
    }

    /// The process exited and left every GPU.
    pub fn exited(self) -> Input {
        Input::Fenced(Fenced { proc_id: self.proc_id, exited: true })
    }

    /// The process did not leave a GPU by the deadline, or its leaving could not be told.
    pub fn failed(self) -> Input {
        Input::Fenced(Fenced { proc_id: self.proc_id, exited: false })
    }
}

/// Create storage `storage` of at least `bytes` at `location` and report the size the allocator
/// made it: the quota counts that size, never one a client states.
#[derive(Debug, PartialEq, Eq)]
pub struct Allocate {
    pub(crate) storage: StorageId,
    pub(crate) location: LocationId,
    pub(crate) bytes: u64,
    pub(crate) tag: u64,
}

impl Allocate {
    pub fn storage(&self) -> StorageId {
        self.storage
    }

    pub fn location(&self) -> LocationId {
        self.location
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The request the allocation answers, as its input named it.
    pub fn tag(&self) -> u64 {
        self.tag
    }

    /// The allocator created the storage, `observed` bytes long.
    pub fn done(self, observed: u64) -> Input {
        Input::Allocated(Allocated { storage: self.storage, bytes: Some(observed) })
    }

    /// The allocator created nothing.
    pub fn failed(self) -> Input {
        Input::Allocated(Allocated { storage: self.storage, bytes: None })
    }
}

/// Create every storage of `storages` (`(storage, bytes)`) at `location` and report the sizes the
/// allocator made them: the quota and GPU room count the observed sizes together, or the entire
/// batch is rolled back atomically.
#[derive(Debug, PartialEq, Eq)]
pub struct AllocateBatch {
    pub(crate) storages: Vec<(StorageId, u64)>,
    pub(crate) location: LocationId,
    pub(crate) tag: u64,
}

impl AllocateBatch {
    pub fn storages(&self) -> &Vec<(StorageId, u64)> {
        &self.storages
    }

    pub fn location(&self) -> LocationId {
        self.location
    }

    /// The request the batch allocation answers, as its input named it.
    pub fn tag(&self) -> u64 {
        self.tag
    }

    /// The allocator created every storage of the batch with the observed sizes `observed` (in
    /// the order of [`Self::storages`]).
    pub fn done(self, observed: Vec<u64>) -> Input {
        let mut ids: Vec<StorageId> = Vec::new();
        let mut i: usize = 0;
        while i < self.storages.len()
            invariant
                0 <= i <= self.storages@.len(),
            decreases self.storages@.len() - i,
        {
            ids.push(self.storages[i].0);
            i += 1;
        }
        Input::AllocatedBatch(AllocatedBatch { storages: ids, bytes: Some(observed) })
    }

    /// The allocator failed to create the batch: every storage of the batch is freed atomically.
    pub fn failed(self) -> Input {
        let mut ids: Vec<StorageId> = Vec::new();
        let mut i: usize = 0;
        while i < self.storages.len()
            invariant
                0 <= i <= self.storages@.len(),
            decreases self.storages@.len() - i,
        {
            ids.push(self.storages[i].0);
            i += 1;
        }
        Input::AllocatedBatch(AllocatedBatch { storages: ids, bytes: None })
    }
}

/// Create storage `target` of at least `bytes` at `location`, copy the whole of storage
/// `source` into it, and report the size the allocator made it once the copy ended.
#[derive(Debug, PartialEq, Eq)]
pub struct Move {
    pub(crate) source: StorageId,
    pub(crate) target: StorageId,
    pub(crate) location: LocationId,
    pub(crate) bytes: u64,
    pub(crate) tag: u64,
}

impl Move {
    pub fn source(&self) -> StorageId {
        self.source
    }

    pub fn target(&self) -> StorageId {
        self.target
    }

    pub fn location(&self) -> LocationId {
        self.location
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn tag(&self) -> u64 {
        self.tag
    }

    /// The target exists, `observed` bytes long, and holds the source's bytes.
    pub fn done(self, observed: u64) -> Input {
        Input::Moved(Moved { source: self.source, target: self.target, bytes: Some(observed), tag: self.tag })
    }

    /// The target was not created or the copy did not complete.
    pub fn failed(self) -> Input {
        Input::Moved(Moved { source: self.source, target: self.target, bytes: None, tag: self.tag })
    }
}

/// Create storage `storage` of at least `bytes` at `location` and fill it by a Transfer Server
/// task from the spans of the derivation request `tag` names; report the size the allocator made
/// it once every copy of the task landed, or that the task ended otherwise. Nothing reads the
/// storage before: the ledger puts the derived key in it only on [`Derive::done`].
#[derive(Debug, PartialEq, Eq)]
pub struct Derive {
    pub(crate) storage: StorageId,
    pub(crate) location: LocationId,
    pub(crate) bytes: u64,
    pub(crate) tag: u64,
}

impl Derive {
    pub fn storage(&self) -> StorageId {
        self.storage
    }

    pub fn location(&self) -> LocationId {
        self.location
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The request the derivation answers, as its input named it.
    pub fn tag(&self) -> u64 {
        self.tag
    }

    /// The storage exists, `observed` bytes long, and every copy of its task landed.
    pub fn done(self, observed: u64) -> Input {
        Input::Derived(Derived { storage: self.storage, bytes: Some(observed) })
    }

    /// The storage was not created, or its task ended without copying every chunk (cancelled,
    /// past its deadline, failed, or its Transfer Server lost).
    pub fn failed(self) -> Input {
        Input::Derived(Derived { storage: self.storage, bytes: None })
    }
}

/// Open session `session` for the head `head`; report a buffer pool's refusal of it.
#[derive(Debug, PartialEq, Eq)]
pub struct Open {
    pub(crate) head: HeadId,
    pub(crate) session: SessionId,
}

impl Open {
    pub fn head(&self) -> HeadId {
        self.head
    }

    pub fn session(&self) -> SessionId {
        self.session
    }

    /// The buffer pool refused the session's layout: no session opened.
    pub fn refused(self) -> Input {
        Input::Session(SessionEnd { session: self.session, closed: false })
    }
}

/// Close session `session`: at once (`follow` false: its opener closed it), or once the engine's
/// processes `procs` and its opener are out of every GPU of `locations` (`follow` true: its
/// opener's connection closed). Report once it closed.
#[derive(Debug, PartialEq, Eq)]
pub struct Close {
    pub(crate) head: HeadId,
    pub(crate) session: SessionId,
    pub(crate) follow: bool,
    pub(crate) procs: Vec<ProcId>,
    pub(crate) locations: Vec<LocationId>,
}

impl Close {
    pub fn head(&self) -> HeadId {
        self.head
    }

    pub fn session(&self) -> SessionId {
        self.session
    }

    pub fn follow(&self) -> bool {
        self.follow
    }

    pub fn procs(&self) -> &Vec<ProcId> {
        &self.procs
    }

    pub fn locations(&self) -> &Vec<LocationId> {
        &self.locations
    }

    /// The session closed.
    pub fn closed(self) -> Input {
        Input::Session(SessionEnd { session: self.session, closed: true })
    }
}

/// Free storages the ledger no longer holds: their descriptors close.
///
/// The quotas stop counting them at once, which holds of the GPU only once nothing keeps their
/// memory: the backend carries a release out by closing the descriptors and having the Transfer
/// Server let go of every allocation, mapping and creating handle of them, and responds to the
/// request whose step released them only once the Transfer Server reports that done. A process
/// that hears that response finds the bytes free on its GPU.
#[derive(Debug, PartialEq, Eq)]
pub struct Release {
    pub(crate) storages: Vec<StorageId>,
}

impl Release {
    pub fn storages(&self) -> &Vec<StorageId> {
        &self.storages
    }
}

/// One tensor a grant maps, with its record.
#[derive(Debug, PartialEq, Eq)]
pub struct Granted {
    pub key: TensorKey,
    pub location: LocationId,
    pub storage: StorageId,
    pub offset: u64,
    pub len: u64,
    pub access: TensorAccess,
    pub meta: Vec<u8>,
}

/// Map the tensors `tensors` of the storages `storages` (each with its location and size) for the
/// caller: their descriptors travel with the response. `missing` lists the keys with no copy the
/// caller sees.
#[derive(Debug, PartialEq, Eq)]
pub struct Grant {
    pub(crate) tensors: Vec<Granted>,
    pub(crate) storages: Vec<(StorageId, LocationId, u64)>,
    pub(crate) missing: Vec<TensorKey>,
}

impl Grant {
    pub fn tensors(&self) -> &Vec<Granted> {
        &self.tensors
    }

    pub fn storages(&self) -> &Vec<(StorageId, LocationId, u64)> {
        &self.storages
    }

    pub fn missing(&self) -> &Vec<TensorKey> {
        &self.missing
    }
}

/// Give the worker the storage an allocation created: its descriptor travels with the response.
#[derive(Debug, PartialEq, Eq)]
pub struct Granting {
    pub(crate) storage: StorageId,
    pub(crate) location: LocationId,
    pub(crate) bytes: u64,
}

impl Granting {
    pub fn storage(&self) -> StorageId {
        self.storage
    }

    pub fn location(&self) -> LocationId {
        self.location
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Give the worker every storage a batch allocation created (`(storage, observed_bytes)` at
/// `location`, in request order): their descriptors travel with the response in the same order.
#[derive(Debug, PartialEq, Eq)]
pub struct GrantingBatch {
    pub(crate) storages: Vec<(StorageId, u64)>,
    pub(crate) location: LocationId,
}

impl GrantingBatch {
    pub fn storages(&self) -> &Vec<(StorageId, u64)> {
        &self.storages
    }

    pub fn location(&self) -> LocationId {
        self.location
    }
}

/// What an accepted request came to, for its response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Done {
    /// A claim stands: its number, its token, and the epochs on trial it rolled back.
    Claimed {
        deployment: DeploymentId,
        claim: u64,
        secret: u128,
        rolled_back: Vec<EpochId>,
    },
    /// A retention ended for `released` tensors (unclaim, keep weights, retain).
    Retained {
        released: u64,
    },
    /// Epochs published; `newly` were not published before.
    Published {
        newly: Vec<EpochId>,
    },
    Put,
    Promoted,
    Released,
    /// A reservation stands on `gpu` for the caller's deployment (none for the Transfer Server).
    Reserved {
        gpu: LocationId,
        deployment: Option<DeploymentId>,
    },
    /// A move's copy ended and its copies lie in its target, or the move had nothing to move.
    Moved {
        tag: u64,
    },
    /// A derivation's copies landed and its key lies, read-only, in its storage.
    Derived {
        tag: u64,
    },
    /// A GPU's room was calibrated.
    Calibrated,
    /// A deployment's outside-quota reservation cap on a GPU was updated.
    OutsideLimitSet,
}

/// Outputs emitted by [`DeviceStorage`].
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    Done(Done),
    Refused {
        reason: Refusal,
    },
    /// The request waits until the fences it started (or that run already) end.
    Wait,
    Kill(Kill),
    Allocate(Allocate),
    Granting(Granting),
    AllocateBatch(AllocateBatch),
    GrantingBatch(GrantingBatch),
    Grant(Grant),
    Release(Release),
    Move(Move),
    Derive(Derive),
    Open(Open),
    Close(Close),
}

/// Reasons a [`DeviceStorage`] input is refused without mutating state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotHead,
    StaleClaim,
    UnheldEpoch,
    /// The claimed epoch was discarded after a rolled-back trial under the current claim.
    DiscardedEpoch,
    BlockedByWriter,
    ExclusiveReadForbidden,
    ForeignDeployment,
    StorageExists,
    ExclusivePutExists,
    /// A put, or a move's copy that would merge into the copy of its key at the location, meets
    /// a copy that an epoch held and not discarded published, which the caller's epoch (the
    /// moved copy's retainers' epochs) does not see: that epoch's processes read the copy, which
    /// stays theirs.
    HiddenCopy,
    QuotaExceeded,
    /// A deployment's outside-quota reservations on a GPU would exceed its declared cap.
    OutsideExceeded,
    /// What the ledger counts on a calibrated GPU would exceed its room.
    DeviceExceeded,
    NotStandby,
    UnknownProcess,
    /// A put names a storage that is not an allocation the caller holds, at the wrong location,
    /// or a range past its end, or puts an exclusive tensor beside another; or an allocation's
    /// allocator failed or returned fewer bytes than asked.
    NotAllocated,
    /// A calibration or outside-quota cap named a location that is not a GPU.
    NotGpu,
    /// A batch allocation asked for zero storages, or its observed sizes did not match the batch
    /// length.
    InvalidBatch,
    /// A fence the request waits for failed: the process kept its GPU.
    ShootDownFailed,
    /// A response to an output that is not outstanding.
    Unanswered,
    SessionOpen,
    NotOpener,
    /// A counter would overflow.
    Overflow,
    /// An input names one item twice.
    Repeated,
    /// A derivation names no source, or a source that is not a read-only tensor the caller's
    /// scope and epoch retains (at its request, or when its copies landed).
    NotDerivable,
    /// A move or derivation copy did not complete, or made a storage smaller than asked.
    CopyFailed,
}

/// Derived secondary indexes maintained in lockstep with [`DeviceStorage::tensors`] and
/// [`DeviceStorage::storages`] (`ledger`).
pub(crate) struct LedgerIndexes {
    /// The tensors each `(deployment, epoch)` retains, grouped by `(scope, access)` (`0` read-only,
    /// `1` exclusive), so epoch/scope retention updates and move planning avoid scanning other epochs.
    pub(crate) retained: RetainedIndex,
    /// The tensors each process is the writer, a standby or a past writer of.
    pub(crate) refs: DenseMap<ProcId, DenseMap<TensorId, ()>>,
    /// The tensors that lie in each storage (exact domain match with `storages`).
    pub(crate) members: DenseMap<StorageId, DenseMap<TensorId, ()>>,
    /// The bytes of the storages each deployment owns at each location.
    pub(crate) bytes: DenseMap<(DeploymentId, LocationId), u64>,
    /// The allocations no tensor lies in yet (allocating or allocated).
    pub(crate) pending: DenseMap<StorageId, ()>,
}

/// Physical GPU locations, known storage locations, calibrated whole-device rooms, and
/// per-deployment outside-quota caps (`gpu_locations ⊆ locations`, `device_room ⊆ gpu_locations`,
/// `outside_limits ⊆ gpu_locations`).
pub(crate) struct DeviceTopology {
    pub(crate) gpu_locations: Vec<LocationId>,
    /// Every location a storage was asked for at (and every GPU): the copies of a key lie at
    /// these.
    pub(crate) locations: Vec<LocationId>,
    /// The bytes each calibrated GPU holds for what the ledger counts on it
    /// ([`Input::Calibrate`]): the room the Storage Server found free there at its start.
    pub(crate) device_room: Vec<(LocationId, u64)>,
    /// Per-deployment, per-GPU caps on outside-quota reservations (`StorageTag::Sanitizer`), set by
    /// [`Input::SetOutsideLimit`]. Absent means uncapped (still subject to calibrated GPU room).
    pub(crate) outside_limits: DenseMap<(DeploymentId, LocationId), u64>,
}

/// Deduplicated sideband log of storages touched since the backend last called
/// [`DeviceStorage::take_changed`]; kept outside `DeviceStorageSpec`.
pub(crate) struct ChangeLog {
    /// Whether the ledger notes the storages its changes touch in `changed`: a backend that keeps
    /// figures derived from the storages and their tensors turns it on
    /// ([`DeviceStorage::track_changes`]); off, `changed` stays empty.
    pub(crate) tracking: bool,
    /// Distinct storages whose record, or the record of a tensor in them, changed since the
    /// backend last took them ([`DeviceStorage::take_changed`]).
    pub(crate) changed: DenseMap<StorageId, ()>,
}

impl ChangeLog {
    pub(crate) open spec fn wf(&self) -> bool {
        self.changed.wf()
    }

    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
    {
        ChangeLog {
            tracking: false,
            changed: DenseMap::new(),
        }
    }

    pub(crate) fn record(&mut self, s: StorageId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if self.tracking {
            let _ = self.changed.insert(s, ());
        }
    }
}

/// Pure Storage Server claim/retention/quota/fencing machine: the only ledger of the GPU storage
/// the Storage Server holds.
pub struct DeviceStorage {
    pub(crate) heads: Vec<(HeadId, (DeploymentId, bool))>,
    pub(crate) deployments: Vec<(DeploymentId, DeploymentState)>,
    pub(crate) procs: Vec<(ProcId, ProcState)>,
    pub(crate) tensors: DenseMap<(TensorKey, LocationId), TensorRecord>,
    pub(crate) storages: DenseMap<StorageId, StorageRecord>,
    pub(crate) indexes: LedgerIndexes,
    pub(crate) limits: Vec<((DeploymentId, LocationId, EpochId), u64)>,
    pub(crate) lost: Vec<(Retainer, SlotMap)>,
    pub(crate) weights_only: Vec<(DeploymentId, EpochId)>,
    pub(crate) ts_reservations: SlotMap,
    pub(crate) devices: DeviceTopology,
    pub(crate) sessions: Vec<(SessionId, (HeadId, bool))>,
    pub(crate) next_storage: u64,
    pub(crate) outputs: FifoQueue<Output>,
    pub(crate) changes: ChangeLog,
}

/// The reservation slot id of [`QuotaClass::DeviceRoomOnly`] ([`StorageTag::Sanitizer`]):
/// counted against the GPU's calibrated whole-device room and its deployment's outside-quota cap,
/// never against its deployment's quota.
pub const SANITIZER_ITEM: ItemId = 4;

/// Projects a process reservation slot id onto its 3-class [`QuotaClass`].
///
/// Verus quota inequalities (`QuotaBound` and `DeviceBound`) inspect only whether a slot maps to
/// [`QuotaClass::DeviceRoomOnly`], never diagnostic [`StorageTag`] labels.
pub fn item_quota_class(item: ItemId) -> (res: QuotaClass)
    ensures
        (res == QuotaClass::DeviceRoomOnly) == (item == SANITIZER_ITEM),
        res != QuotaClass::ServerRetained,
{
    if item == SANITIZER_ITEM {
        QuotaClass::DeviceRoomOnly
    } else {
        QuotaClass::ProcessQuota
    }
}

/// Whether `item` is accounted outside its deployment's quota (`QuotaClass::DeviceRoomOnly`).
pub(crate) fn item_outside_exec(item: ItemId) -> (res: bool)
    ensures
        res == (item == SANITIZER_ITEM),
{
    !item_quota_class(item).in_quota()
}

} // verus!

/// Diagnostic storage tag for logs, `/metrics`, and per-subsystem reservation slots.
///
/// Kept outside `verus!` by design: never enters Verus quota inequalities, which inspect only the
/// 3-class [`QuotaClass`] domain.
// Keeps single-line `cfg_attr(..., serde)` required by `verus_core.sh` Audit 1.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum StorageTag {
    /// Read-only device storages the server retains: an epoch's weights.
    Weights,
    /// The device storages of one KV cache segment.
    CacheSegment,
    /// Exclusive device storages the server retains beside the KV cache's value planes: the
    /// cache's flags and scales, the buffer pool, the latent buffers.
    Exclusive,
    /// A worker's CUDA graph storage pool: the storage its captured graphs address.
    GraphPool,
    /// Driver-owned process storage: CUDA context, communicator buffers, loaded modules,
    /// instantiated graphs, and runtime tables.
    Process,
    /// Device storage a process holds to stage transfers.
    Staging,
    /// Device storage of the Transfer Server's CUDA context while it has work on the GPU.
    TransferContext,
    /// Device storage a colocated sanitizer holds outside its deployment's quota: counted only
    /// against the GPU's calibrated whole-device room.
    Sanitizer,
    /// Device storage a worker holds in its private VMM region, booked before `cuMemCreate`.
    Private,
}

impl StorageTag {
    /// The 3-class accounting domain governing quota inequalities for this tag.
    pub const fn quota_class(self) -> QuotaClass {
        match self {
            Self::Weights | Self::CacheSegment | Self::Exclusive => QuotaClass::ServerRetained,
            Self::GraphPool
            | Self::Process
            | Self::Staging
            | Self::TransferContext
            | Self::Private => QuotaClass::ProcessQuota,
            Self::Sanitizer => QuotaClass::DeviceRoomOnly,
        }
    }

    /// Ledger reservation slot id for process-reserved tags (`None` for server-retained tags).
    pub const fn slot_id(self) -> Option<ItemId> {
        match self {
            Self::GraphPool => Some(0),
            Self::Process => Some(1),
            Self::Staging => Some(2),
            Self::TransferContext => Some(3),
            Self::Sanitizer => Some(SANITIZER_ITEM),
            Self::Private => Some(5),
            Self::Weights | Self::CacheSegment | Self::Exclusive => None,
        }
    }

    /// Recovers the diagnostic tag for a ledger reservation slot id.
    pub const fn from_slot_id(id: ItemId) -> Option<Self> {
        match id {
            0 => Some(Self::GraphPool),
            1 => Some(Self::Process),
            2 => Some(Self::Staging),
            3 => Some(Self::TransferContext),
            4 => Some(Self::Sanitizer),
            5 => Some(Self::Private),
            _ => None,
        }
    }

    /// Whether a process reserves this tag itself rather than the server deriving it from retained
    /// storages.
    pub const fn of_process(self) -> bool {
        !matches!(self.quota_class(), QuotaClass::ServerRetained)
    }

    /// Whether this tag counts against its deployment's quota limit on the GPU.
    pub const fn in_quota(self) -> bool {
        !matches!(self.quota_class(), QuotaClass::DeviceRoomOnly)
    }

    /// Diagnostic name as listings and `/metrics` print it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::CacheSegment => "cache_segment",
            Self::Exclusive => "exclusive",
            Self::GraphPool => "graph_pool",
            Self::Process => "process",
            Self::Staging => "staging",
            Self::TransferContext => "transfer_context",
            Self::Sanitizer => "sanitizer",
            Self::Private => "private",
        }
    }
}

/// Inputs a recorded trace states, built without the outputs they answer: a replay of a trace
/// (`tools/verification/device-storage`) feeds the machine what a serving run fed it. Only
/// verification builds have them.
#[cfg(any(test, feature = "verification"))]
impl Fenced {
    pub fn forge(proc_id: ProcId, exited: bool) -> Self {
        Self { proc_id, exited }
    }
}

#[cfg(any(test, feature = "verification"))]
impl Allocated {
    pub fn forge(storage: StorageId, bytes: Option<u64>) -> Self {
        Self { storage, bytes }
    }
}

#[cfg(any(test, feature = "verification"))]
impl AllocatedBatch {
    pub fn forge(storages: Vec<StorageId>, bytes: Option<Vec<u64>>) -> Self {
        Self { storages, bytes }
    }
}

#[cfg(any(test, feature = "verification"))]
impl Moved {
    pub fn forge(source: StorageId, target: StorageId, bytes: Option<u64>, tag: u64) -> Self {
        Self {
            source,
            target,
            bytes,
            tag,
        }
    }
}

#[cfg(any(test, feature = "verification"))]
impl Derived {
    pub fn forge(storage: StorageId, bytes: Option<u64>) -> Self {
        Self { storage, bytes }
    }
}

#[cfg(any(test, feature = "verification"))]
impl SessionEnd {
    pub fn forge(session: SessionId, closed: bool) -> Self {
        Self { session, closed }
    }
}
