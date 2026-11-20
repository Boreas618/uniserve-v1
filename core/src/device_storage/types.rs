use std::collections::{BTreeMap, BTreeSet};

use vstd::prelude::*;

use crate::collections::FifoQueue;

verus! {

/// Identifier of a deployment managed by the Storage Server.
pub type DeploymentId = u32;
/// Identifier of a connected head (daemon).
pub type HeadId = u32;
/// Identifier of a worker process.
pub type ProcId = u32;
/// Scope name identifier inside a deployment.
pub type ScopeId = u32;
/// Engine epoch number.
pub type EpochId = u64;
/// Claimant role within an epoch (e.g., head vs updater).
pub type ClaimantId = u8;
/// Opaque tensor key identifier.
pub type TensorKey = u64;
/// Physical location identifier (GPU id or host id).
pub type LocationId = u32;
/// Opaque backing storage identifier.
pub type StorageId = u64;
/// Reservation item identifier (graph pool, staging, workspace, ...).
pub type ItemId = u8;

/// Tensor access class matching `storage::Sharing` (`Shared` = `"ro"`, `Private` = `"x"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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

/// Shoot-down lifecycle of a worker process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShootState {
    None,
    Killing,
    Done,
}

/// Connection lifecycle of a worker process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProcLifecycle {
    Idle,
    Launched,
    Connected,
    Closed,
}

/// Static identity of a worker process (`ProcOf[p]` in `DeviceStorage.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcIdentity {
    pub deployment: DeploymentId,
    pub scope: ScopeId,
    pub generation: u64,
}

/// Dynamic state of a worker process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcState {
    pub identity: ProcIdentity,
    pub lifecycle: ProcLifecycle,
    pub epoch: EpochId,
    pub claim: u64,
    pub alive: bool,
    pub shoot: ShootState,
    pub reservations: Vec<((LocationId, ItemId), u64)>,
}

/// Retainer tuple `(deployment, scope, epoch)`.
pub type Retainer = (DeploymentId, ScopeId, EpochId);

/// State of one deployment (`dep[d]` in `DeviceStorage.tla`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeploymentState {
    pub claim: u64,
    pub head: Option<HeadId>,
    pub epochs: Vec<EpochId>,
    pub published: Vec<EpochId>,
    pub discarded: Vec<EpochId>,
    pub named: Vec<(EpochId, Vec<(ClaimantId, Vec<ScopeId>)>)>,
}

/// State of one retained tensor `(key, location)`.
#[derive(Debug, PartialEq, Eq)]
pub struct TensorRecord {
    pub access: TensorAccess,
    pub retainers: Vec<Retainer>,
    pub publisher: (DeploymentId, EpochId),
    pub writer: Option<ProcId>,
    pub standby: Vec<ProcId>,
    pub storage: StorageId,
    pub wrote: Vec<ProcId>,
}

/// State of one backing storage allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageRecord {
    pub location: LocationId,
    pub size: u64,
}

/// Inputs to [`DeviceStorage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    HeadConnect {
        head: HeadId,
        deployment: DeploymentId,
    },
    HeadDisconnect {
        head: HeadId,
    },
    Claim {
        head: HeadId,
        claimant: ClaimantId,
        scopes: BTreeSet<ScopeId>,
        epoch: EpochId,
        retire: BTreeSet<EpochId>,
    },
    Unclaim {
        head: HeadId,
        epoch: EpochId,
        scopes: BTreeSet<ScopeId>,
    },
    Publish {
        head: HeadId,
        epochs: BTreeSet<EpochId>,
    },
    KeepWeights {
        head: HeadId,
        epochs: BTreeSet<EpochId>,
        keep_exclusive: BTreeSet<TensorKey>,
    },
    LaunchProc {
        proc_id: ProcId,
        identity: ProcIdentity,
        epoch: EpochId,
        claim: u64,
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
    ShootDone {
        proc_id: ProcId,
    },
    Put {
        proc_id: ProcId,
        key: TensorKey,
        access: TensorAccess,
        storage: StorageId,
        location: LocationId,
        size: u64,
    },
    Get {
        proc_id: ProcId,
        keys: Vec<(TensorKey, LocationId)>,
        mode: GetMode,
    },
    Promote {
        proc_id: ProcId,
        key: TensorKey,
        location: LocationId,
    },
    ReleaseWrite {
        proc_id: ProcId,
        keys: BTreeSet<TensorKey>,
    },
    Reserve {
        proc_id: ProcId,
        gpu: LocationId,
        limit: Option<u64>,
        items: BTreeMap<ItemId, u64>,
    },
    TransferServerReserve {
        gpu: LocationId,
        items: BTreeMap<ItemId, u64>,
    },
    TransferServerReset,
}

/// Outputs emitted by [`DeviceStorage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    Claimed {
        deployment: DeploymentId,
        claim: u64,
    },
    ShootDown {
        victims: Vec<ProcId>,
    },
    ReleasedStorages {
        storages: Vec<StorageId>,
    },
    Admitted,
    Refused {
        reason: Refusal,
    },
}

/// Reasons a [`DeviceStorage`] input is refused without mutating state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotHead,
    StaleClaim,
    UnheldEpoch,
    BlockedByWriter,
    ExclusiveReadForbidden,
    ForeignDeployment,
    StorageExists,
    ExclusivePutExists,
    QuotaExceeded,
    NotStandby,
    UnknownProcess,
}


/// Pure Storage Server claim/retention/quota/fencing machine.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DeviceStorage {
    pub(super) heads: Vec<(HeadId, (DeploymentId, bool))>,
    pub(super) deployments: Vec<(DeploymentId, DeploymentState)>,
    pub(super) procs: Vec<(ProcId, ProcState)>,
    pub(super) tensors: Vec<((TensorKey, LocationId), TensorRecord)>,
    pub(super) storages: Vec<(StorageId, StorageRecord)>,
    pub(super) limits: Vec<((DeploymentId, LocationId, EpochId), u64)>,
    pub(super) lost: Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
    pub(super) weights_only: Vec<(DeploymentId, EpochId)>,
    pub(super) ts_reservations: Vec<((LocationId, ItemId), u64)>,
    pub(super) gpu_locations: Vec<LocationId>,
    pub(super) outputs: FifoQueue<Output>,
}

} // verus!

impl Clone for TensorRecord {
    fn clone(&self) -> Self {
        Self {
            access: self.access,
            retainers: self.retainers.clone(),
            publisher: self.publisher,
            writer: self.writer,
            standby: self.standby.clone(),
            storage: self.storage,
            wrote: self.wrote.clone(),
        }
    }
}

impl Clone for DeviceStorage {
    fn clone(&self) -> Self {
        Self {
            heads: self.heads.clone(),
            deployments: self.deployments.clone(),
            procs: self.procs.clone(),
            tensors: self.tensors.clone(),
            storages: self.storages.clone(),
            limits: self.limits.clone(),
            lost: self.lost.clone(),
            weights_only: self.weights_only.clone(),
            ts_reservations: self.ts_reservations.clone(),
            gpu_locations: self.gpu_locations.clone(),
            outputs: self.outputs.clone(),
        }
    }
}

impl DeviceStorage {
    /// Creates an empty device-storage machine tracking quotas for `gpu_locations`.
    pub fn new(gpu_locations: impl IntoIterator<Item = LocationId>) -> Self {
        Self::from_gpus(gpu_locations.into_iter().collect())
    }
}
