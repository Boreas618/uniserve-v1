//! The frames of the peer link and the requests and responses they carry.
//!
//! Every frame the scheduler node sends a peer is a [`ToPeer`]: one [`MainProcessRequest`] under
//! the number the scheduler node's link gave it. Every frame a peer sends back is a [`FromPeer`]:
//! one [`MainProcessResponse`] under the number of the request it responds to. The number is the
//! frame's, not the request's: the link that sends a request numbers it, and the request and the
//! response themselves state none.
//!
//! Between the engine processes of an epoch these frames carry:
//!
//! - **The session.** The scheduler node relays its session with its host's buffer pool once,
//!   at the start ([`MainProcessRequest::Session`]): the layout it opened and the response, whose
//!   numbers every completion, block table and copy names. The peer responds once its ranks are
//!   open, bound, spawned and warm ([`MainProcessResponse::Placed`]): where their units lie, the
//!   segments they created, and what they serve.
//! - **The jobs of a worker group** whose ranks are on several hosts: its batches under the
//!   numbers the scheduler node gave them, the buffer pool's completions the
//!   ranks' device block tables are fed by, and the requests the ranks stamp. A request or a
//!   completion of the buffer pool travels as the record of its own encoding
//!   (`storage::runtime`), the one statement of its layout. Every response to a job states the
//!   last numbered job the responding process's ranks of the group have ended, so the group's
//!   `completed` is the smallest over all of its ranks.
//! - **A generation's switch, commit and rollback**, in the order of every group's jobs on
//!   every rank ([`MainProcessRequest::Switch`]).
//! - **The data plane's operations** on the peer's ranks ([`MainProcessRequest::Data`],
//!   [`DataOperation`]), each responded with what the operation returns, in the link's own
//!   encoding ([`MainProcessResponse::Operated`]); among them the operations the daemon commands
//!   on every rank beside the batches ([`RankOperation`]), responded with their typed reports
//!   ([`RankReports`]).
//! - **A sanitizer's slots** among a group's batches: the scheduler node enqueues a slot on the
//!   peer's ranks and releases or aborts it ([`MainProcessRequest::SanitizerSlot`],
//!   [`MainProcessRequest::ReleaseSanitizerSlot`]). A sanitizer that runs on the peer's host
//!   alone asks the scheduler node for the slot and decides it
//!   ([`MainProcessResponse::SanitizerSlotWanted`], [`MainProcessRequest::SanitizerSlotPrepared`],
//!   [`MainProcessResponse::SanitizerSlotDecided`]).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, GroupId, Open, Opened, Request, RequestId, Segments};

use crate::batch::{BatchOutput, Capacity, ErrorCode, ScheduleOutput};
use crate::storage::capacity::Room;
use crate::storage::client::ReclaimGpuInfo;
use crate::storage::pool::info::{CacheTable, SegmentReach};
use crate::storage::weights::WeightsUpdated;
use crate::worker::capture::Key;
use crate::worker::completion::{ColdInstallAck, ColdInstallAction};

/// One completion of a [`MainProcessRequest::Map`] in its records: the slot
/// it is entered under and the records the storage protocol encodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct EncodedMapping {
    /// The slot under which the request's entries are kept in the group
    /// (`u32::MAX` for a completion that names no owner).
    pub slot: u32,
    /// The request's record (`storage::runtime::Request::encode`), under
    /// the request's number; `None` for a completion that responds to no
    /// request (`Move`, `Freed`).
    pub request: Option<Vec<u8>>,
    /// The completion's record (`storage::runtime::Completion::encode`),
    /// under the number of the request it responds.
    pub completion: Vec<u8>,
}

impl EncodedMapping {
    /// The records of `mapping`.
    fn new(mapping: &crate::scheduler::Mapping) -> Self {
        let request = mapping.request.as_ref().map(|request| {
            let mut encoded = Vec::new();
            request.encode(mapping.id, &mut encoded);
            encoded
        });
        let mut completion = Vec::new();
        mapping.completion.encode(mapping.id, &mut completion);

        Self {
            slot: mapping.slot,
            request,
            completion,
        }
    }

    /// The mapping these records state.
    ///
    /// # Errors
    ///
    /// When a record does not decode, or the request's number is not the one
    /// the completion responds.
    pub(crate) fn decode(&self) -> crate::worker::Result<crate::scheduler::Mapping> {
        let read =
            |error| crate::worker::Error::transport_source("reading the records of a map", error);
        let (responded, completion) = Completion::decode(&self.completion).map_err(read)?;
        let request = match &self.request {
            Some(record) => {
                let (id, request) = Request::decode(record).map_err(read)?;
                if responded != id {
                    return Err(crate::worker::Error::transport(format!(
                        "a map carries request {} with the completion of request {}",
                        id.0, responded.0
                    )));
                }
                Some(request)
            }
            None => None,
        };

        Ok(crate::scheduler::Mapping {
            slot: self.slot,
            id: responded,
            request,
            completion,
        })
    }
}

/// Unsolicited Storage Server reclaim signal relayed from a peer host's local head connection to
/// the scheduler node over the peer link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PeerReclaim {
    Reclaim {
        gpu: [u8; 16],
        bytes: u64,
    },
    LiftReclaim {
        gpu: [u8; 16],
    },
    /// `Event::DescribeRelease` of a peer's GPU: the scheduler node states the plan.
    DescribeRelease {
        gpu: [u8; 16],
        need: u64,
    },
    /// `Event::Release` of a peer's GPU.
    Release {
        gpu: [u8; 16],
        command: u64,
        objects: Vec<u64>,
    },
    /// `Event::Hand` of a peer's GPU.
    Hand {
        gpu: [u8; 16],
        command: u64,
        request: storage::protocol::RequestKey,
    },
}

/// Engine-to-worker request envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MainProcessRequest {
    /// Relays the scheduler node's session with its host's buffer pool, once, after `Open` was
    /// responded: the peer's ranks map the segments `opened` states, create the rest, and take
    /// their parts of the host regions at their own host's Storage Server. Responds with
    /// [`MainProcessResponse::Placed`] once the peer's ranks are open, bound, spawned and warm.
    Session {
        /// The layout the scheduler node opened the session with.
        open: Box<Open>,
        /// The buffer pool's response: the numbers of the regions and their segment tables.
        opened: Box<Opened>,
    },
    /// Submits a batch to the process's ranks of its group. Responds with
    /// [`MainProcessResponse::Result`]: the batch's output and the `Finish` of
    /// each copy the ranks ran with it. When `coordinated` is set, the peer
    /// executes Phase-1 preparation on all participating local ranks, reports
    /// [`MainProcessResponse::BatchPrepared`], and waits for [`Self::ReleaseBatch`]
    /// before entering collective execution.
    Submit {
        /// The batch's number among the group's jobs that address its device
        /// block tables, which the scheduler node gave it.
        sequence: u64,
        /// Whether the process's ranks only take the number: another rank of
        /// the group runs the batch alone.
        pass: bool,
        /// Whether this batch participates in the cross-host two-phase prepare/release barrier.
        coordinated: bool,
        /// The batch.
        batch: Box<ScheduleOutput>,
    },
    /// Releases (when `proceed == true`) or aborts (when `proceed == false`) a previously
    /// submitted coordinated batch (`Submit { coordinated: true }`) once every participating host
    /// has reported Phase-1 readiness or any host failed preparation. Carries no response frame
    /// (`ToPeer::id == 0`).
    ReleaseBatch {
        group: GroupId,
        sequence: u64,
        proceed: bool,
        reason: Option<String>,
    },
    /// Enqueues a hardware-ordered sanitizer slot across `groups` on this peer host. Every
    /// participating local worker classifies itself in this process's `SanitizerSlotRegistry`
    /// with a `< 1us` non-blocking lookup, reports [`MainProcessResponse::BatchPrepared`], and
    /// waits for [`Self::ReleaseSanitizerSlot`]; then a worker whose device the sanitizer runs on
    /// fences and launches `token`, while one whose device it does not run on (a group wider than
    /// the sanitizer, or a host it does not span) serves on without action.
    SanitizerSlot { groups: Vec<GroupId>, token: u64 },
    /// Releases (`proceed == true`) or aborts (`proceed == false`) a previously submitted
    /// [`Self::SanitizerSlot`] across all participating workers on this peer host. Carries no
    /// response frame (`ToPeer::id == 0`).
    ReleaseSanitizerSlot {
        token: u64,
        proceed: bool,
        reason: Option<String>,
    },
    /// Answers a peer's [`MainProcessResponse::SanitizerSlotWanted`] once Phase 1 of the slot the
    /// scheduler node enqueued for it ended on every host the route spans: `ok` when every
    /// participating worker parked at the slot, or the reason it aborted. The peer's sanitizer
    /// decides the slot next ([`MainProcessResponse::SanitizerSlotDecided`]). Carries no response
    /// frame (`ToPeer::id == 0`).
    SanitizerSlotPrepared {
        token: u64,
        ok: bool,
        reason: Option<String>,
    },
    /// Answers a peer's [`MainProcessResponse::RoomWanted`] `token` once the scheduler node
    /// made the room the peer asked for from the epoch's KV cache (`refusal` is `None`), or
    /// could not, with the exact bytes a device still lacks. Carries no response frame
    /// (`ToPeer::id == 0`).
    RoomAnswered { token: u64, refusal: Option<String> },
    /// Maps completions of the buffer pool, in order, each with the request it
    /// responds, into the device block tables of the process's ranks of `group`:
    /// the process's route numbers them as the group's consecutive table jobs,
    /// as the scheduler node's route numbered them. One frame carries every
    /// mapping of one [`crate::scheduler::Executor::map`] call, so a step's many
    /// moves cost the link one frame and one response. Responds with an empty
    /// [`MainProcessResponse::Result`].
    Map {
        group: GroupId,
        mappings: Vec<EncodedMapping>,
    },
    /// Applies requests to the device block tables of the process's ranks of
    /// `group` and stamps them. Responds with a [`MainProcessResponse::Result`]
    /// that returns the requests, each with the group's stamp as the process's
    /// ranks state it.
    Stamp {
        group: GroupId,
        /// The requests' records (`storage::runtime::Request::encode`); their
        /// numbers are not read.
        requests: Vec<Vec<u8>>,
    },
    /// Switches every rank of the process to the prepared generation `generation`, between the
    /// jobs of every group passed before and after it. Responds with an empty
    /// [`MainProcessResponse::Result`].
    Switch { generation: u64 },
    /// Switches `buckets` to the prepared generation `generation` ahead of the others on every
    /// rank of the process, between the jobs of every group passed before and after it.
    /// Responds as [`Self::Switch`] is.
    SwitchBuckets { generation: u64, buckets: Vec<Key> },
    /// Responds with an empty [`MainProcessResponse::Result`] once every rank of the process
    /// installed the result of every bucket of `buckets` (every bucket the generation examines,
    /// when `None`) for the prepared generation `generation`, and with `Error` once one of them
    /// will not. It takes no place in any group's order, and its response waits on none.
    Ready {
        generation: u64,
        buckets: Option<Vec<Key>>,
    },
    /// Commits the trial of generation `generation` on every rank of the process, behind the
    /// jobs passed before it. Responds as [`Self::Switch`] is.
    Commit { generation: u64 },
    /// Rolls generation `generation` back on every rank of the process, between the jobs of
    /// every group passed before and after it. Responds as [`Self::Switch`] is.
    Rollback { generation: u64 },
    /// Enables staged cold-bucket installation for `group` on a peer participating in a
    /// multi-node group so completed cold captures wait for leader-ordered [`Self::InstallCold`],
    /// and relays cold-capture admissions back to the scheduler node via unsolicited
    /// [`MainProcessResponse::ColdAdmitted`] frames (`FromPeer::id == 0`).
    StageColdInstall { group: GroupId },
    /// Responds with an empty [`MainProcessResponse::Result`] once every serving rank of `group`
    /// in this process has captured, instantiated, and stashed cold bucket `key` for `generation`,
    /// with [`MainProcessResponse::Cancelled`] if cancelled or retryable after transient memory
    /// pressure, or with [`MainProcessResponse::Error`] if capture failed permanently. Driven by
    /// event-based completion callbacks with zero blocking waiter threads.
    ColdReady {
        group: GroupId,
        generation: u64,
        key: Key,
    },
    /// Phase-1 cross-rank cold-graph staging: validates and stages the pre-instantiated cold graph
    /// for `(generation, key)` on every serving rank of `group` in this process without activating
    /// replay yet, replying explicitly with [`MainProcessResponse::ColdInstalled`] carrying either
    /// [`ColdInstallAck::Installed`] or [`ColdInstallAck::Dropped`].
    StageCold {
        group: GroupId,
        generation: u64,
        key: Key,
    },
    /// Phase-2 cross-rank cold-graph activation or discard for `(generation, key)` on every
    /// serving rank of `group` in this process, ordered with batches under the group's lock.
    InstallCold {
        group: GroupId,
        generation: u64,
        key: Key,
        action: ColdInstallAction,
    },
    /// Runs one operation of the data plane on the process's ranks. Responds with
    /// [`MainProcessResponse::Operated`], or with [`MainProcessResponse::Error`] when the
    /// operation failed.
    Data { operation: DataOperation },
    /// Explicitly aborts multi-host epoch startup before or during the initial session rendezvous
    /// so every peer exits its session wait immediately with the scheduler node's failure reason.
    CancelStart { reason: String },
    /// Explicitly cancels an in-flight generation preparation on the peer (`PeerModules`), handled
    /// out-of-band on the peer link thread so it wakes both a blocked `peer-operations` waiter
    /// (`AwaitModules` / `AwaitRoom` / `AwaitPrepare`) and the peer's preparation thread
    /// immediately.
    CancelPrepare { generation: u64, reason: String },
    /// Requests orderly worker shutdown.
    Close,
}

impl MainProcessRequest {
    /// Constructs a batch-submission request of the batch numbered
    /// `sequence`, which the process's ranks only number when `pass` is set.
    #[cfg(test)]
    pub(crate) fn submit(sequence: u64, pass: bool, batch: ScheduleOutput) -> Self {
        Self::submit_coordinated(sequence, pass, false, batch)
    }

    /// Constructs a batch-submission request with explicit cross-host prepare coordination.
    pub(crate) fn submit_coordinated(
        sequence: u64,
        pass: bool,
        coordinated: bool,
        batch: ScheduleOutput,
    ) -> Self {
        Self::Submit {
            sequence,
            pass,
            coordinated,
            batch: Box::new(batch),
        }
    }

    /// Constructs a Phase-2 release or abort directive for a coordinated cross-host batch.
    pub(crate) fn release_batch(
        group: GroupId,
        sequence: u64,
        proceed: bool,
        reason: Option<String>,
    ) -> Self {
        Self::ReleaseBatch {
            group,
            sequence,
            proceed,
            reason,
        }
    }

    /// Constructs a coordinated hardware-ordered sanitizer slot dispatch for `groups`.
    pub(crate) fn sanitizer_slot(groups: Vec<GroupId>, token: u64) -> Self {
        Self::SanitizerSlot { groups, token }
    }

    /// Constructs a Phase-2 release or abort directive for a coordinated cross-host sanitizer slot.
    pub(crate) fn release_sanitizer_slot(
        token: u64,
        proceed: bool,
        reason: Option<String>,
    ) -> Self {
        Self::ReleaseSanitizerSlot {
            token,
            proceed,
            reason,
        }
    }

    /// Constructs the Phase-1 answer to a peer that asked for sanitizer slot `token`.
    pub(crate) fn sanitizer_slot_prepared(token: u64, ok: bool, reason: Option<String>) -> Self {
        Self::SanitizerSlotPrepared { token, ok, reason }
    }

    /// Constructs the answer to a peer that asked for room `token`: `made`, or why the room
    /// could not be made.
    pub(crate) fn room_answered(token: u64, made: std::result::Result<(), String>) -> Self {
        Self::RoomAnswered {
            token,
            refusal: made.err(),
        }
    }

    /// Constructs the request that maps `mappings`, in order, into the device
    /// block tables of `group`.
    pub(crate) fn map(group: GroupId, mappings: &[crate::scheduler::Mapping]) -> Self {
        Self::Map {
            group,
            mappings: mappings.iter().map(EncodedMapping::new).collect(),
        }
    }

    /// Constructs the request that has the ranks of `group` apply and stamp
    /// `requests`.
    pub(crate) fn stamp(group: GroupId, requests: &[Request]) -> Self {
        Self::Stamp {
            group,
            requests: records(requests),
        }
    }

    /// Constructs the request that relays the session `open` opened and `opened` responded.
    pub(crate) fn session(open: &Open, opened: &Opened) -> Self {
        Self::Session {
            open: Box::new(open.clone()),
            opened: Box::new(opened.clone()),
        }
    }

    /// Constructs the request that runs `operation` on the process's ranks.
    pub(crate) fn data(operation: DataOperation) -> Self {
        Self::Data { operation }
    }

    /// Constructs a startup-cancellation notification carrying the scheduler node's `reason`.
    pub(crate) fn cancel_start(reason: impl Into<String>) -> Self {
        Self::CancelStart {
            reason: reason.into(),
        }
    }

    /// Constructs an out-of-band generation-preparation cancellation notification for `generation`.
    pub(crate) fn cancel_prepare(generation: u64, reason: impl Into<String>) -> Self {
        Self::CancelPrepare {
            generation,
            reason: reason.into(),
        }
    }

    /// Constructs a worker-shutdown request.
    pub(crate) fn close() -> Self {
        Self::Close
    }
}

/// A frame of the peer link from the scheduler node to a peer: `request`, numbered `id` by the
/// scheduler node's link, which the response states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ToPeer {
    pub(crate) id: u64,
    pub(crate) request: MainProcessRequest,
}

/// A frame of the peer link from a peer to the scheduler node: `response`, the response to the
/// request the scheduler node numbered `id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct FromPeer {
    pub(crate) id: u64,
    pub(crate) response: MainProcessResponse,
}

/// One operation of the data plane (`crate::process::topology::binding::WeightBinding`) on a
/// peer's ranks, with the arguments of the method that runs it there. The response
/// ([`MainProcessResponse::Operated`]) is the method's typed [`OperatedReply`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DataOperation {
    /// Releases the segments of device region `region` (the buffer pool's number of a KV region)
    /// from segment `from` on, on every rank of `groups`, enforcing that `region` is already
    /// bounded down to `bounded_mapped` mapped segments (defaults to `from` when `None`).
    /// Responds to the CUDA ordinals of the devices of the ranks that gave segments back.
    ReleaseSegments {
        groups: Vec<GroupId>,
        region: u8,
        from: u32,
        bounded_mapped: Option<u32>,
    },
    /// Creates again the segments of device region `region` the ranks of `groups` gave back that
    /// lie before segment `to`, counted from each arena's first, or all of them. Responds to each
    /// such rank's segment table of the region.
    CreateSegments {
        groups: Vec<GroupId>,
        region: u8,
        to: Option<u32>,
    },
    /// Zero-copy imports existing shared predecessor segments of device region `region` up to
    /// segment `to` on the ranks of `groups` without allocating or zeroing. Responds to each such
    /// rank's segment table of the region.
    ImportSegments {
        groups: Vec<GroupId>,
        region: u8,
        to: u32,
    },
    /// Responds to the segment table of device region `region` of every rank of `groups`.
    SegmentTables { groups: Vec<GroupId>, region: u8 },
    /// Responds to where each rank of `groups` (of every group for `None`) keeps its part of its
    /// KV arena's units now, with its host's Storage Server endpoint: the runs of the segments
    /// the arena holds, which the scheduler node states again at its own host
    /// (`PlaceRemote`) after the ranks released or created segments, so the run index that
    /// resolves a lend follows them.
    Places { groups: Option<Vec<GroupId>> },
    /// Responds what the ranks of `groups` hold of device region `region` and how many segments
    /// they have room to hold ([`SegmentReach`]); none when no such rank splits its memory of it.
    FittingSegments { groups: Vec<GroupId>, region: u8 },
    /// Responds to the room of the device of every rank of `groups` whose memory of device region
    /// `region` is split.
    DeviceRooms { groups: Vec<GroupId>, region: u8 },
    /// Responds with dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)`
    /// for the arena owning `region` across `groups`, or `None` outside `"always"` mode.
    DualPoolUnits { groups: Vec<GroupId>, region: u8 },
    /// Cold-start working-buffer pre-mapping for the dual-arena pool owning `region` across
    /// `groups` (one batched `map_parked_range` per subregion before serving begins).
    PremapDualBuffers { groups: Vec<GroupId>, region: u8 },
    /// Maps `count` physical segments from the dual-arena free pool into `region`'s subregion
    /// across every rank of `groups` in one batched VMM call and zeroes newly mapped segments.
    MapFreeSegments {
        groups: Vec<GroupId>,
        region: u8,
        count: u32,
    },
    /// Migrates `count` physical segments across the dual-arena frontier into `target_region`
    /// across every rank of `groups` off the worker step loop (non-blocking lease drain + one
    /// batched `move_segments_range` + zeroing newly mapped segments).
    MigrateDualSegments {
        groups: Vec<GroupId>,
        target_region: u8,
        count: u32,
    },
    /// Responds with authoritative [`crate::storage::pool::info::DualLayout`] for `region`
    /// across `groups`, or `None` outside `"always"` dual-arena mode.
    DualLayout { groups: Vec<GroupId>, region: u8 },
    /// Parks `count` tail physical segments of `region` into the dual-arena free pool across every
    /// rank of `groups` off the worker step loop (non-blocking lease drain + one batched
    /// `park_range`), returning borrowed handles before the peer detaches.
    ParkDualSegments {
        groups: Vec<GroupId>,
        region: u8,
        count: u32,
    },
    /// Exact rollback inverse of [`Self::ParkDualSegments`]: maps the `count` just-parked tail
    /// handles (at the front of `free_slots` for `Immutable` or back of `free_slots` for
    /// `Mutable`) back into `region`'s subregion in exact pre-park order without owner-first
    /// reselection, preserving cross-host `DualPool` ownership and `peer_borrowed` symmetry.
    UnparkDualSegments {
        groups: Vec<GroupId>,
        region: u8,
        count: u32,
    },
    /// Atomically transfers ownership of every peer-owned handle currently mapped inside `region`
    /// to `region`'s subregion across every rank of `groups` (`DualPoolInput::Rehome`), driving
    /// `peer_borrowed(peer)` to `0` without moving any slot or VMM mapping.
    RehomeDualSegments { groups: Vec<GroupId>, region: u8 },
    /// Phase 1 of page relocation (`DualPoolInput::Relocate`): unmaps and parks every borrowed
    /// handle mapped inside `region` and maps each relocating own handle a second time at the
    /// hole a borrowed handle left, across every rank of `groups`.
    RelocateDualSegments { groups: Vec<GroupId>, region: u8 },
    /// Phase 3 of page relocation: shrinks the relocating subregion's extent to `L'`, awaits
    /// non-blocking lease drain (`Extent::is_returned`), and executes `DualPoolOutput::Unaliased`
    /// to unmap the old alias VA slots across every rank of `groups`.
    FinishRelocateDualSegments { groups: Vec<GroupId>, region: u8 },
    /// Updates the live `MutableArena` (`kv_rw`) segment demand floor across every rank of
    /// `groups` so demand-driven `epoch::grow` allocates directly into `kv_rw` before `kv_ro`.
    SetDualRwDemand {
        groups: Vec<GroupId>,
        region: u8,
        demand_segments: u32,
    },
    /// Maps up to `max_chunks` lowest unmapped step-page chunks (`column = 1`) that fit in the
    /// live GPU room on the peer's ranks (all fitting chunks when `None`), off the worker threads
    /// (`WeightBinding::grow_step_pages_here_bounded`). Responds with the chunks newly mapped
    /// ([`OperatedReply::Count`]).
    GrowStepPages {
        #[serde(default)]
        max_chunks: Option<u32>,
    },
    /// Asks live serving engines of the newest strictly-older predecessor epoch on this peer host
    /// to voluntarily release strictly-unheld (`past_running == 0 && past_unowned == 0`) KV tail
    /// segments covering `needed_by_gpu`, without invoking Storage Server reclaim or `Event::Hand`.
    /// Responds with [`OperatedReply::IdleTrim`].
    TrimPredecessorIdleTail {
        needed_by_gpu: BTreeMap<[u8; 16], u64>,
    },
    /// Maps step-page chunks `chunks` (indices of a group's chunks of request slots) on the
    /// peer's ranks of `groups`, off the worker threads, each chunk an exact private reservation
    /// of its bytes (`WeightBinding::map_step_chunks_here`). Responds with
    /// [`OperatedReply::Unit`] once every chunk is mapped and zeroed.
    MapStepChunks {
        groups: Vec<GroupId>,
        chunks: Vec<u32>,
    },
    /// Reports every peer GPU of `groups` whose live unreclaimed room (`cache_room`) does not
    /// currently hold unmapped step-page chunk `chunk`, mapped to the total chunk bytes required
    /// on that GPU (`WeightBinding::step_chunk_shortfalls_here`). Responds with
    /// [`OperatedReply::Room`]; an empty map means every rank of `groups` on this peer fits
    /// `chunk` without entering Storage Server reclaim.
    StepChunkShortfalls { groups: Vec<GroupId>, chunk: u32 },
    /// Non-disruptively maps step-page chunk `chunk` on the peer's ranks of `groups` only when
    /// every rank's live unreclaimed `cache_room` still holds `chunk`
    /// (`WeightBinding::premap_step_chunk_here_if_room`), refusing immediately with `Error::Quota`
    /// without invoking Storage Server reclaim otherwise. Responds with [`OperatedReply::Count`].
    PreMapStepChunkIfRoom { groups: Vec<GroupId>, chunk: u32 },
    /// Unmaps and releases step-page chunks `chunks` on the peer's ranks of `groups`, which no
    /// request of the epoch holds a slot row in any more
    /// (`WeightBinding::release_step_chunks_here`). Responds with the devices freed and the most
    /// bytes freed on one of them ([`OperatedReply::StepReleased`]).
    ReleaseStepChunks {
        groups: Vec<GroupId>,
        chunks: Vec<u32>,
    },
    /// The step-page chunks every one of the peer's ranks of `groups` maps
    /// (`WeightBinding::step_chunks_here`). Responds with [`OperatedReply::StepChunks`].
    StepChunks { groups: Vec<GroupId> },
    /// Suspends the graph pools and releases every segment. Returns every rank's segment table.
    Sleep,
    /// Suspends the graph pools.
    SuspendGraphs,
    /// Restores the graph pools.
    RestoreGraphs,
    /// Reserves what the ranks' processes hold beside their pools in their GPUs' quotas.
    ReserveServing,
    /// Re-settles exact `Item::Process` bytes on each device of the peer's ranks after a
    /// co-resident predecessor epoch retires.
    SettleProcess,
    /// Instantiates every graph of the ranks' warm-up the probe left (`WeightBinding::instantiate_graphs`).
    InstantiateGraphs,
    /// Puts the redistribution of the routed experts made for `order` in place. Responds to each
    /// rank's report.
    CommitExperts { order: BTreeMap<String, Vec<u32>> },
    /// Responds to the names of the weights every rank serves, in rank order and each rank's load
    /// order: what the identity of the deployment's weights is the digest of.
    ServingOrder,
    /// Installs the modules the scheduler node `built` of the built-in packages `builtins` and the
    /// deployment's `package`, and responds to the weights the model they compute reads on the
    /// peer's ranks that those ranks do not serve
    /// (`WeightBinding::added_weights`, [`OperatedReply::AddedWeights`]).
    AddedWeights {
        builtins: proto::config::Package,
        package: Option<proto::config::Package>,
        built: Box<(crate::modules::Built, Option<crate::modules::Built>)>,
    },
    /// Responds once the peer finished compiling and reading generation `generation`'s modules
    /// from disk (`bool`: whether any device of the peer needs a pre-prepare CUDA driver load at
    /// a boundary before off-boundary shape model loading).
    AwaitModules { generation: u64 },
    /// Loads the modules previously staged by [`Self::AwaitModules`] for generation `generation`
    /// into the peer's devices; invoked only while the scheduler node holds a batch boundary.
    LoadModules { generation: u64 },
    /// Responds once the peer measured generation `generation`'s shapes with the bytes each of
    /// its GPUs needs room for in the deployment's quota: what those shapes map of their own,
    /// their regions and step pages ([`OperatedReply::Room`]); none for a peer whose runners
    /// keep their shapes. A peer releases no KV segment of its own, so the scheduler node makes
    /// that room from the epoch's KV cache and tells the peer with [`Self::RoomMade`], before
    /// which the peer raises no quota for its shapes.
    AwaitRoom { generation: u64 },
    /// Tells the peer that every GPU it named in [`Self::AwaitRoom`] for generation `generation`
    /// has the room it asked for, so its preparation raises the quota for its shapes.
    RoomMade { generation: u64 },
    /// Responds once the peer finished off-boundary preparation staging for generation
    /// `generation` (`bool`: whether the peer needs to run worker preparation inside the
    /// scheduler node's quiescent batch boundary).
    AwaitPrepare { generation: u64 },
    /// Runs the staged worker preparation (and any combined CUDA module load) for generation
    /// `generation` on the peer; invoked only while the scheduler node holds a quiescent batch
    /// boundary with zero batches in flight.
    PrepareWorkers { generation: u64 },
    /// Reclaims evicted GPU module images and retired page-locked buffers on the peer and flushes
    /// deferred CUDA frees; invoked only while the scheduler node holds a quiescent batch boundary.
    Reclaim,
    /// Responds to the bytes the part of each GPU's quota limit of the peer that its KV cache may
    /// fill falls by under `fractions`, every rank's share of its GPU by the rank's number
    /// (`WeightBinding::lowered_limits`).
    LoweredLimits {
        fractions: std::collections::BTreeMap<u32, f64>,
    },
    /// Takes `fractions` as every rank's share of its GPU (`WeightBinding::set_fractions`).
    SetFractions {
        fractions: std::collections::BTreeMap<u32, f64>,
    },
    /// Starts the member of the scheduler node's sanitizer `0.instance` on the peer's host,
    /// after ending the one it held (`crate::process::sanitizer::SanitizerMember::start`).
    StartSanitizerMember(Box<crate::process::sanitizer::MemberStart>),
    /// Ends the member of the scheduler node's sanitizer `instance` on the peer's host, when
    /// the peer holds it (`crate::process::sanitizer::SanitizerMember::end`).
    EndSanitizerMember { instance: u64 },
    /// Queries reclaim context (`host_link_bytes_per_second`, `shared_cache_segments`,
    /// `has_other_epoch`) for `gpu` from the peer's local Storage Server head connection.
    ReclaimGpuInfo { gpu: [u8; 16] },
    /// Attaches temporary switch-time host regions on the peer's local Storage Server and maps
    /// their parts on every local rank (`WeightBinding::attach_temporary_host_parts`), rolling
    /// back only `rollback_names` (regions newly attached in this wave) if any local rank fails.
    AttachHost {
        attachments: Vec<storage::runtime::HostAttachment>,
        entries: Vec<(u8, String, u64, u8)>,
        rollback_names: Vec<String>,
    },
    /// Detaches temporary switch-time host regions from every local rank and the peer's local
    /// Storage Server (`WeightBinding::detach_temporary_host_parts`).
    DetachHost { names: Vec<String> },
    /// Reports switch reclaim progress or exhaustion for `gpu` to the peer's local Storage Server
    /// head connection (`Request::Reclaimed`).
    ReportReclaimed { gpu: [u8; 16], exhausted: bool },
    /// Reports that the switch reclaim pass for `gpu` failed with `reason` to the peer's local
    /// Storage Server head connection (`Request::ReclaimFailed`).
    ReportReclaimFailed { gpu: [u8; 16], reason: String },
    /// States the epoch's release plan of `gpu` to the peer's local Storage Server head connection
    /// (`Request::ReleasePlan`).
    ReportReleasePlan {
        gpu: [u8; 16],
        steps: Vec<storage::protocol::ReleaseStep>,
        complete: bool,
        lends: Vec<storage::protocol::RequestKey>,
    },
    /// Reports the Storage Server's command `command` on `gpu` done to the peer's local Storage
    /// Server head connection (`Request::CommandDone`).
    ReportCommandDone { gpu: [u8; 16], command: u64 },
    /// Runs an operation the daemon commands on every rank beside the batches. Responds to the
    /// peer's ranks' [`RankReports`].
    Rank(RankOperation),
}

impl DataOperation {
    /// Whether a peer runs the operation on a thread of its own rather than in arrival order on
    /// its operations thread: a mapping of step-page chunks waits for the Storage Server's
    /// answer to an exact demand, which may come only once the deployment's leaving epoch gave
    /// the bytes back, and no other operation of the data plane waits behind it.
    pub(crate) fn runs_apart(&self) -> bool {
        matches!(self, Self::MapStepChunks { .. })
    }
}

/// An operation the daemon commands on every rank of the engine beside the batches (the request
/// interface's data-plane engine commands): the main process runs it on its own ranks and relays
/// it to every peer's ([`DataOperation::Rank`]). None changes what a batch reads: an expert
/// redistribution copies into new storage, and its change of the served weights is a commit at a
/// boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RankOperation {
    /// Prepares the copies that put each named routed-expert layer's experts in its order.
    /// Responds with [`RankReports::ExpertAllocations`].
    PrepareExperts { orders: BTreeMap<String, Vec<u32>> },
    /// Runs the prepared copies beside the batches. Responds with [`RankReports::None`] once they
    /// completed.
    StartExperts,
    /// Abandons the prepared or copying redistribution. Responds with [`RankReports::None`].
    AbortExperts,
    /// Loads the LoRA adapter at `path` into `slot`. Returns [`RankReports::Adapters`].
    LoadAdapter { slot: u32, path: PathBuf },
    /// Releases `slot`'s adapter. Returns [`RankReports::Adapters`].
    UnloadAdapter { slot: u32 },
    /// The step values of a configuration revision (`proto::config::Tuning`), which the
    /// scheduler node relays to every peer before its own schedulers read them: the peer's
    /// control thread takes what it reads itself (its watchdog's bound, its report period, its
    /// comparison bound, its NVTX ranges). Responds with [`RankReports::None`].
    Tune(Box<proto::config::Tuning>),
    /// Reads the spans the process keeps in its rings that ended at or after `since`
    /// (nanoseconds since the Unix epoch). Responds with [`RankReports::Spans`].
    ReadSpans { since: u64 },
    /// Serves the probes of a program's packages, the built-in packages `builtins` and the
    /// deployment's `package`, on a peer process for an [`proto::reload::UpdateKind::Program`] swap,
    /// installing the modules the scheduler node `built`, the built-in packages' and the
    /// deployment's, so the peer never runs `cargo`. Responds with [`RankReports::None`].
    ServeProbes {
        builtins: proto::config::Package,
        package: Option<proto::config::Package>,
        built: Box<(crate::modules::Built, Option<crate::modules::Built>)>,
    },
}

/// What the ranks report of a [`RankOperation`], every rank's in rank order, the main process's
/// first and then each peer's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RankReports {
    /// The operation reports nothing.
    None,
    ExpertAllocations(Vec<ExpertAllocation>),
    Adapters(Vec<AdapterReport>),
    /// Each process's spans, as it named them.
    Spans(Vec<Vec<service::span::Span>>),
}

impl RankReports {
    /// Appends another process's reports of the same operation after these.
    ///
    /// # Errors
    ///
    /// Reports of another kind: the processes ran different operations.
    pub(crate) fn append(&mut self, other: Self) -> Result<(), String> {
        match (self, other) {
            (Self::None, Self::None) => {}
            (Self::ExpertAllocations(ours), Self::ExpertAllocations(theirs)) => ours.extend(theirs),
            (Self::Adapters(ours), Self::Adapters(theirs)) => ours.extend(theirs),
            (Self::Spans(ours), Self::Spans(theirs)) => ours.extend(theirs),
            (ours, theirs) => {
                return Err(format!(
                    "a process reported {theirs:?} beside {ours:?}: they ran different operations"
                ));
            }
        }
        Ok(())
    }
}

/// One rank's prepared allocation for a new expert order: the orders it took, the GPU it
/// allocated on (its UUID) and the bytes it reserves there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ExpertAllocation {
    pub(crate) orders: BTreeMap<String, Vec<u32>>,
    pub(crate) gpu: [u8; 16],
    pub(crate) bytes: u64,
}

/// One rank's adapter slot: the tensors a load mapped there; `None` for a release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AdapterReport {
    pub(crate) slot: u32,
    pub(crate) tensors: Option<u32>,
}

/// Typed response carried by [`MainProcessResponse::Operated`] for each [`DataOperation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OperatedReply {
    /// Acknowledgement for operations that return no payload (`SetFractions`, `SetDualRwDemand`,
    /// `SuspendGraphs`, `RestoreGraphs`, `ReserveServing`, `SettleProcess`,
    /// `InstantiateGraphs`, `LoadModules`, `RoomMade`, `PrepareWorkers`, `Reclaim`,
    /// `StartSanitizerMember`, `EndSanitizerMember`, `ReportReclaimed`, `ReportReclaimFailed`).
    Unit,
    /// Boolean reply (`AwaitModules`, `AwaitPrepare`).
    Bool(bool),
    /// The bytes each GPU of the peer, by UUID, needs room for (`AwaitRoom`); a GPU that needs
    /// none is not named.
    Room(BTreeMap<[u8; 16], u64>),
    /// Unsigned count reply (`GrowStepPages`).
    Count(u32),
    /// Outcome of a peer host's voluntary strictly-unheld predecessor KV tail trim
    /// (`DataOperation::TrimPredecessorIdleTail`).
    IdleTrim {
        freed_bytes: u64,
        already_satisfied: bool,
    },
    /// Freed CUDA device ordinals and the most bytes freed on one of them (`ReleaseStepChunks`).
    StepReleased { devices: Vec<u32>, bytes: u64 },
    /// The step-page chunks every one of the peer's ranks of the groups asked maps (`StepChunks`).
    StepChunks(crate::storage::pool::StepChunks),
    /// CUDA device ordinals freed by segment release (`ReleaseSegments`).
    Devices(Vec<u32>),
    /// Per-rank KV segment tables (`CreateSegments`, `SegmentTables`, `Sleep`).
    Tables(Vec<Option<CacheTable>>),
    /// Per rank whose units the scheduler node states, its host's Storage Server endpoint and
    /// where it keeps its part of its arena's or temporary host region's units (`Places`,
    /// `AttachHost`).
    Places(Vec<(String, Place)>),
    /// What a region's ranks hold and have room for (`FittingSegments`).
    Reach(Option<SegmentReach>),
    /// Per-rank GPU UUID, room, and unit bytes (`DeviceRooms`).
    DeviceRooms(Vec<([u8; 16], Room, u64)>),
    /// Per-GPU quota limit reduction in bytes (`LoweredLimits`).
    LoweredLimits(BTreeMap<[u8; 16], u64>),
    /// Previous per-rank GPU fractions recorded by a peer before applying `SetFractions`, used
    /// directly as the authoritative cross-host rollback target on split failure (including the
    /// very first `SetFractions` call of an epoch).
    PreviousFractions(BTreeMap<u32, f64>),
    /// Per-rank expert commit reports (`CommitExperts`).
    WeightsUpdated(Vec<WeightsUpdated>),
    /// Per-rank served weight load order (`ServingOrder`).
    ServingOrder(Vec<(u8, bool, Vec<String>)>),
    /// The weights a model of other modules reads on the peer's ranks that they do not serve
    /// (`AddedWeights`).
    AddedWeights(crate::process::topology::binding::AddedWeights),
    /// Dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)` across ranks.
    DualPool(Option<(u32, u32, u32, u32)>),
    /// Result of `MapFreeSegments`: resulting pool capacities plus the exact count of parked
    /// segments actually mapped (`0` when `free_held == 0`), bounding split-failure rollback so
    /// active segments are never parked.
    MappedFree {
        pool: Option<(u32, u32, u32, u32)>,
        mapped: u32,
    },
    /// Per-GPU reclaim context from a peer host's Storage Server (`DataOperation::ReclaimGpuInfo`).
    ReclaimGpuInfo(ReclaimGpuInfo),
    /// Authoritative dual-arena ownership/mapping snapshot for reclaim (`DualLayout`).
    DualLayout(Option<crate::storage::pool::info::DualLayout>),
    /// Reports from a [`RankOperation`] (`DataOperation::Rank`).
    Rank(RankReports),
}

impl OperatedReply {
    /// Short variant label for protocol-mismatch diagnostics.
    pub(crate) const fn kind_name(&self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::Bool(_) => "bool",
            Self::Room(_) => "room",
            Self::Count(_) => "count",
            Self::IdleTrim { .. } => "idle_trim",
            Self::StepReleased { .. } => "step_released",
            Self::StepChunks(_) => "step_chunks",
            Self::Devices(_) => "devices",
            Self::Tables(_) => "tables",
            Self::Places(_) => "places",
            Self::Reach(_) => "reach",
            Self::DeviceRooms(_) => "device_rooms",
            Self::LoweredLimits(_) => "lowered_limits",
            Self::PreviousFractions(_) => "previous_fractions",
            Self::WeightsUpdated(_) => "weights_updated",
            Self::ServingOrder(_) => "serving_order",
            Self::AddedWeights(_) => "added_weights",
            Self::DualPool(_) => "dual_pool",
            Self::MappedFree { .. } => "mapped_free",
            Self::ReclaimGpuInfo(_) => "reclaim_gpu_info",
            Self::DualLayout(_) => "dual_layout",
            Self::Rank(_) => "rank",
        }
    }
}

/// Kind discriminator carried by each worker response frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResponseKind {
    /// What a peer's ranks hold once its start relayed the session.
    Placed,
    /// Partial or terminal batch result.
    Result,
    /// Phase-1 prepare outcome for a coordinated cross-host batch.
    BatchPrepared,
    /// The value of a data plane's operation.
    Operated,
    /// Unsolicited Storage Server `Event::Reclaim` relayed from a peer host.
    Reclaim,
    /// Unsolicited Storage Server `Event::LiftReclaim` relayed from a peer host.
    LiftReclaim,
    /// Unsolicited Storage Server `Event::DescribeRelease` relayed from a peer host.
    DescribeRelease,
    /// Unsolicited Storage Server `Event::Release` relayed from a peer host.
    Release,
    /// Unsolicited Storage Server `Event::Hand` relayed from a peer host.
    Hand,
    /// Unsolicited cold-capture admission notification relayed from a peer host.
    ColdAdmitted,
    /// Unsolicited request of a sanitizer on a peer host for a sanitizer slot on this route.
    SanitizerSlotWanted,
    /// Unsolicited decision of a peer host's sanitizer on the slot it asked for.
    SanitizerSlotDecided,
    /// Unsolicited request of a peer for room on its GPUs from the epoch's KV cache.
    RoomWanted,
    /// Explicit Phase-1 per-host acknowledgement for [`MainProcessRequest::StageCold`].
    ColdInstalled,
    /// Explicit cancellation reply (for example retryable transient memory pressure or superseded
    /// cold capture) distinct from a permanent [`Self::Error`].
    Cancelled,
    /// Unsolicited orderly-close notification sent by a peer before dropping its link.
    Closing,
    /// Phase-1 acknowledgement sent by a peer immediately on receiving
    /// [`MainProcessRequest::Close`], confirming it has stopped accepting new batches and started
    /// orderly teardown before closing its connection at the end of Phase 2.
    CloseAck,
    /// Structured worker failure.
    Error,
}

/// Structured worker failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct MainProcessResponseError {
    /// Human-readable failure description.
    pub message: String,
    /// The failure's class, when the rank classified it.
    pub code: Option<ErrorCode>,
    /// Whether the worker is unsafe to serve further requests.
    pub fatal: bool,
    /// Whether the failure is a typed Storage Server / GPU quota refusal
    /// (`storage::protocol::ErrorKind::Quota`), preserved across the peer wire without message
    /// parsing.
    pub quota: bool,
    /// Originating rank on the peer host, when attributed to a specific rank.
    pub rank: Option<u32>,
    /// Whether this failure is a secondary Phase-1 prepare-barrier abort before execution.
    pub aborted_before_execute: bool,
    /// Whether the failure is a give-back the rank's dual pool refused because the peer
    /// subregion still maps the handles asked back (`Error::PeerBorrowed`): nothing was
    /// unmapped, and the segments are in use now. Preserved across the peer wire so the head
    /// tells it apart from a failed give-back without message parsing.
    pub peer_borrowed: bool,
    /// Optional worker phase that failed.
    pub phase: Option<String>,
    /// Call kind of the failed batch (for example `prefill`), or the forward
    /// mode of the failed numerical call within it; absent when the failure
    /// belongs to no batch with calls, such as an undecodable request, a
    /// submission refused at admission, or a lifecycle-only batch.
    pub route: Option<String>,
}

impl MainProcessResponseError {
    /// Constructs a recoverable operation error with `fatal = false` and `quota = false`.
    pub(crate) fn non_fatal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            fatal: false,
            quota: false,
            rank: None,
            aborted_before_execute: false,
            peer_borrowed: false,
            phase: None,
            route: None,
        }
    }

    /// Constructs the refusal of a give-back whose handles the rank's peer subregion still
    /// maps, carrying `peer_borrowed = true` so the receiving head leaves the region for a
    /// later pass instead of failing the operation.
    pub(crate) fn peer_borrowed(message: impl Into<String>) -> Self {
        Self {
            peer_borrowed: true,
            ..Self::non_fatal(message)
        }
    }

    /// Constructs a recoverable typed GPU quota refusal carrying `quota = true` so the receiving
    /// head classifies quota refusals strictly by wire discriminant without substring matching.
    pub(crate) fn quota(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            fatal: false,
            quota: true,
            rank: None,
            aborted_before_execute: false,
            peer_borrowed: false,
            phase: None,
            route: None,
        }
    }

    /// Constructs an unrecoverable fatal operation error (e.g. partial VMM unmap divergence)
    /// carrying `fatal = true` so the receiving head fails the engine without rolling back.
    pub(crate) fn fatal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            fatal: true,
            quota: false,
            rank: None,
            aborted_before_execute: false,
            peer_borrowed: false,
            phase: None,
            route: None,
        }
    }
}

impl std::fmt::Display for MainProcessResponseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Worker-to-engine response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::large_enum_variant,
    reason = "a batch's output travels by value once per batch, in the frame it is decoded from"
)]
pub(crate) enum MainProcessResponse {
    /// Responds to the relayed session ([`MainProcessRequest::Session`]) once the peer's ranks are
    /// open, bound, spawned and warm: what the scheduler node grants, places and schedules them by.
    Placed {
        /// The TCP address of the peer's host's Storage Server (`StorageLaunch::tcp`), at
        /// which its ranks' units are retained.
        endpoint: String,
        /// Per KV region by name, the segments the peer's ranks created, as `(segment, first
        /// unit, units)`: every rank of a region created the same.
        created: Vec<(String, Segments)>,
        /// Per region, device memory and part (the rank's index in its worker group), where a
        /// rank's part of the region's units lies (`Place`), which the scheduler node states for
        /// it (`PlaceRemote`).
        places: Vec<Place>,
        /// What the peer's ranks serve, per worker group they are ranks of.
        capacities: Vec<(GroupId, Capacity)>,
    },
    /// Responds to a job of a worker group: a batch, a completion mapped,
    /// requests stamped.
    Result {
        /// A batch's output; empty for every other job.
        result: BatchOutput,
        /// The requests the job returns for the buffer pool's submission
        /// queue, as records (`storage::runtime::Request::encode`) whose
        /// numbers are not read: a stamp's requests, each stamped; the `Finish`
        /// of each copy a batch ran.
        requests: Vec<Vec<u8>>,
        /// The last numbered job of the group every rank of the responding
        /// process has ended, with every earlier one ended.
        ended: u64,
    },
    /// Phase-1 prepare completion for a coordinated [`MainProcessRequest::Submit`] (sent under the
    /// same frame `id` before the terminal [`Self::Result`] or [`Self::Error`]).
    BatchPrepared {
        /// `true` once every participating local rank on the peer completed pre-collective
        /// preparation; `false` as soon as any local rank failed preparation.
        ok: bool,
        /// Failure diagnostic when `ok == false`.
        reason: Option<String>,
    },
    /// Responds to a data plane's operation ([`MainProcessRequest::Data`]).
    Operated {
        /// The operation's typed reply.
        reply: OperatedReply,
    },
    /// Unsolicited Storage Server `Event::Reclaim { gpu, bytes }` relayed from a peer host's
    /// local head connection (`FromPeer::id == 0`).
    Reclaim { gpu: [u8; 16], bytes: u64 },
    /// Unsolicited Storage Server `Event::LiftReclaim { gpu }` relayed from a peer host's local
    /// head connection (`FromPeer::id == 0`).
    LiftReclaim { gpu: [u8; 16] },
    /// Unsolicited Storage Server `Event::DescribeRelease` relayed from a peer host's local head
    /// connection (`FromPeer::id == 0`).
    DescribeRelease { gpu: [u8; 16], need: u64 },
    /// Unsolicited Storage Server `Event::Release` relayed from a peer host's local head
    /// connection (`FromPeer::id == 0`).
    Release {
        gpu: [u8; 16],
        command: u64,
        objects: Vec<u64>,
    },
    /// Unsolicited Storage Server `Event::Hand` relayed from a peer host's local head connection
    /// (`FromPeer::id == 0`).
    Hand {
        gpu: [u8; 16],
        command: u64,
        request: storage::protocol::RequestKey,
    },
    /// Unsolicited cold-capture admission notification relayed from a peer host participating in a
    /// multi-node group (`FromPeer::id == 0`) so the scheduler node coordinates
    /// [`MainProcessRequest::ColdReady`] and ordered [`MainProcessRequest::InstallCold`] by exact
    /// `(runner, bucket)` key.
    ColdAdmitted {
        group: GroupId,
        generation: u64,
        key: Key,
    },
    /// A sanitizer colocated with this peer's ranks, whose session the scheduler node takes no
    /// part in (another engine's on the peer's host), asks the scheduler node to enqueue sanitizer
    /// slot `token` across `groups` of this route (`FromPeer::id == 0`): only the scheduler node
    /// orders a job among every rank of a group. The scheduler node answers with
    /// [`MainProcessRequest::SanitizerSlotPrepared`]. `token` is the asking process's
    /// (`SanitizerSlotRegistry::next_token`), which no other process issues.
    SanitizerSlotWanted { groups: Vec<GroupId>, token: u64 },
    /// The asking sanitizer's decision on the slot it asked for with
    /// [`Self::SanitizerSlotWanted`] (`FromPeer::id == 0`): the scheduler node releases every
    /// participating worker into the slot (`proceed`) or aborts it.
    SanitizerSlotDecided {
        token: u64,
        proceed: bool,
        reason: Option<String>,
    },
    /// The peer asks the scheduler node for room `token` (`FromPeer::id == 0`): `needed`, the
    /// bytes each GPU of the peer (by UUID) must add beside what it holds, for storage the peer
    /// maps when it is not told beforehand (the private storage of the member it holds of the
    /// scheduler node's sanitizer). Only the scheduler node releases segments of the epoch's KV
    /// cache, on every host, so it makes that room and answers with
    /// [`MainProcessRequest::RoomAnswered`]. `token` is the asking process's own.
    RoomWanted {
        token: u64,
        needed: BTreeMap<[u8; 16], u64>,
    },
    /// Explicit Phase-1 staging acknowledgement for [`MainProcessRequest::StageCold`]: reports
    /// [`ColdInstallAck::Installed`] only when every serving rank of the group on this peer
    /// staged (or already held) the graph, and [`ColdInstallAck::Dropped`] otherwise.
    ColdInstalled { ack: ColdInstallAck },
    /// Explicit non-error cancellation response (preserving [`crate::worker::completion::Status::Cancelled`]
    /// across hosts so transient OOM retries and update cancellations are not misclassified as
    /// permanent capture failures).
    Cancelled { ended: u64 },
    /// Unsolicited orderly-close notification sent by [`crate::executor::upstream::Upstream::close`]
    /// immediately before closing its peer socket during orderly retirement (`StopEpoch` /
    /// `SIGTERM`), distinguishing planned peer teardown from an abrupt `SIGKILL` crash
    /// (`FromPeer::id == 0`).
    Closing,
    /// Phase-1 acknowledgement sent by [`crate::executor::upstream`] immediately upon receiving
    /// [`MainProcessRequest::Close`], confirming the peer stopped accepting new batches and
    /// initiated orderly worker retirement while keeping its socket open until Phase 2 finishes.
    CloseAck,
    /// Returns a structured worker failure.
    Error {
        /// Structured failure details.
        error: MainProcessResponseError,
        /// The start of each copy a failed batch had started (`crate::worker`, "Copies") and the
        /// `Moved` of each move it carried, as records (`storage::runtime::Request::encode`) whose
        /// numbers are not read; empty for any other failure.
        requests: Vec<Vec<u8>>,
        /// The last numbered job of the failed job's group every rank of the responding
        /// process has ended, with every earlier one ended; zero for a job of no group.
        ended: u64,
    },
}

impl MainProcessResponse {
    /// Returns this envelope's response-kind discriminator.
    pub(crate) const fn kind(&self) -> ResponseKind {
        match self {
            Self::Placed { .. } => ResponseKind::Placed,
            Self::Result { .. } => ResponseKind::Result,
            Self::BatchPrepared { .. } => ResponseKind::BatchPrepared,
            Self::Operated { .. } => ResponseKind::Operated,
            Self::Reclaim { .. } => ResponseKind::Reclaim,
            Self::LiftReclaim { .. } => ResponseKind::LiftReclaim,
            Self::DescribeRelease { .. } => ResponseKind::DescribeRelease,
            Self::Release { .. } => ResponseKind::Release,
            Self::Hand { .. } => ResponseKind::Hand,
            Self::ColdAdmitted { .. } => ResponseKind::ColdAdmitted,
            Self::SanitizerSlotWanted { .. } => ResponseKind::SanitizerSlotWanted,
            Self::SanitizerSlotDecided { .. } => ResponseKind::SanitizerSlotDecided,
            Self::RoomWanted { .. } => ResponseKind::RoomWanted,
            Self::ColdInstalled { .. } => ResponseKind::ColdInstalled,
            Self::Cancelled { .. } => ResponseKind::Cancelled,
            Self::Closing => ResponseKind::Closing,
            Self::CloseAck => ResponseKind::CloseAck,
            Self::Error { .. } => ResponseKind::Error,
        }
    }

    /// Constructs the response to a job of a worker group that returns
    /// `result` and `requests`, from a process whose ranks of the group have
    /// ended every numbered job up to `ended`.
    pub(crate) fn result(result: BatchOutput, requests: &[Request], ended: u64) -> Self {
        Self::Result {
            result,
            requests: records(requests),
            ended,
        }
    }

    /// Constructs the response to a request that failed for `message`, returning `finished`, the
    /// start of each copy a failed batch had started and the `Moved` of each move it carried, from
    /// a process whose ranks of the job's group have ended every numbered job up to `ended`.
    pub(crate) fn failed(message: String, finished: &[Request], ended: u64) -> Self {
        Self::failed_error(
            MainProcessResponseError::non_fatal(message),
            finished,
            ended,
        )
    }

    /// Constructs the response to a request that failed with structured `error`, preserving its
    /// `fatal` bit on the wire.
    pub(crate) fn failed_error(
        error: MainProcessResponseError,
        finished: &[Request],
        ended: u64,
    ) -> Self {
        Self::Error {
            error,
            requests: records(finished),
            ended,
        }
    }

    /// Constructs a classified response from a typed [`crate::error::Error`], preserving its
    /// protocol `code`, `fatal` flag, originating `rank`, prepare-abort marker, and stamped copy
    /// completions.
    pub(crate) fn from_error(error: &crate::error::Error, ended: u64) -> Self {
        Self::Error {
            error: MainProcessResponseError {
                message: error.to_string(),
                code: Some(error.code()),
                fatal: error.is_fatal(),
                quota: error.is_quota(),
                rank: error.source_rank(),
                aborted_before_execute: error.is_prepare_aborted(),
                peer_borrowed: error.is_peer_borrowed(),
                phase: None,
                route: None,
            },
            requests: records(error.finished()),
            ended,
        }
    }

    /// Constructs a classified response from a submission [`crate::error::Fault`], downcasting
    /// to [`crate::error::Error`] when present and failing closed otherwise.
    pub(crate) fn from_fault(fault: &crate::error::Fault, ended: u64) -> Self {
        if let Some(error) = fault.downcast_ref::<crate::error::Error>() {
            return Self::from_error(error, ended);
        }
        Self::Error {
            error: MainProcessResponseError {
                message: fault.to_string(),
                code: Some(ErrorCode::FatalWorkerFailure),
                fatal: true,
                quota: false,
                rank: None,
                aborted_before_execute: false,
                peer_borrowed: false,
                phase: None,
                route: None,
            },
            requests: Vec::new(),
            ended,
        }
    }
}

/// The records of `requests`, each under the number 0, which no reader of a
/// [`MainProcessRequest::Stamp`], a [`MainProcessResponse::Result`] or a
/// [`MainProcessResponse::Error`] reads.
fn records(requests: &[Request]) -> Vec<Vec<u8>> {
    requests
        .iter()
        .map(|request| {
            let mut record = Vec::new();
            request.encode(RequestId(0), &mut record);
            record
        })
        .collect()
}

/// The requests of `records`, as [`MainProcessRequest::Stamp`], [`MainProcessResponse::Result`]
/// and [`MainProcessResponse::Error`] carry them.
///
/// # Errors
///
/// A record that is not a request of this version of the buffer pool's
/// interface.
pub(crate) fn decode_requests(records: &[Vec<u8>]) -> storage::Result<Vec<Request>> {
    records
        .iter()
        .map(|record| {
            Request::decode(record)
                .map(|(_, request)| request)
                .map_err(|e| storage::Error::Protocol(e.to_string()))
        })
        .collect()
}

/// Where one rank's part of a region's units lies, as it states it (`Place`): the region, the
/// device memory, the part (the rank's index in its worker group), the runs of its fields and,
/// for its KV region, how it lays its part of a unit out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Place {
    pub(crate) region: String,
    pub(crate) memory: String,
    pub(crate) part: u32,
    pub(crate) runs: Vec<storage::protocol::UnitRun>,
    pub(crate) layout: Option<storage::protocol::UnitLayout>,
}

/// The first frame a main process sends a peer of its epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) struct PeerRegistration {
    /// The worker rank this main process serves within the epoch. The
    /// scheduler node's fan-out and an expert group's agreement address ranks
    /// by it.
    pub rank: u32,
    /// The deployment's engine number, which the daemon numbers each epoch
    /// with: a channel whose number differs belongs to another epoch and is
    /// refused.
    pub engine: u64,
    /// The build the peer runs (`proto::ENGINE_BUILD`).
    pub version: String,
}

impl PeerRegistration {
    /// Whether this registration belongs to `engine` and was built as this
    /// process was.
    pub(crate) fn accepted_by(&self, engine: u64) -> bool {
        self.engine == engine && self.version == proto::ENGINE_BUILD
    }
}

/// The response to a [`PeerRegistration`]: the accepting main process keeps the
/// connection under this rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) struct PeerAccepted {
    /// The rank the accepting side keeps the connection under.
    pub rank: u32,
}

/// Implements the workspace's connection codec for each message of the peer link using the
/// canonical named-field MessagePack encoding (`service::msgpack`).
macro_rules! peer_messages {
    ($($message:ty),* $(,)?) => {
        $(
            impl service::Message for $message {
                fn encode(&self) -> std::io::Result<Vec<u8>> {
                    service::msgpack::encode(self)
                }

                fn decode(payload: &[u8]) -> std::io::Result<Self> {
                    service::msgpack::decode(payload)
                }
            }
        )*
    };
}

peer_messages!(ToPeer, FromPeer, PeerRegistration, PeerAccepted);

#[cfg(test)]
mod registration_tests {
    use super::*;

    fn registration(engine: u64, version: &str) -> PeerRegistration {
        PeerRegistration {
            rank: 3,
            engine,
            version: version.to_owned(),
        }
    }

    #[test]
    fn a_registration_of_this_build_and_epoch_is_accepted() {
        assert!(registration(7, proto::ENGINE_BUILD).accepted_by(7));
    }

    #[test]
    fn another_epoch_or_another_build_is_refused() {
        assert!(!registration(8, proto::ENGINE_BUILD).accepted_by(7));
        assert!(!registration(7, "2.0.0+0").accepted_by(7));
    }

    #[test]
    fn a_registration_survives_the_peer_encoding() {
        let registration = registration(7, proto::ENGINE_BUILD);
        let encoded = service::msgpack::encode(&registration).expect("a registration encodes");
        let decoded: PeerRegistration = service::msgpack::decode(&encoded).expect("and decodes");
        assert_eq!(decoded, registration);
    }
}

#[cfg(test)]
mod link_tests {
    //! Round trips of the peer link's messages through their encoding, as the peer link carries them.

    use std::net::TcpListener;
    use std::time::Duration;

    use proto::request::RequestId;
    use service::{Connection, Message};

    use super::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, MainProcessResponseError,
        OperatedReply, Place, RankOperation, RankReports, ResponseKind, ToPeer, decode_requests,
    };
    use crate::batch::{self, Capacity, ErrorCode, TimingCounters};
    use crate::storage::client::ReclaimGpuInfo;
    use hlse_core::contexts::ContextDecl;

    /// Returns `message` as a receiver decodes it from the payload a sender encoded.
    fn round_trip<M: Message>(message: &M) -> M {
        M::decode(&message.encode().unwrap()).unwrap()
    }

    /// A token group's capacity: prefill and decode on eight slots, over a full-attention and a
    /// sliding-window cache group.
    fn group_capacity() -> Capacity {
        use std::collections::BTreeMap;

        use crate::batch::{Shape, StepMode};

        Capacity {
            functions: BTreeMap::from([("prefill".to_owned(), 8), ("decode".to_owned(), 8)]),
            slots: 8,
            kv_cache: Some(proto::config::KvCacheConfig::default()),
            cache_groups: vec![
                (ContextDecl::append(), 64),
                (ContextDecl::windowed(128), 64),
            ],
            seeds: vec![storage::Key([1; 32]), storage::Key([2; 32])],
            buckets: vec![
                Shape::decode(8, true),
                Shape::prefill(8, 512, StepMode::PREFILL_OUTPUT),
            ]
            .into(),
            max_model_len: 4096,
            bos_token_id: 1,
            eos_token_ids: vec![2, 3],
            token_history: 0,
            feature_bytes: 0,
            encoder_identity: String::new(),
            call_window: 2,
            ..Capacity::default()
        }
    }

    /// A decode batch of two requests on worker group 2, as the scheduler hands it to its worker.
    fn group_batch() -> batch::ScheduleOutput {
        batch::ScheduleOutput {
            id: batch::BatchId(7),
            group: storage::runtime::GroupId(2),
            function: std::borrow::Cow::Borrowed("decode"),
            kernels: 3,
            schedule: 3,
            revision: 0,
            copy_budget: 0,
            shape: batch::Shape::decode(2, false),
            requests: vec![RequestId(1), RequestId(2)],
            columns: batch::Columns {
                input_ids: vec![17, 23],
                slots: vec![1, 2],
                ..batch::Columns::default()
            },
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    /// A release and the give-up of a copy, each stamped by worker group 2.
    fn stamped() -> Vec<storage::runtime::Request> {
        use storage::runtime::{GroupId, OwnerId, Request};

        vec![
            Request::Release {
                owner: OwnerId(5),
                class: 1,
                at: 4,
                count: 2,
                after: vec![(GroupId(2), 9)],
            },
            Request::Finish {
                copy: storage::runtime::RequestId(31),
                ok: false,
                after: vec![(GroupId(2), 9)],
            },
        ]
    }

    /// A session of one device region with one segment, as the scheduler node opened it.
    fn session() -> (storage::runtime::Open, storage::runtime::Opened) {
        use storage::runtime::{Medium, Open, Opened, Region, VERSIONS};

        let segment = storage::Segment {
            epoch: 1,
            ordinal: 0,
        };
        let open = Open {
            oldest: VERSIONS.newest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![Region {
                name: "kv 0 0011".to_owned(),
                tier: Medium::Device,
                space: "kv 0 0011".to_owned(),
                unit_bytes: 256,
                part_bytes: 128,
                reserved: 1,
                units: 0,
                limit: 129,
                segments: vec![(segment, 0, 129)],
                memory: String::new(),
            }],
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: vec![Vec::new()],
        };
        let opened = Opened {
            regions: vec![(0, 128)],
            segments: vec![vec![(segment, 0, 129)]],
            limits: vec![129],
            registers: vec![storage::runtime::Registers { completed: vec![0] }],
            session: 0,
            version: None,
            transports: Vec::new(),
        };
        (open, opened)
    }

    /// Every operation of the data plane a peer runs.
    fn operations() -> Vec<DataOperation> {
        use storage::runtime::GroupId;

        let groups = vec![GroupId(0), GroupId(2)];
        let order =
            std::collections::BTreeMap::from([("model.layers.0.mlp".to_owned(), vec![1, 0])]);
        vec![
            DataOperation::ReleaseSegments {
                groups: groups.clone(),
                region: 4,
                from: 3,
                bounded_mapped: Some(2),
            },
            DataOperation::CreateSegments {
                groups: groups.clone(),
                region: 4,
                to: Some(2),
            },
            DataOperation::CreateSegments {
                groups: groups.clone(),
                region: 5,
                to: None,
            },
            DataOperation::ImportSegments {
                groups: groups.clone(),
                region: 5,
                to: 4,
            },
            DataOperation::SegmentTables {
                groups: groups.clone(),
                region: 4,
            },
            DataOperation::Places {
                groups: Some(groups.clone()),
            },
            DataOperation::Places { groups: None },
            DataOperation::FittingSegments {
                groups: groups.clone(),
                region: 5,
            },
            DataOperation::DeviceRooms {
                groups: groups.clone(),
                region: 5,
            },
            DataOperation::DualPoolUnits {
                groups: groups.clone(),
                region: 5,
            },
            DataOperation::PremapDualBuffers {
                groups: groups.clone(),
                region: 5,
            },
            DataOperation::MapFreeSegments {
                groups: groups.clone(),
                region: 5,
                count: 2,
            },
            DataOperation::MigrateDualSegments {
                groups: groups.clone(),
                target_region: 6,
                count: 2,
            },
            DataOperation::DualLayout {
                groups: groups.clone(),
                region: 5,
            },
            DataOperation::ParkDualSegments {
                groups: groups.clone(),
                region: 6,
                count: 2,
            },
            DataOperation::UnparkDualSegments {
                groups: groups.clone(),
                region: 6,
                count: 2,
            },
            DataOperation::RehomeDualSegments {
                groups: groups.clone(),
                region: 6,
            },
            DataOperation::RelocateDualSegments {
                groups: groups.clone(),
                region: 6,
            },
            DataOperation::FinishRelocateDualSegments {
                groups: groups.clone(),
                region: 6,
            },
            DataOperation::SetDualRwDemand {
                groups,
                region: 6,
                demand_segments: 4096,
            },
            DataOperation::GrowStepPages {
                max_chunks: Some(2),
            },
            DataOperation::TrimPredecessorIdleTail {
                needed_by_gpu: [([7u8; 16], 195_035_136)].into_iter().collect(),
            },
            DataOperation::MapStepChunks {
                groups: vec![GroupId(0)],
                chunks: vec![0, 3],
            },
            DataOperation::StepChunkShortfalls {
                groups: vec![GroupId(0)],
                chunk: 1,
            },
            DataOperation::PreMapStepChunkIfRoom {
                groups: vec![GroupId(0)],
                chunk: 1,
            },
            DataOperation::ReleaseStepChunks {
                groups: vec![GroupId(1)],
                chunks: vec![2],
            },
            DataOperation::StepChunks {
                groups: vec![GroupId(0)],
            },
            DataOperation::Sleep,
            DataOperation::SuspendGraphs,
            DataOperation::RestoreGraphs,
            DataOperation::ReserveServing,
            DataOperation::SettleProcess,
            DataOperation::InstantiateGraphs,
            DataOperation::CommitExperts { order },
            DataOperation::ServingOrder,
            DataOperation::AddedWeights {
                builtins: proto::config::Package {
                    directory: "/srv/hlse/packages/builtins".to_owned(),
                    digest: "b".repeat(64),
                    kernels: proto::config::Kernels::new(),
                },
                package: None,
                built: Box::new((
                    crate::modules::Built {
                        wasm: vec![0, 97, 115, 109],
                        slice: Some("s".repeat(64)),
                    },
                    None,
                )),
            },
            DataOperation::AwaitRoom { generation: 3 },
            DataOperation::RoomMade { generation: 3 },
            DataOperation::ReclaimGpuInfo { gpu: [7; 16] },
            DataOperation::AttachHost {
                attachments: Vec::new(),
                entries: vec![(0, "host kv 0 deadbeef".to_owned(), 4096, 3)],
                rollback_names: vec!["host kv 0 deadbeef".to_owned()],
            },
            DataOperation::DetachHost {
                names: vec!["host kv 0 deadbeef".to_owned()],
            },
            DataOperation::ReportReclaimed {
                gpu: [7; 16],
                exhausted: false,
            },
            DataOperation::ReportReclaimFailed {
                gpu: [7; 16],
                reason: "the scheduler stopped".to_owned(),
            },
            DataOperation::ReportReleasePlan {
                gpu: [7; 16],
                steps: vec![storage::protocol::ReleaseStep {
                    object: (1 << 32) | 5,
                    bytes: 1 << 28,
                    chain: Some(1),
                    holders: vec![storage::protocol::Holder {
                        request: storage::protocol::RequestKey {
                            origin: 3,
                            request: 9,
                        },
                        import: false,
                    }],
                }],
                complete: false,
                lends: vec![storage::protocol::RequestKey {
                    origin: 3,
                    request: 11,
                }],
            },
            DataOperation::ReportCommandDone {
                gpu: [7; 16],
                command: 4,
            },
            DataOperation::Rank(RankOperation::LoadAdapter {
                slot: 1,
                path: "/adapters/a".into(),
            }),
        ]
    }

    /// One fixture per kind of request, and a data frame of every operation.
    fn request_fixtures() -> Vec<MainProcessRequest> {
        use storage::runtime::{Completion, GroupId, OwnerId, Request};

        let grow = Request::Grow {
            group: GroupId(2),
            stamp: 7,
            items: vec![(OwnerId(5), vec![(1, 5)])],
        };
        let page = storage::runtime::Page {
            arena: 0,
            offset: 70 << 12,
            bytes: 4096,
        };
        let place = Completion::Place {
            owner: OwnerId(5),
            through: 5,
            blocks: vec![(1, 4, vec![page])],
        };
        let moved = Completion::Move {
            id: 3,
            page,
            to: storage::runtime::Location::Page(storage::runtime::Page {
                offset: 90 << 12,
                ..page
            }),
            after: vec![(GroupId(2), 9)],
        };
        let (open, opened) = session();
        let mut fixtures = vec![
            MainProcessRequest::session(&open, &opened),
            MainProcessRequest::submit(12, false, group_batch()),
            MainProcessRequest::submit(13, true, group_batch()),
            MainProcessRequest::submit_coordinated(14, false, true, group_batch()),
            MainProcessRequest::release_batch(GroupId(2), 14, true, None),
            MainProcessRequest::release_batch(
                GroupId(2),
                15,
                false,
                Some("rank 0 failed prepare".into()),
            ),
            MainProcessRequest::sanitizer_slot(vec![GroupId(0), GroupId(2)], 42),
            MainProcessRequest::release_sanitizer_slot(42, true, None),
            MainProcessRequest::release_sanitizer_slot(
                43,
                false,
                Some("sanitizer slot cancelled".into()),
            ),
            MainProcessRequest::map(
                GroupId(2),
                &[
                    crate::scheduler::Mapping {
                        slot: 3,
                        id: storage::runtime::RequestId(30),
                        request: Some(grow.clone()),
                        completion: place.clone(),
                    },
                    crate::scheduler::Mapping {
                        slot: u32::MAX,
                        id: storage::runtime::RequestId(0),
                        request: None,
                        completion: moved.clone(),
                    },
                ],
            ),
            MainProcessRequest::stamp(GroupId(2), &stamped()),
            MainProcessRequest::Switch { generation: 2 },
            MainProcessRequest::Commit { generation: 2 },
            MainProcessRequest::Rollback { generation: 2 },
            MainProcessRequest::StageColdInstall { group: GroupId(2) },
            MainProcessRequest::ColdReady {
                group: GroupId(2),
                generation: 2,
                key: (0, crate::runner::buckets::Bucket::decode(8, true)),
            },
            MainProcessRequest::StageCold {
                group: GroupId(2),
                generation: 2,
                key: (0, crate::runner::buckets::Bucket::decode(8, true)),
            },
            MainProcessRequest::InstallCold {
                group: GroupId(2),
                generation: 2,
                key: (0, crate::runner::buckets::Bucket::decode(8, true)),
                action: super::ColdInstallAction::Activate,
            },
            MainProcessRequest::InstallCold {
                group: GroupId(2),
                generation: 2,
                key: (0, crate::runner::buckets::Bucket::decode(8, true)),
                action: super::ColdInstallAction::Discard { permanent: false },
            },
            MainProcessRequest::cancel_start("scheduler node rank load failed"),
            MainProcessRequest::cancel_prepare(2, "scheduler node prepare failed"),
            MainProcessRequest::room_answered(3, Ok(())),
            MainProcessRequest::room_answered(4, Err("device 07 still lacks 2097152 bytes".into())),
            MainProcessRequest::close(),
        ];
        fixtures.extend(operations().into_iter().map(MainProcessRequest::data));
        fixtures
    }

    fn response_fixtures() -> Vec<MainProcessResponse> {
        let (open, opened) = session();
        let runs = vec![storage::protocol::UnitRun {
            field: "prefix_cache.key.values/0".to_owned(),
            key: storage::Key([3; 32]),
            location: storage::Location::Device { gpu: [5; 16] },
            first: 0,
            count: 129,
            offset: 4096,
            bytes: 64,
        }];
        vec![
            MainProcessResponse::Placed {
                endpoint: "10.0.0.3:7000".to_owned(),
                created: vec![(open.regions[0].name.clone(), opened.segments[0].clone())],
                places: vec![Place {
                    region: open.regions[0].name.clone(),
                    memory: "a/0,b/0".to_owned(),
                    part: 1,
                    runs,
                    layout: None,
                }],
                capacities: vec![(storage::runtime::GroupId(2), group_capacity())],
            },
            MainProcessResponse::Result {
                result: batch::BatchOutput {
                    timing: TimingCounters {
                        queued_us: 3,
                        device_us: 40,
                        gpu_exec_us: 20,
                        copy_us: 0,
                        host_us: 2,
                    },
                    ..batch::BatchOutput::default()
                },
                requests: Vec::new(),
                ended: 12,
            },
            MainProcessResponse::result(batch::BatchOutput::default(), &stamped(), 14),
            MainProcessResponse::BatchPrepared {
                ok: true,
                reason: None,
            },
            MainProcessResponse::BatchPrepared {
                ok: false,
                reason: Some("page table missing entry".into()),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::Devices(vec![3]),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::StepReleased {
                    devices: vec![0, 1],
                    bytes: 1 << 30,
                },
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::Unit,
            },
            // The mapped chunks of a group form any set, not only a leading run.
            MainProcessResponse::Operated {
                reply: OperatedReply::StepChunks(crate::storage::pool::StepChunks {
                    slots_per_chunk: 8,
                    total: 6,
                    mapped: std::collections::BTreeSet::from([1, 4]),
                }),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::Bool(true),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::Room(std::collections::BTreeMap::from([([7; 16], 4 << 20)])),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::ReclaimGpuInfo(ReclaimGpuInfo {
                    host_link_bytes_per_second: Some(50_000_000_000),
                    shared_cache_segments: std::collections::BTreeSet::from([storage::Segment {
                        epoch: 1,
                        ordinal: 2,
                    }]),
                    has_other_epoch: true,
                }),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::DualLayout(Some(crate::storage::pool::info::DualLayout {
                    peer_region: 0,
                    mapped: 4,
                    peer_mapped: 2,
                    peer_borrowed: 1,
                    peer_borrowed_floor: 1,
                    peer_borrowed_slots: vec![1],
                    peer_relocation_aliases: Vec::new(),
                    parked_owned: 0,
                    peer_parked_owned: 0,
                    borrowed_tail: 0,
                    owned: 5,
                    seg_units: 16,
                })),
            },
            MainProcessResponse::Operated {
                reply: OperatedReply::Rank(RankReports::None),
            },
            MainProcessResponse::Reclaim {
                gpu: [7; 16],
                bytes: 1 << 30,
            },
            MainProcessResponse::LiftReclaim { gpu: [7; 16] },
            MainProcessResponse::DescribeRelease {
                gpu: [7; 16],
                need: 1 << 30,
            },
            MainProcessResponse::Release {
                gpu: [7; 16],
                command: 2,
                objects: vec![(1 << 32) | 5],
            },
            MainProcessResponse::Hand {
                gpu: [7; 16],
                command: 3,
                request: storage::protocol::RequestKey {
                    origin: 3,
                    request: 9,
                },
            },
            MainProcessResponse::RoomWanted {
                token: 3,
                needed: std::collections::BTreeMap::from([([7; 16], 4 << 20)]),
            },
            MainProcessResponse::ColdAdmitted {
                group: storage::runtime::GroupId(2),
                generation: 2,
                key: (0, crate::runner::buckets::Bucket::decode(8, true)),
            },
            MainProcessResponse::ColdInstalled {
                ack: super::ColdInstallAck::Installed,
            },
            MainProcessResponse::ColdInstalled {
                ack: super::ColdInstallAck::Dropped,
            },
            MainProcessResponse::Cancelled { ended: 0 },
            MainProcessResponse::Closing,
            MainProcessResponse::CloseAck,
            MainProcessResponse::Error {
                error: MainProcessResponseError {
                    message: "device fault on decode".into(),
                    code: Some(ErrorCode::ComputeError),
                    fatal: false,
                    quota: false,
                    rank: Some(2),
                    aborted_before_execute: false,
                    peer_borrowed: false,
                    phase: Some("execute".into()),
                    route: Some("und.decode".into()),
                },
                requests: Vec::new(),
                ended: 0,
            },
            MainProcessResponse::failed_error(
                MainProcessResponseError::quota("GPU room temporarily held by reclaim"),
                &[],
                0,
            ),
            MainProcessResponse::failed_error(
                MainProcessResponseError::peer_borrowed("the peer subregion maps the tail"),
                &[],
                0,
            ),
            MainProcessResponse::failed("a device fault".into(), &stamped()[1..], 9),
        ]
    }

    /// `request` as the peer reads it from the frame the scheduler node sent it in as `id`.
    fn request_round_trip(id: u64, request: MainProcessRequest) -> MainProcessRequest {
        let frame = round_trip(&ToPeer { id, request });
        assert_eq!(frame.id, id);
        frame.request
    }

    /// `response` as the scheduler node reads it from the frame a peer responded to request `id` with.
    fn response_round_trip(id: u64, response: MainProcessResponse) -> MainProcessResponse {
        let frame = round_trip(&FromPeer { id, response });
        assert_eq!(frame.id, id);
        frame.response
    }

    #[test]
    fn every_request_kind_round_trips_through_ipc() {
        for (id, request) in (1..).zip(request_fixtures()) {
            assert_eq!(request_round_trip(id, request.clone()), request);
        }
    }

    #[test]
    fn every_response_kind_round_trips_through_ipc() {
        let fixtures = response_fixtures();
        for kind in [
            ResponseKind::Placed,
            ResponseKind::Result,
            ResponseKind::BatchPrepared,
            ResponseKind::Operated,
            ResponseKind::Reclaim,
            ResponseKind::LiftReclaim,
            ResponseKind::DescribeRelease,
            ResponseKind::Release,
            ResponseKind::Hand,
            ResponseKind::RoomWanted,
            ResponseKind::ColdAdmitted,
            ResponseKind::ColdInstalled,
            ResponseKind::Cancelled,
            ResponseKind::Closing,
            ResponseKind::CloseAck,
            ResponseKind::Error,
        ] {
            assert!(
                fixtures.iter().any(|response| response.kind() == kind),
                "no fixture covers response kind {kind:?}"
            );
        }
        for (id, response) in (1..).zip(fixtures) {
            assert_eq!(
                response_round_trip(id, response.clone()),
                response,
                "round trip for {:?}",
                response.kind()
            );
        }
    }

    #[test]
    fn the_buffer_pool_s_requests_read_back_from_the_frames_that_carry_them() {
        let MainProcessRequest::Stamp { requests, .. } = request_round_trip(
            1,
            MainProcessRequest::stamp(storage::runtime::GroupId(2), &stamped()),
        ) else {
            panic!("a stamp frame reads back as a stamp frame");
        };
        assert_eq!(decode_requests(&requests).unwrap(), stamped());

        let response = response_round_trip(
            2,
            MainProcessResponse::result(batch::BatchOutput::default(), &stamped(), 14),
        );
        let MainProcessResponse::Result {
            requests, ended, ..
        } = response
        else {
            panic!("a result frame reads back as a result frame");
        };
        assert_eq!(decode_requests(&requests).unwrap(), stamped());
        assert_eq!(ended, 14);

        // A failure returns the `Finish` of the copies its batch started, readable as requests.
        let response = response_round_trip(
            3,
            MainProcessResponse::failed("a device fault".into(), &stamped()[1..], 9),
        );
        let MainProcessResponse::Error {
            requests, ended, ..
        } = response
        else {
            panic!("an error frame reads back as an error frame");
        };
        assert_eq!(decode_requests(&requests).unwrap(), &stamped()[1..]);
        assert_eq!(ended, 9);

        // A record that is not a request of the buffer pool's interface is an error to its reader.
        assert!(decode_requests(&[vec![0; 4]]).is_err());
    }

    #[test]
    fn a_message_decodes_only_as_the_message_it_is() {
        let request = ToPeer {
            id: 1,
            request: MainProcessRequest::close(),
        }
        .encode()
        .unwrap();
        let refused = FromPeer::decode(&request).unwrap_err();
        assert_eq!(refused.kind(), std::io::ErrorKind::InvalidData);

        // A message cut short, as a frame of another build may be, is refused: the frame's length
        // field counts the shortened message, so the connection receives it whole and its decoding
        // fails.
        let mut cut = FromPeer {
            id: 1,
            response: MainProcessResponse::result(batch::BatchOutput::default(), &[], 0),
        }
        .encode()
        .unwrap();
        cut.pop();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut connection =
            Connection::connect(&service::Endpoint::tcp(listener.local_addr().unwrap())).unwrap();
        let (peer, _) = listener.accept().unwrap();
        for mut segment in service::frame::segments(&cut, Vec::new()).unwrap() {
            while !segment.sent() {
                segment.send(std::os::fd::AsFd::as_fd(&peer)).unwrap();
            }
        }

        let received = connection.recv::<FromPeer>(Duration::from_secs(5));
        assert!(
            received
                .as_ref()
                .is_err_and(|error| error.kind() == std::io::ErrorKind::InvalidData),
            "{received:?}"
        );
    }
}
