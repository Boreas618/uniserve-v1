//! The messages a Storage Server and its clients exchange.
//!
//! A connection opens with the client's [`Hello`], which states the protocol
//! version and the client's [`Role`], and the server's [`Welcome`]. A
//! connection from another host (a head's or a peer's, over the server's TCP
//! endpoint) proves between the two that it holds its deployment's peer
//! secret ([`PeerSecret`]): the server answers its hello with a fresh
//! challenge ([`ServerMessage::Challenge`]), the client sends the proof of
//! its hello and the challenge under the secret ([`ClientMessage::Proof`],
//! [`Hello::proof`]), and only a right proof is welcomed; until then the
//! connection has no role, and every request it sends is refused. Every
//! later client message is a [`Request`] with an identity of the client's
//! choosing; the server responds to requests in order on their connection,
//! each with one [`Response`] that repeats the identity, and sends
//! asynchronous completions as [`Event`]s on the same connection. A request
//! the server refuses is responded with [`Response::Error`], the protocol's
//! one error: an [`ErrorKind`] and a message.
//!
//! The protocol is versioned ([`VERSIONS`]): a build speaks a window of
//! versions, from its oldest to its newest (`service::Versions`). The client
//! states its window at `Hello`, and the server serves it in the newest
//! version both speak, which its `Welcome` states ([`Welcome::Accepted`] for
//! the hello's oldest, [`Welcome::Agreed`] for a later one); a client whose
//! window shares no version with the server's is refused with
//! [`Refusal::Version`], which names both windows, before it sends a request.
//! Every refusal of a `Hello` is typed ([`Refusal`]). The `Hello` and the
//! `Welcome` change only by additions, so that a peer of any version reads
//! its refusal: a hello that states no newest version speaks its oldest
//! alone, as a peer of one version does.
//!
//! The versions of a window are one schema: a version changes the messages only by additions (a
//! field with a default, a variant, a value), so one set of types reads every version of the
//! window, and a sender uses what a version added only on a connection whose agreed version has it.
//! A change that is not an addition keeps the previous version's handling beside its own, selected
//! by the connection's agreed version ([`Client::version`](crate::client::Client::version), the
//! server's record of each client), until the window's oldest version passes it.
//!
//! The encoding is MessagePack with named fields; a field a version adds
//! has a default, so a peer reads a message of a version before it.
//!
//! The server stores bytes with DLPack metadata and never interprets them:
//! clients compute every [`Key`] and define what the bytes mean. The
//! protocol holds six objects, and each request acts on one of them.
//!
//! **Claim.** A daemon's hold on a deployment's storage on its host
//! ([`Claim`], [`Request::Claim`]). The claiming connection is the
//! deployment's head; the claim lasts while it is connected, and its token
//! is what the deployment's workers state in their [`Role`]. Storage belongs
//! to epochs: an epoch is the set of processes that executes one
//! configuration of a deployment, and a deployment runs several at once: each
//! replica serves the epoch that last moved it, and an update adds its target
//! beside them. Each claim is made by one [`Claimant`] of its epoch (an
//! engine of the epoch, or the head on the epoch's behalf) and names the
//! scopes that claimant places on the host and the epochs it retires: the
//! server retains an epoch's storage of every scope some claimant of the
//! epoch names, so one claimant's claim never ends another's retention. What
//! an epoch publishes stays private to it until the head publishes the epoch
//! ([`Request::Publish`]). The head also
//! keeps a previous epoch as its weights alone ([`Request::KeepWeights`]) and
//! moves them to host storage and back ([`Request::Offload`],
//! [`Request::Restore`]).
//!
//! **Scope.** Who may map or adopt storage ([`Scope`]): one rank of one
//! worker group of one deployment. Each tensor is retained by the
//! `(scope, epoch)` pairs that use it ([`Retainer`]): a worker's requests
//! retain and release under its own epoch alone, so an epoch that starts
//! beside another neither takes nor releases the other's storage.
//!
//! **Tensor.** Shared retained storage with a key
//! ([`TensorRecord`] with [`Sharing::Shared`] over a [`StorageRecord`]):
//! weights, shared by every process that maps them. Its storage is created by the server
//! ([`Request::Allocate`]), written by the worker that asked for it and published with
//! [`Request::Put`]; mapped with [`Request::Get`] ([`Mode::Read`]), kept with
//! [`Request::Retain`].
//!
//! **Storage.** Private storage with one writer
//! ([`TensorRecord`] with [`Sharing::Private`]): cache segments, buffer
//! pools, latent buffers. Its creator writes it; a successor of the same
//! scope adopts it ([`Request::Get`] with [`Mode::Write`], once the previous
//! writer is out) or maps it in standby and is promoted
//! ([`Mode::Standby`], [`Request::Promote`]); a writer gives it up with
//! [`Request::Release`].
//!
//! **Quota.** A GPU's limit for the deployment and the reservations against
//! it ([`Quota`]): the limit is `⌊total × fraction⌋` of the whole GPU for the
//! fraction the deployment's workers configure (`mem_fraction_static`). The
//! server reserves what it derives from the device storage it retains (the
//! weights, each KV cache segment, the other exclusive storages), each
//! allocation once whatever number of epochs map it; the processes reserve
//! what they hold themselves ([`Request::Quota`]): a worker's graph pool,
//! process storage and staging, and the Transfer Server's staging and its
//! CUDA context while it holds one on the GPU. The server refuses a
//! reservation or a new device storage that would take a GPU's usage past
//! its limit, so the two epochs of a deployment and the host's Transfer
//! Server stay within one quota on a GPU they share ([`Request::Usage`]).
//!
//! **Task.** A copy of [`Span`]s between [`Region`]s, run by the Transfer
//! Server ([`Role::Transfer`]); the server copies no byte itself. A client
//! submits a task with a [`Priority`] ([`Request::Submit`]), the server
//! resolves each region to one of its allocations and forwards the task, and
//! relays the Transfer Server's progress and the task's end to the client as
//! events ([`Event::TaskProgress`], [`Event::TaskEnded`]). The submitter
//! keeps a task's sources unchanged and its destinations unread until the
//! task ends; the Transfer Server reports the end only after it saw every
//! copy complete on the host. Tasks take their turns by priority on each
//! [`Link`], within the link's byte budget, which a head halves and restores
//! ([`Request::Throttle`]).
//!
//! **Session.** An engine's session with the buffer pool of its
//! deployment on the host (`crate::runtime`): the engine's main process, a
//! [`Role::Head`] of its epoch that states its launch generation and the
//! claim its daemon launched it under, opens it with [`Request::Open`] and
//! gets one queue pair per scheduler, on which every request of the buffer
//! pool travels in shared memory; the session is bound to that connection,
//! which ends it with [`Request::Close`] once its workers have stopped, and
//! the server closes it when the engine's processes are gone. An epoch has a session
//! per engine of it on the host: the serving engine's and its standby's,
//! or a lost engine's and its relaunch's. Each rank states where its part of a device region's
//! units lies ([`Request::Place`]), or the head states it for a rank of
//! another host ([`Request::PlaceRemote`]), and each rank takes its part of
//! a host region, which the server creates ([`Request::HostPart`]). The
//! head grants a device region's memory space the segments its ranks
//! created, a run of consecutive ones per request ([`Request::Grant`]), and
//! withdraws one before they release it ([`Request::Withdraw`]). A rank of another host has its part of a host
//! region on its own host, so a put or a prefetch of the session's that
//! touches it runs on that host: its Transfer Server copies into the part
//! ([`Request::Submit`]) and its connector moves the part's pages
//! ([`Request::Pages`]), each asked by this server as a head of the
//! deployment.
//!
//! **Program.** The deployment's KV program, a wasm32 module of its policy
//! package that decides the path of a handoff (`hlse::kv`). Its head sets it
//! on every Storage Server of the deployment ([`Request::Program`]), and what the
//! program logged and how its outputs were refused is drained by the head
//! ([`Request::ProgramRecords`]).
//!
//! A span's source may lie on another host ([`Region::Remote`]): the
//! destination host's Transfer Server READs it through NIXL or Mooncake. It
//! asks the other host's server, over that server's TCP endpoint as a
//! [`Role::Peer`], to expose the regions ([`Request::Expose`]); that server
//! has its own Transfer Server place the ranges in the peer's staging
//! ([`Event::Register`], [`Request::Registered`]) and responds with the
//! agent's metadata and each range's place there ([`Response::Exposed`]). The
//! exposure names the byte ranges the peer's task reads: the server checks
//! each against its region. The peer's operations reach the peer's staging
//! alone, never the ranges themselves: bounce buffers in the storage of each
//! range's end, made and registered once for the peer's connection, which a
//! READ's ranges are copied into before the response. It lasts until the
//! peer's Transfer Server ends it, once its task ended ([`Request::Unexpose`]),
//! or its connection closes, or the server revokes it: the source's Transfer
//! Server then lets its places go ([`Event::Deregister`]) and reports so
//! ([`Request::Deregistered`]). A peer's staging is deregistered when its
//! connection ends ([`Event::PeerEnded`]).
//!
//! **Lend.** A handoff's blocks, which a prefill replica's owner lends
//! (`runtime::Request::Lend`) and a decode replica's owner imports
//! (`runtime::Request::Import`). A decode replica on another host has its
//! Storage Server borrow the lend from the lender's ([`Request::Borrow`]),
//! or subscribe to streaming follow of a running lender's committed blocks
//! under a single borrow ([`Request::Follow`], [`Event::FollowBatch`],
//! [`Event::FollowEnded`]), learning the blocks and where the lender's ranks
//! hold them, and return the borrow once the import or follow ended
//! ([`Request::Return`]).
//!
//! A borrow lasts while its connection does. Once that connection closes,
//! the lender's server does not take the close as the end of the reads its
//! peer's Transfer Server may still run over connections and registrations
//! of its own: it revokes every exposure and stops every task of its own
//! that touches the lent blocks, and frees them only once its Transfer
//! Server reported each revocation and task end.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::runtime::{Open, Opened};

/// The versions of the protocol this build's clients and its storage server
/// speak. Each process that talks to the server agrees on its version at its
/// own `Hello`, independently of the other interfaces it speaks; the image a
/// state-holding process executes next goes on with every connection only when
/// it speaks each connection's agreed version.
///
/// In every version of the supported window (`59..=64`), the server runs as a thread of the
/// state-holding process, authenticates peers with [`ServerMessage::Challenge`]/[`ClientMessage::Proof`],
/// uses receiver-initiated READs over exposed ranges, tracks quotas at observed allocation sizes,
/// delegates optional same-PID local copies via [`Request::SetLocalCopy`], and supports streaming
/// cross-host KV follow, batched allocations, segment queries, and unretain.
///
/// In version 59 an engine head reports a reclaim pass that failed ([`Request::ReclaimFailed`])
/// apart from one that found nothing to reclaim ([`Request::Reclaimed`]).
/// Version 59 also adds explicit peer stop-evidence verification
/// ([`Request::ConfirmStopped`], [`Response::TaskStopped`]), optional 128-bit submission tokens on
/// [`Request::Submit`] and [`Request::Pages`] for end-to-end fencing across mid-submit disconnects,
/// and optional [`PeerReader`] identities on [`Request::Expose`] and [`Request::Unexpose`] so
/// revoked fabric exposures settle across peer reconnects and Transfer Server restarts.
/// In version 60 a head gives up the targets of an update that rolls back ([`Request::GiveUp`]).
/// In version 61 a head's connection takes the deployment's claim over from the connection that
/// holds it ([`Request::TakeClaim`]), so that the daemon's claim speaks the newest version both
/// images speak once either of them changed image.
/// In version 62 ([`TAIL_PAGES`]) a head's segment query may name the pages of a device arena's
/// tail ([`Request::Segments`] with [`TailPages`]), which the server resolves to the cached blocks
/// they hold ([`Response::Cached`]). A connection of version 62 is one a server that ignores the
/// tail of a segment query does not speak, so such a server refuses to succeed one that serves it
/// (`storage_server::server::succession`) instead of answering its reclaim with the whole segment
/// table; no request of an older version is answered differently.
/// In version 63 ([`HOST_RESERVATIONS`]) a head reserves the exact units the stores of one reclaim
/// take in a switch host region ([`Request::ReserveHost`], [`Request::EndReservation`]), which
/// alone grows the region on the head's host, and its own attachment of the region binds its
/// classes and parts and grows nothing ([`Request::AttachHost`]); the stores name their
/// reservation on the session's queue pairs (buffer-pool runtime interface 23,
/// `runtime::Request::Store::reservation`). A head of an older version attaches as before.
/// In version 64 ([`UNNAMED_HOST_REGIONS`]) the host storage a server reports
/// ([`HostStorage::unnamed`](crate::HostStorage::unnamed)) states the bytes the host
/// regions no session names return as they retire for new host storage, which its room counts; a
/// server states them only on a connection of version 64, so a peer of an older version reads the
/// report as it always did.
/// In version 65 ([`FOLLOW_BATCH_RANKS`]) a lender's [`Event::FollowBatch`] carries refreshed
/// [`LentRank`] layouts whenever the lender's placed unit runs changed since
/// [`Response::Following`] or the previous batch (for example when a dual arena grows or remaps
/// segments mid-prefill), omitted when empty; a server sends `ranks` only on a connection of
/// version 65 or later, so a peer of an older version reads the batch as before.
///
/// In version 66 ([`RELEASE_PLANS`]) the server answers a demand of a deployment's epoch for
/// device memory that a leaving epoch of the deployment holds with one of three answers, never by
/// waiting to see what a reclaim pass frees: it asks the leaving epoch's head for a release plan
/// of the GPU ([`Event::DescribeRelease`], [`Request::ReleasePlan`]); it grants the demand from
/// the free quota and the plan's objects that release now, which it commands the head to release
/// ([`Event::Release`]); it commands the head to hand a named request over first
/// ([`Event::Hand`]); or it refuses the demand with the exact shortfall ([`Response::Refused`]).
/// The head reports each command done ([`Request::CommandDone`]). A head that agreed on an
/// earlier version keeps the reclaim coordination of version 51 while resident services roll
/// over to builds of this version.
///
/// In version 67 ([`LOCAL_COPY_BACKGROUND`]) [`Event::LocalCopy`] carries an optional
/// `background` flag so same-PID warming/streaming pre-copy batches (`Priority::Warming`) delegate
/// directly to the engine's in-process background `CopyEngine` lane (`CopyPriority::Background`,
/// yielding beneath active decode steps) without forcing out-of-process Transfer Server VMM
/// imports; connections before version 67 keep warming follow batches on the Transfer Server.
///
/// In version 68 ([`FABRIC_IMPORT_CACHE`]) a peer Transfer Server may subscribe to lifecycle-bound
/// NVLink fabric handle invalidations ([`Request::WatchFabric`], [`Response::WatchingFabric`])
/// and cache imported `PeerMapping`s across tasks for that lender until the lender frees the
/// backing device storage and pushes [`Event::EvictFabric`] (acknowledged with
/// [`Request::FabricEvicted`] once the importer has unmapped, released, and flushed its CUDA
/// driver references, gating the lender's storage-release response). Peers before version 68 never
/// subscribe and keep task-scoped imports.
pub const VERSIONS: service::Versions = service::Versions::new(59, FABRIC_IMPORT_CACHE);

/// The protocol version from which a head's segment query resolves the cached blocks in the pages
/// of a device arena's tail ([`TailPages`], [`Response::Cached`]).
pub const TAIL_PAGES: u32 = 62;

/// The protocol version from which a head reserves the units its reclaim's stores take in a
/// switch host region ([`Request::ReserveHost`]) and its own attachment of the region grows
/// nothing ([`Request::AttachHost`]).
pub const HOST_RESERVATIONS: u32 = 63;

/// The protocol version from which the host storage a server reports states the bytes the host
/// regions no session names return as they retire
/// ([`HostStorage::unnamed`](crate::HostStorage::unnamed)).
pub const UNNAMED_HOST_REGIONS: u32 = 64;

/// The protocol version from which [`Event::FollowBatch`] carries refreshed lender [`LentRank`]
/// layouts whenever the lender's placed unit runs changed while the follow stream is open.
pub const FOLLOW_BATCH_RANKS: u32 = 65;

/// The first version whose engine heads state release plans and whose servers answer a leaving
/// epoch's part in a demand from them ([`Event::DescribeRelease`]).
pub const RELEASE_PLANS: u32 = 66;

/// The first version whose [`Event::LocalCopy`] distinguishes low-priority warming/pre-copy
/// batches (`background: true`) from latency-critical handoff copies so same-PID streaming follow
/// batches execute in-process on the engine's background `CopyEngine` lane.
pub const LOCAL_COPY_BACKGROUND: u32 = 67;

/// The first version supporting lifecycle-bound cross-host NVLink fabric import caching
/// ([`Request::WatchFabric`], [`Response::WatchingFabric`], [`Event::EvictFabric`],
/// [`Request::FabricEvicted`]).
pub const FABRIC_IMPORT_CACHE: u32 = 68;

/// How long a server of another host may take to respond to a request it responds from what it holds
/// (a hello, a borrow or return of a lend, a task's submission, a connector's
/// pages): a host whose server does not respond within it is taken as unresponsive, so a transfer
/// there fails rather than holding its task. Connecting to the host is
/// bounded alike. A server of this host has no such bound: its end closes the connection.
pub const RESPONSE: Duration = Duration::from_secs(10);

/// How long a server of another host may take to respond to an exposure ([`Request::Expose`])
/// or its end ([`Request::Unexpose`]), which it responds once its Transfer Server placed the
/// ranges or copied them out of their places: the first exposure on an end makes and registers
/// the peer's staging there, and a range of a host region's part of tens of GiB is copied in
/// seconds; the bound lies far above both, so that only a host that stopped responding reaches
/// it.
pub const EXPOSURE: Duration = Duration::from_secs(120);

pub use crate::handshake::*;
pub use crate::quota::*;
pub use crate::records::*;
pub use crate::transfer::*;
pub use hlse_core::device_storage::{Holder, ReleaseStep, RequestKey};

/// Physical pages in the tail of a local device arena. Offsets name
/// page starts in bytes, including any page crossing the release bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailPages {
    pub arena: u32,
    pub groups: Vec<crate::runtime::GroupId>,
    pub offsets: Vec<u64>,
}

/// One evictable device block. The host copy is usable only if the
/// requesting group can read every part it would otherwise write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedBlock {
    pub group: crate::runtime::GroupId,
    pub class: u8,
    pub key: Key,
    pub hosted: bool,
    /// The byte offset, in the arena, of the page the block was resolved at (from the version that adds release plans, [`Request::ReleasePlan`]): the
    /// engine assigns each cached block to the tail segment holding its page when it states a
    /// release plan. Absent from an older server's answer, which states no offset.
    #[serde(default)]
    pub offset: u64,
}

/// Incremental resolver for [`TailPages`], allowing the Storage Server buffer-pool thread to
/// resolve large multi-segment tail scans across bounded `maintenance_slice` turns interleaved
/// with live ring serving (`Pools::turn`).
#[derive(Debug)]
pub struct TailPagesCursor {
    pages: TailPages,
    index: usize,
    seen: std::collections::HashSet<hlse_core::key::Key>,
    blocks: Vec<CachedBlock>,
}

impl TailPagesCursor {
    /// Advances at most `budget` offsets against `pool` for `client`, returning `true` once every
    /// requested offset has been resolved.
    pub fn step(
        &mut self,
        pool: &hlse_core::buffer_pool::BufferPool,
        client: hlse_core::buffer_pool::ClientId,
        budget: usize,
    ) -> bool {
        let end = self
            .index
            .saturating_add(budget)
            .min(self.pages.offsets.len());
        while self.index < end {
            let offset = self.pages.offsets[self.index];
            self.index += 1;
            for &group in &self.pages.groups {
                if let Some((key, class, hosted)) =
                    pool.cached_page(client, group, self.pages.arena, offset)
                {
                    if self.seen.insert(key) {
                        self.blocks.push(CachedBlock {
                            group,
                            key,
                            class,
                            hosted,
                            offset,
                        });
                    }
                    break;
                }
            }
        }
        self.index >= self.pages.offsets.len()
    }

    /// Returns the resolved blocks accumulated so far, consuming the cursor.
    pub fn finish(self) -> Vec<CachedBlock> {
        self.blocks
    }
}

impl TailPages {
    /// Begins incremental resolution of these tail pages.
    pub fn into_cursor(self) -> TailPagesCursor {
        TailPagesCursor {
            pages: self,
            index: 0,
            seen: std::collections::HashSet::new(),
            blocks: Vec::new(),
        }
    }

    /// Resolve each cached key once, preserving the first readable
    /// source group in the caller's tail-first page order.
    pub fn resolve(
        self,
        pool: &hlse_core::buffer_pool::BufferPool,
        client: hlse_core::buffer_pool::ClientId,
    ) -> Vec<CachedBlock> {
        let mut cursor = self.into_cursor();
        cursor.step(pool, client, usize::MAX);
        cursor.finish()
    }
}

/// A client's request. Head requests come from a [`Role::Head`] client and
/// worker requests from a [`Role::Worker`] client; `List` from any. The
/// connector's, the Transfer Server's and a peer's requests say which they
/// are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum Request {
    /// Make the caller the head of its deployment, keeping the claim it holds
    /// already, and state the scopes `claimant` places on the host for
    /// `epoch`, replacing those it stated before: the epoch's retention of a
    /// scope ends once no claimant of the epoch names it. Every epoch of
    /// `retire` ends on the host: its retention of every tensor ends, and a
    /// tensor no epoch retains is released. A retired epoch's KV cache
    /// segments that no storage backs then leave the buffer pool's segment
    /// tables ([`Request::Withdraw`]) once no session of the epoch is open, so
    /// a later session of their layout finds none of them ([`Response::Opened`]).
    /// Refused while a previous head of
    /// the deployment is connected. Every process of the deployment that
    /// belongs to no current worker is shot down.
    Claim {
        claimant: Claimant,
        scopes: Vec<Scope>,
        epoch: u64,
        retire: Vec<u64>,
    },
    /// End `epoch`'s retention of `scopes` on the host, whichever of its claimants named them:
    /// the scopes of the replicas an update moved to another epoch while `epoch` serves the
    /// deployment's other replicas. A tensor no epoch retains then is released.
    Unclaim { epoch: u64, scopes: Vec<Scope> },
    /// Publish all listed committed epochs together. Claimed epochs remain
    /// private until this request, including during preparation and trial.
    /// Every listed epoch must be claimed by the head's deployment.
    Publish { epochs: Vec<u64> },
    /// Give up the listed epochs of the head's deployment (version 60): the targets of an update
    /// that rolls back or is abandoned, which still run until their engines stop. A given-up
    /// epoch takes nothing back of what the epochs that serve need: every booking of released
    /// bytes to it ends at once, its unused bytes returning to the deployment's quota, and what
    /// it releases from then on is booked to the deployment's published epochs, beside which
    /// alone its own raises are admitted. Its storages stay its own until a claim retires it.
    /// Every listed epoch must be held by the head's deployment and not published.
    GiveUp { epochs: Vec<u64> },
    /// Take the deployment's claim over from the head connection that holds it (version 61), as
    /// the claim's holder stating its token (`claim`): the connection asking becomes the
    /// deployment's head at once, with the claim, its epochs and their storages unchanged. The
    /// connection that held the claim answers nothing more: the server ends it once every
    /// response and event it owes that connection was written, so its holder reads it to its
    /// end and loses nothing sent there. The daemon asks it of a connection it opens in the
    /// window of its own image, when the connection that holds the claim agreed on an older
    /// version: after the daemon or the Storage Server changed image. Refused when `claim` is
    /// not the deployment's claim, when no other connection of this process holds it, or when
    /// that connection has a request in flight.
    TakeClaim { claim: Claim },
    /// Release every tensor the caller's scope retains in the caller's epoch
    /// that `keys` does not list; the copies of listed keys at the locations
    /// `at` lists are retained (every copy when `at` is empty).
    Retain {
        #[serde(with = "compact_keys")]
        keys: Vec<Key>,
        at: Vec<Location>,
    },
    /// Release the caller's scope+epoch retention of `keys` (version 56), keeping every other
    /// tensor the scope retains in its epoch at `at` (every location when `at` is empty).
    /// Semantically equivalent to [`Request::Retain`] over the complement of `keys`, without
    /// serializing every retained key over the wire on each give-back. Responded with `Retained`.
    Unretain {
        #[serde(with = "compact_keys")]
        keys: Vec<Key>,
        at: Vec<Location>,
    },
    /// Epochs in the head's deployment retain their weights and the exact
    /// `cache_keys` holding completed rollback copies. Their retention of
    /// every other exclusive tensor ends. A tensor no other epoch retains
    /// is released, while segments mapped by the successor remain retained
    /// by that successor. What their processes reserved on the GPUs' quotas
    /// ends, whether a process ended in order or was stopped, and nothing is
    /// kept for a process of theirs until one of them reserves again (a
    /// rollback's relaunch). Call after the predecessor's processes exit.
    /// Responded with `Retained`.
    KeepWeights {
        epochs: Vec<u64>,
        #[serde(with = "compact_keys")]
        cache_keys: Vec<Key>,
    },
    /// From a head: epoch `epoch` of its deployment, whose processes exited,
    /// keeps its weights in host storage. Every device copy of read-only
    /// tensors that this epoch alone retains moves to host storage: the
    /// server creates host storage of
    /// each storage's size, admitted under the host rule as one (refused,
    /// moving nothing, when the host cannot hold it all), has its Transfer
    /// Server copy each storage there, and then the tensors' copies lie in
    /// host storage and the device storages are released: each GPU's quota
    /// leaves their storage to the other epoch. Responded with `Moved` once
    /// every copy ended; refused while no Transfer Server runs.
    Offload { epoch: u64 },
    /// From a head: epoch `epoch`'s weights that `Offload` moved to host
    /// storage return to the GPUs they came from, before its processes start
    /// again: its Transfer Server creates device storage of each storage's
    /// size on its GPU, admitted against the GPU's quota (refused, moving
    /// nothing, past the quota), and copies each storage there; then the
    /// tensors' copies lie on those GPUs again and the host copies are
    /// released. A key that already has a copy on the GPU keeps that copy,
    /// which the restored epoch then retains; a copy that an epoch held and
    /// not published put there is that epoch's alone, and the copy that would
    /// merge into it fails, refused, until that epoch is published or
    /// discarded. Responded with `Moved` once every copy ended.
    Restore { epoch: u64 },
    /// The copies of `keys` that exist at the locations `at` lists (at
    /// every location when `at` is empty), with their storages'
    /// descriptors, and the keys with no such copy.
    Get {
        #[serde(with = "compact_keys")]
        keys: Vec<Key>,
        mode: Mode,
        at: Vec<Location>,
    },
    /// Create storage of at least `bytes` at `location` for the caller to write tensors in and
    /// put ([`Request::Put`]): host storage is a memfd the server creates, device storage an
    /// allocation its Transfer Server creates ([`Event::Allocate`]). The deployment's quota of
    /// the location counts the storage at the size its creator observed, from the request on,
    /// and refuses it ([`ErrorKind::Quota`]) when that would take the quota's usage past its
    /// limit; the host refuses host storage it cannot hold ([`ErrorKind::Resource`]). `segment`
    /// names the KV cache segment the storage is part of, which the quota reserves as that
    /// segment ([`StorageTag::CacheSegment`]). Responded with [`Response::Allocated`], whose
    /// descriptor travels with it. The storage is the caller's until it puts a tensor in it, and
    /// is freed when the caller's connection closes before it does.
    Allocate {
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    },
    /// Version 53: create a non-empty batch of storages at `location` atomically in one
    /// round-trip, counted together against the deployment's quota and the GPU's calibrated room
    /// (refused whole if the combined size exceeds either, or if any observed size causes the
    /// batch to exceed either). Optional per-storage `segments` (empty or matching `sizes.len()`)
    /// tag KV cache segments as [`StorageTag::CacheSegment`] identically to [`Self::Allocate`].
    /// Responded with [`Response::AllocatedBatch`], whose descriptors travel in order with the
    /// response.
    AllocateBatch {
        location: Location,
        sizes: Vec<u64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        segments: Vec<Option<Segment>>,
    },
    /// Publish tensors whose bytes are written, in the storages `storages` names: storages the
    /// server created for the caller ([`Request::Allocate`]) that it has not put yet, which each
    /// [`TensorRecord::storage`] indexes, the tensor lying at its offset, its bytes long.
    /// Read-only tensors become readable; exclusive ones keep the caller as their writer, and
    /// lie alone in their storage. A key names what a tensor's bytes are, and its storage where
    /// they lie: a key has at most one copy at each location. A read-only tensor already
    /// retained under the same key at the same location holds the same bytes: the put adds the
    /// caller's scope to it and the server keeps the retained one. A copy that an epoch of the
    /// deployment claimed and not published put, of another epoch than the caller's, is that
    /// epoch's alone: the put is refused, since that epoch's processes read the copy. A named
    /// storage no tensor lies in once the put is taken is freed.
    Put {
        storages: Vec<u64>,
        tensors: Vec<TensorRecord>,
    },
    /// Derive the read-only tensors `tensors`, each on the GPU it states (each its key, name,
    /// dtype, shape and strides and its length, [`TensorRecord::bytes`]; its `storage` and
    /// `offset` are unused), from read-only tensors of this host that the caller's scope and
    /// epoch retains (a [`Request::Get`] before), or of another host: the server creates device
    /// storage of at least each tensor's length on its GPU, which its deployment's quota of that
    /// GPU counts from the request on, and has its Transfer Server copy `spans` into them at
    /// [`Priority::Background`], in `rounds` over the spans. One request may derive tensors on
    /// several GPUs of the host, so the copies into all of them run as one task whose rounds the
    /// Transfer Server keeps. Each span's source is a [`Region::Tensor`] of such a tensor at its
    /// location, or a [`Region::Remote`] naming a read-only tensor of another host of the
    /// deployment, which that host's server exposes for the copy while it holds the tensor (a
    /// weight of an epoch on a host the deployment moves to, from the serving epoch's copy on
    /// the host it moves from); its destination is `Region::Tensor { key, at: Some(gpu) }` of one
    /// of the tensors on its GPU, its offsets relative to each, and every tensor is written by
    /// some span. Each key is put in its storage, read-only, retained by the caller's scope and
    /// epoch, only once every copy of every tensor landed, and the request is responded with
    /// [`Response::Derived`] then; nothing reads a storage before. A derivation whose copy did
    /// not complete, whose caller left or lost its claim, or a source of which the caller's
    /// epoch stopped retaining, frees every storage on every GPU and publishes nothing, and its
    /// request gets the error; so does one the quota of any GPU refuses for any tensor. No key
    /// may have a copy at its tensor's location.
    Derive {
        tensors: Vec<(Location, TensorRecord)>,
        spans: Vec<Span>,
        #[serde(default)]
        rounds: Rounds,
    },
    /// Make the caller the writer of exclusive tensors it holds in standby,
    /// once their previous writer is out.
    Promote {
        #[serde(with = "compact_keys")]
        keys: Vec<Key>,
    },
    /// Give up write access: the caller has drained its streams and
    /// unmapped or downgraded its mappings.
    Release {
        #[serde(with = "compact_keys")]
        keys: Vec<Key>,
    },
    /// Every tensor, storage and claim the server holds.
    List,
    /// From a worker on this host (version 45): ask the Storage Server at `endpoint`, as a
    /// [`Role::Peer`] of the caller's deployment proving its peer secret, for the shared tensors
    /// and weights manifests that host retains for the deployment ([`Request::Weights`]). Engines
    /// hold no peer secret; their server relays the read on a helper thread. Responded with
    /// [`Response::Weights`]. Refused when this server holds no peer secret of the deployment,
    /// when `endpoint` cannot be reached or refuses the proof, or when the peer speaks a version
    /// before 45.
    PeerWeights { endpoint: String },
    /// From another host's Storage Server ([`Role::Peer`] of `deployment`, version 45), or from an
    /// operator's client of this host: the shared tensors `deployment` retains on this host and
    /// the UTF-8 texts of its retained weights manifests (`crate::manifest::weights::NAME`),
    /// retaining nothing for the caller. Responded with [`Response::Weights`]; refused for a
    /// peer of another deployment.
    Weights { deployment: String },
    /// Serve with `settings` from now on, every one of which the running server takes
    /// (`ServerSettings::restarts` holds of none): the host reserve at the next admission, the
    /// deadlines at the next task's start, the Transfer Server's chunk and progress period at its
    /// next chunk, the waits before a child starts again and the shoot-down's deadline when they
    /// next begin. Refused, changing nothing, when a setting differs that the server takes only
    /// across an exec of the state-holding process (`ServerSettings::restarts`). Responded with
    /// [`Response::Configured`]; the server's readiness record states the settings from then on.
    /// An operator's request.
    Configure {
        settings: crate::settings::ServerSettings,
    },
    /// The server's readiness record: its endpoints (its socket, and the TCP endpoint other
    /// hosts connect to when it accepts them) and the settings it serves with. Responded with
    /// [`Response::Status`].
    Status,
    /// The connector ran task `task` of an [`Event::Upload`] or an
    /// [`Event::Download`]: one result per page of the task.
    Finished { task: u64, results: Vec<bool> },
    /// Reserve the caller's own items on GPU `gpu` (of total storage `total`):
    /// each tag of `reservations` takes its bytes, 0 releasing it; a tag
    /// left out keeps its reservation. A worker reserves [`StorageTag::GraphPool`],
    /// [`StorageTag::Process`], [`StorageTag::Staging`], and [`StorageTag::Private`] against its
    /// deployment's quota under its scope and epoch, and states `limit`, `⌊total × fraction⌋`
    /// for its configured fraction; it reserves [`StorageTag::Sanitizer`] outside its
    /// deployment's quota, counted only against the GPU's calibrated room. The
    /// processes of one scope and epoch (a rank, and the relaunch or standby
    /// that replaces it) serve in turn, so the larger of their reservations of
    /// a tag counts. The Transfer Server reserves [`StorageTag::Staging`] and
    /// [`StorageTag::TransferContext`] against every quota of the GPU, stating no
    /// limit: its context before it retains it, which a quota without room
    /// refuses. A process that ends in order releases its reservations first;
    /// a worker's process that is lost leaves them reserved for its relaunch.
    /// Refused, reserving nothing, when it would take a GPU's usage past its
    /// deployment's quota limit or past the GPU's calibrated room; responded
    /// with the quotas of the GPU the caller reserves against
    /// ([`Response::Usage`]).
    Quota {
        gpu: [u8; 16],
        total: u64,
        limit: Option<u64>,
        #[serde(default)]
        outside_limit: Option<u64>,
        reservations: Vec<(StorageTag, u64)>,
    },
    /// The quotas of `gpus` (of every GPU when empty) and what the host
    /// admits of new host storage: of the caller's deployment for a worker
    /// and a head, of every deployment for the Transfer Server and an
    /// operator.
    Usage { gpus: Vec<[u8; 16]> },
    /// From a head or a worker: copy `spans` as one task of `update`, which
    /// takes its turn at `priority` on every link it uses. Responded with the
    /// task's number at once; [`Event::TaskProgress`] follows as it
    /// copies and [`Event::TaskEnded`] when it ends. Refused, copying
    /// nothing, when no Transfer Server runs, when a region is not storage
    /// of the caller's deployment, or when a span reaches past its region
    /// or writes a read-only tensor; a region of another host is checked
    /// by that host once the task runs ([`Region::Remote`]). A task ends
    /// with its submitter's connection, cancelled.
    Submit {
        spans: Vec<Span>,
        priority: Priority,
        /// The update (epoch change) the task serves, a number its
        /// deployment's head chooses; the tasks of an update that aborts
        /// are cancelled together.
        update: u64,
        /// Optional client-generated submission token used by [`Request::ConfirmStopped`] to
        /// identify and fence a remote transfer even when the connection broke before
        /// [`Response::Submitted`] arrived.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token: Option<[u8; 16]>,
    },
    /// Hold the transfer contexts of these local GPUs across successive
    /// tasks. The Transfer Server starts each GPU's context as the session
    /// opens, without the response waiting for it, and counts it in every
    /// quota of the GPU while held. The session ends explicitly or when its
    /// owning connection closes.
    OpenSession { gpus: Vec<[u8; 16]> },
    /// End a session of this connection. Submitted tasks keep their own
    /// holds until physical completion; this releases only the session.
    CloseSession { session: u64 },
    /// From a head or a worker: cancel `tasks` and, with `update`, every
    /// task of that update, of the caller's deployment. Responded at once;
    /// each task's [`Event::TaskEnded`] follows once the Transfer Server
    /// copies none of its bytes any more.
    Cancel {
        tasks: Vec<u64>,
        update: Option<u64>,
    },
    /// From a head: halve or restore the byte budget of each of `links`.
    /// With no links, a halving takes every link a task of the head's
    /// deployment copies over now (a deployment changes one epoch at a
    /// time, so they are its update's links), and a restoration every link
    /// whose budget a halving reduced.
    Throttle {
        links: Vec<Link>,
        throttle: Throttle,
    },
    /// From the Transfer Server: each link's bandwidth and the device
    /// storage its CUDA context takes on each GPU, as its host's calibration
    /// states them: once after it connected, for every link within its host,
    /// and again for a link from another host once a task first copies over
    /// it. With the links within its host it reports what each end of its host sustains over
    /// all of its links at once (`ends`, from version 46) and the rate of READs from another
    /// host into each end its calibration timed (`reads`, from version 47), and the platform,
    /// pools and row rates of its host's calibration (from version 49). The server keeps the
    /// latest report of each link, each end and each GPU, and the platform, pools and row rates
    /// of the report that states the links within its host.
    Measured {
        #[serde(default)]
        bandwidths: Bandwidths,
        contexts: Vec<ContextBytes>,
        #[serde(default)]
        platform: Option<Platform>,
        /// Exact hardware VMM allocation granularity (`cuMemGetAllocationGranularity`) per GPU,
        /// queried without retaining a CUDA context so the server sizes multi-tensor derivations
        /// and restores to exact physical allocation bytes.
        #[serde(default)]
        granularities: Vec<([u8; 16], u64)>,
    },
    /// From the Transfer Server: task `task` copied `bytes` so far, and
    /// ended as `end` when given.
    Copied {
        task: u64,
        bytes: u64,
        status: Option<TaskStatus>,
    },
    /// From another host's Transfer Server ([`Role::Peer`] of `deployment`): expose `ranges`,
    /// byte ranges of retained tensors or host regions' parts of the deployment on this host,
    /// to that Transfer Server's READs over `transport` (this host's NIXL agent, or its Mooncake
    /// Transfer Engine). This host's Transfer Server places each range in the staging it keeps
    /// for the peer's connection on the range's end (bounce buffers of device storage on the
    /// range's GPU, or of host storage, registered with the agent once), copying each range into
    /// its place before responding. Responded with [`Response::Exposed`] once they are placed;
    /// refused when a range does not lie within its region, when a region is not storage of the
    /// deployment, when a range holds blocks of a lend whose borrow is being revoked, when no
    /// Transfer Server is connected, when the peer's live exposures and these would exceed the
    /// server's configured `peer_staging_bytes` cap on an end that already holds some, or when it
    /// cannot place them. The peer's operations reach the places alone, never the ranges or
    /// another peer's staging. The places stay the exposure's until the peer ends it
    /// ([`Request::Unexpose`]) or its connection closes, the server revokes it (a borrow of
    /// the blocks it holds ended with its connection, or the server takes an allocation back),
    /// or its Transfer Server ends. Whoever reads them keeps the ranges retained and unchanged
    /// until the read ends: the submitter of the task that reads them.
    Expose {
        deployment: String,
        ranges: Vec<Extent>,
        transport: hlse::kv::Transport,
        /// Optional peer Transfer Server lineage (`(storage_server_id, transfer_generation)`) so
        /// revoked fabric exposures settle if the peer reconnects or restarts its Transfer Server.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reader: Option<PeerReader>,
        /// When `true`, the caller intends to read every exposed range directly over the NVLink
        /// fabric (`FabricExport`) and needs no RDMA bounce-buffer staging if every range exports a
        /// fabric handle. Servers whose ranges all carry a fabric handle skip Transfer Server
        /// staging and respond with empty `metadata` and fabric-bearing `regions`; otherwise they
        /// fall back transparently to standard staged registration.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        fabric_only: bool,
    },
    /// From another host's Transfer Server: the READ operations of the peer's exposure `exposure`
    /// ended, so this host's Transfer Server lets its places go. An exposure the server does not
    /// hold for the caller (it ended with its Transfer Server, the caller's previous connection or
    /// a revocation) gets its response alike.
    Unexpose {
        exposure: u64,
        /// Optional peer Transfer Server lineage matching [`Request::Expose::reader`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reader: Option<PeerReader>,
    },
    /// From another host's Transfer Server ([`Role::Peer`] of `deployment`, version
    /// [`FABRIC_IMPORT_CACHE`]): subscribe this connection as the fabric-handle invalidation
    /// watcher for `(deployment, reader)`. While this connection stays open, the server tracks
    /// every fabric-exported storage handed out by [`Request::Expose`] for `(deployment, reader)`
    /// and pushes [`Event::EvictFabric`] on this connection whenever any such storage is freed,
    /// waiting for [`Request::FabricEvicted`] (or connection close) before settling that storage's
    /// release. Responded with [`Response::WatchingFabric`].
    WatchFabric {
        deployment: String,
        reader: PeerReader,
    },
    /// From a peer Transfer Server's fabric watcher connection ([`FABRIC_IMPORT_CACHE`]): confirms
    /// that every fabric handle named in [`Event::EvictFabric`] `seq` has been evicted from the
    /// peer's cache, dropped by all in-flight tasks, and flushed through CUDA unmap/release.
    /// Responded with [`Response::Noted`].
    FabricEvicted { seq: u64 },
    /// From the Transfer Server: the ranges of the server's [`Event::Register`] `request` are
    /// placed in the peer's staging, registered with its agent of the event's transport (its
    /// NIXL agent, or its Transfer Engine, whose `metadata` is its segment name): each range's
    /// place, in the order the event listed them, and the agent's `metadata` taken after the
    /// staging's registrations; or `failure` says why they are not, and nothing of them stays
    /// placed.
    Registered {
        request: u64,
        metadata: Vec<u8>,
        ranges: Vec<Registration>,
        failure: Option<String>,
    },
    /// From the Transfer Server: the places of the server's [`Event::Register`] `request` are
    /// let go ([`Event::Deregister`]), after their copy into the ranges when the event asked
    /// for it, which `failure` says failed: no operation of the peer reaches the ranges
    /// through them any more, and what the exposure held (its mappings, its GPUs' contexts)
    /// is let go.
    Deregistered {
        request: u64,
        failure: Option<String>,
    },
    /// From the claim's holder (a head of this host whose connection holds the deployment's
    /// claim): the deployment's peer secret, which every connection from another host of the
    /// deployment proves it holds from now on ([`ServerMessage::Challenge`]), and which this
    /// server's own connections to other hosts of the deployment prove. It replaces the one
    /// stated before. Responded with [`Response::Noted`].
    Peers { secret: PeerSecret },
    /// From the Transfer Server: the device storage of the server's
    /// [`Event::Allocate`] `request`, `bytes` long as the Transfer Server made it, whose POSIX
    /// descriptor travels with the request; or `failure` says why there is none. `fabric` is
    /// the fabric handle the Transfer Server exported when the GPU makes fabric-exportable
    /// storage (multi-node NVLink with IMEX): the Transfer Server holds the storage's creating
    /// handle, so the fabric handle imports on another host of the fabric, until the server
    /// frees the storage ([`Event::StorageReleased`]) or the Transfer Server's process ends.
    Allocated {
        request: u64,
        bytes: u64,
        fabric: Option<FabricHandle>,
        failure: Option<String>,
    },
    /// From the Transfer Server (version 53): it created all device storages of
    /// [`Event::AllocateBatch`] `request` (in order, with each storage's `(storage_id, observed_bytes,
    /// fabric)` and its POSIX descriptor traveling with the request), or `failure` says why none
    /// were kept (rolling back any creating handles before reporting).
    AllocatedBatch {
        request: u64,
        storages: Vec<(u64, u64, Option<FabricHandle>)>,
        failure: Option<String>,
    },
    /// From the Transfer Server (version 43): it holds nothing any more of each of `storages`,
    /// which [`Event::StoragesReleased`] named: no task copies its allocation, the mappings and
    /// registrations its GPU sessions made of it are torn down and their import handles released,
    /// and its creating handle, if it created the storage, is released. Nothing of this process
    /// keeps their storage on its GPU any more. The server responds to the request whose
    /// handling freed them once every one of them is released. Responded with
    /// [`Response::Noted`].
    Released { storages: Vec<u64> },
    /// From an engine's main process, a [`Role::Head`] of the epoch the
    /// layout states, connected on the host: open the engine's session with
    /// the buffer pool of its deployment, one of
    /// its epoch's sessions, named by the head's launch generation.
    /// Responded with [`Response::Opened`], with the descriptors of each
    /// scheduler's queue pair (`crate::QueueDescriptors`), in the order of
    /// [`Open::schedulers`]; the
    /// server's end of each is served from then on. The session is the
    /// connection's: only the connection that opened it grants, withdraws,
    /// places remote ranks of and closes it. A region another
    /// session of the deployment stated under the same name is that
    /// region, and groups that state one device memory read and write the
    /// same memory. Refused, opening nothing, when the head states no claim
    /// or another than its deployment's current one, or an epoch the claim
    /// does not hold ([`Role::Head`]), when the server does not
    /// serve the interface version the layout states, when the engine's
    /// session is open (or its processes have not left since it lost its
    /// connection), or when the layout does not fit the buffer
    /// pool: a region stated again with another tier, space, unit size or
    /// numbering, or more than eight device memories over the deployment's
    /// sessions. A host region's storage is admitted part by part, as each
    /// rank of this host takes its part ([`Request::HostPart`]), not here.
    Open(Open),
    /// From the connection of the engine's main process that opened its
    /// session: its workers have stopped, and the session closes as the
    /// session of an engine that is gone. Responded with
    /// [`Response::Closed`]; refused, closing nothing, from any other
    /// connection. A session whose opener's connection closed closes once
    /// the engine's processes are out, never at a request.
    Close,
    /// From a worker: where its part of the units of the device region
    /// `region` of its deployment's buffer pool lies, in the device memory
    /// `memory` its group addresses (the memory a group of the layout
    /// states), field by field. `part` is the rank's index in its worker
    /// group, which holds the same share of every unit in every group of
    /// the layout. It replaces what was stated before for the region, memory
    /// and part. The server turns a task's runs into copies with it,
    /// matching the ranks of two memories by their part. For a host region,
    /// `memory` names the host the part the rank took ([`Request::HostPart`])
    /// lies on, as the layout's host parts name it
    /// (`runtime::Group::parts`), with no run: a task reaches a host part
    /// only where a place states it. Responded with [`Response::Placed`].
    /// A rank of a KV region also states how it lays its part of a unit out (`layout`), which
    /// a handoff into or out of the region reshards by; `None` for every other region.
    Place {
        region: String,
        memory: String,
        part: u32,
        runs: Vec<UnitRun>,
        layout: Option<UnitLayout>,
    },
    /// From the connection that opened its engine's session, on the host,
    /// under its deployment's current claim: where
    /// the part `part` of the units of the device region `region` lies in
    /// the device memory `memory` for its rank of another host (the rank
    /// whose index in its worker group is `part`, [`Request::Place`]), as
    /// that rank stated it to its engine. The runs name tensors retained at
    /// that host's Storage Server, listening at `endpoint`, whose Transfer
    /// Server reaches them: a task writing them runs there, and one reading
    /// them here READs them from there. It replaces what was stated before
    /// for the region, memory and part. For a host region, `memory` names
    /// the host, as the rank's [`Request::Place`] there does, with no run.
    /// Responded with [`Response::Placed`].
    PlaceRemote {
        region: String,
        memory: String,
        part: u32,
        endpoint: String,
        runs: Vec<UnitRun>,
        layout: Option<UnitLayout>,
    },
    /// From the connection that opened its engine's session, on the host,
    /// under its deployment's current claim: the engine's ranks created the
    /// storages of a run of consecutive segments of the device region
    /// `region`, on every rank that maps the region. The run starts with
    /// `segment`, units `first` to `first + units` of the region's memory
    /// space, and goes on with each of `following` (from version 49) with
    /// its units, each from the unit after the segment before it. The
    /// units the region may allocate among them join the space's free
    /// ranges, from which a resize grows its regions, and the segments join
    /// the space's table, which [`Response::Opened`] states to every later
    /// session. Responded with [`Response::Granted`]; refused, changing
    /// nothing, when the region is no device region of the deployment's
    /// buffer pool, a unit lies past its numbering, a segment is named
    /// twice in the run, or a segment or a unit of the run is in the table,
    /// the free ranges or a region already.
    Grant {
        region: String,
        segment: Segment,
        first: u32,
        units: u32,
        #[serde(default)]
        following: Vec<(Segment, u32)>,
    },
    /// From the connection that opened its engine's session, on the host:
    /// the engine's ranks are to release the storages of `segment` of the
    /// memory space of the device region `region`. Its units leave the
    /// space's free ranges and the segment leaves its table, so no region
    /// grows into them again until a grant. Responded with
    /// [`Response::Withdrawn`], after which the ranks may unmap and release
    /// the storages; refused, changing nothing, while a unit of it is in a
    /// region (a resize shrinks the regions first), or when the table holds
    /// no such segment.
    Withdraw { region: String, segment: Segment },
    /// From a worker: part `part` of the host region `region` of its
    /// deployment's buffer pool, `bytes` of every unit, whose memfd the
    /// server creates at the first request (on `numa_node` when given) and
    /// holds until the deployment is released. `part` is the rank's index in
    /// its worker group: the ranks of one index, in every group and replica
    /// of the deployment, hold the same share of every unit and share the
    /// part. The part is admitted whole, the region's numbering of `bytes`
    /// each, when it is created: a region whose ranks lie on several hosts
    /// holds on each only that host's parts. Responded with
    /// [`Response::HostPart`], whose memfd travels with it; refused when the
    /// region is not a host region an open session stated, when the parts'
    /// bytes of a unit exceed the region's unit size, or when the host's
    /// storage cannot hold a new part.
    HostPart {
        region: String,
        part: u32,
        bytes: u64,
        numa_node: Option<u32>,
    },
    /// From another host's Storage Server, which imports a handoff's blocks
    /// (`runtime::Request::Import`): the blocks the owner `owner` of the session `session` of
    /// `deployment`'s buffer pool lent (`runtime::Request::Lend`), and where its group's ranks
    /// hold them. The lend stays until the borrower returns it ([`Request::Return`]) or its
    /// connection closes, whatever its lease. Responded with [`Response::Borrowed`]; refused
    /// when no such lend stands.
    Borrow {
        deployment: String,
        session: u32,
        owner: u64,
    },
    /// From another host's Storage Server, which follows a running prefill owner's committed
    /// blocks (`runtime::Request::Import { follow: true, .. }`): open one streaming borrow on
    /// `(deployment, session, owner)`. Responded with [`Response::Following`] carrying the
    /// lender's ranks and currently committed blocks; subsequent committed batches arrive as
    /// [`Event::FollowBatch`] on the same connection, and lender completion/detachment arrives as
    /// [`Event::FollowEnded`]. The single borrow lasts until [`Request::Return`] or connection
    /// close. Refused when the owner does not exist or has already been lent/detached.
    Follow {
        deployment: String,
        session: u32,
        owner: u64,
    },
    /// From another host's Storage Server: the import or streaming follow of `(session, owner)`
    /// ended, releasing the single borrow (and the lend when it was a lent borrow). Responded with
    /// [`Response::Returned`], also for a borrow that ended before.
    Return {
        deployment: String,
        session: u32,
        owner: u64,
    },
    /// From a head of the deployment, which is another host's Storage
    /// Server running a task of its buffer pool that touches the part of a
    /// rank of this host: have this host's
    /// connector write `pages` of part `part` of the host region `region` to
    /// the KV storage (`upload`), or read them from it into their units, each
    /// page a key and the unit that holds it. Responded with
    /// [`Response::Submitted`] and the task's number at once;
    /// [`Event::PagesMoved`] follows once the connector ran the task, or once
    /// a connector lost meanwhile has exited. Refused when this host holds no
    /// such part, when a unit lies past the region's numbering, or when no
    /// connector is connected.
    Pages {
        region: String,
        part: u32,
        pages: Vec<(Key, u32)>,
        upload: bool,
        /// Optional client-generated submission token used by [`Request::ConfirmStopped`] to
        /// identify and fence a remote connector task across disconnects.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token: Option<[u8; 16]>,
    },
    /// From a head: run `program` as its deployment's KV program on this
    /// server from now on, or none. The module must be a KV program
    /// (`hlse::kv::KvConnector`) of this build's program interface.
    /// The same module with the same name and arguments keeps the running
    /// instance and takes the new period; any other is a new
    /// instance, restored from the state the program saved as `<name>.state`
    /// in [`KvProgram::state`] when it was saved under the same arguments and
    /// decodes as the program's type, and created from its arguments otherwise.
    /// The instance it replaces saves its state there first. Responded with [`Response::Programmed`];
    /// refused, changing nothing, when the module does not load or the
    /// arguments are not the program's.
    Program { program: Option<KvProgram> },
    /// From a head: what the deployment's KV program logged and how its
    /// outputs fared since the last such request, oldest first; the server
    /// keeps them no longer. Responded with [`Response::ProgramRecords`].
    ProgramRecords,
    /// From a head: the spans the server keeps in its rings (`service::span`) that ended at or
    /// after `since` (nanoseconds since the Unix epoch), which a read of the deployment's request
    /// timelines gathers. Responded with [`Response::Spans`].
    Spans { since: u64 },
    /// From the connection that opened its engine's session (version 51): attach a temporary host
    /// region to the open session for switch-time KV offload, binding the stated classes and
    /// per-group host parts. From version 63 a head's attachment grows the region by nothing:
    /// its units are what [`Request::ReserveHost`] reserves. Before version 63 a head's units
    /// replace its previous demand in the shared region. A peer (a session that states no parts)
    /// maps the active prefix the head reports, and this host admits that prefix's memory.
    /// Responded with [`Response::HostAttached`].
    AttachHost(crate::runtime::HostAttachment),
    /// From the connection that opened its engine's session (version 63): reserve `units` free
    /// units of the session's switch host region `region` for the stores of one reclaim, which
    /// name the reservation (`runtime::Request::Store::reservation`) and take their units from it
    /// alone, while every store that names none takes only the free units no reservation holds.
    /// When fewer free units are unreserved, the region first grows by exactly the units it lacks,
    /// to at most `limit` active units (the head's host budget for the region) within its address
    /// range, once this host admits their memory. Responded with [`Response::HostReserved`], or
    /// with [`Response::HostShort`], reserving and growing nothing, when the limit, the range or
    /// this host's memory cannot hold the units it lacks.
    ReserveHost {
        region: String,
        units: u32,
        limit: u32,
    },
    /// From the connection that opened its engine's session (version 63): end reservation
    /// `reservation` of the session; the units it still holds return to every store. A
    /// reservation ends with its session too, and when the session detaches its region.
    /// Responded with [`Response::ReservationEnded`].
    EndReservation { reservation: u64 },
    /// From the connection that opened its engine's session (version 51): detach host region
    /// `region` from the open session. Once no open session names `region`, the pool retires it
    /// and the server releases its host parts. Responded with [`Response::HostDetached`].
    DetachHost { region: String },
    /// From a worker or the Transfer Server (version 51): enter the exclusive per-GPU device
    /// measurement window on `gpu`. At most one process holds a GPU's window at a time; concurrent
    /// callers queue FIFO without blocking the server loop. Responded with
    /// [`Response::WindowEntered`].
    WindowBegin { gpu: [u8; 16] },
    /// From a worker or the Transfer Server (version 51): exit the exclusive per-GPU device
    /// measurement window on `gpu`, unconditionally recording the exact driver-measured `bytes`
    /// for `tag` (`StorageTag::Process` or `StorageTag::TransferContext`). Responded with
    /// [`Response::WindowSettled`].
    WindowEnd {
        gpu: [u8; 16],
        total: u64,
        tag: StorageTag,
        bytes: u64,
    },
    /// From an engine head (version 51): report progress or exhaustion while servicing an
    /// [`Event::Reclaim`] demand on `gpu`. When `exhausted` is true, the engine has no further
    /// reclaimable blocks on `gpu` right now. Responded with [`Response::ReclaimNoted`].
    Reclaimed { gpu: [u8; 16], exhausted: bool },
    /// From an engine head (version 59): the pass servicing an [`Event::Reclaim`] demand on
    /// `gpu` failed with `reason`, so the head frees nothing more for that demand. The requests
    /// waiting on the head's epoch alone are refused with `reason`. Responded with
    /// [`Response::ReclaimNoted`].
    ReclaimFailed { gpu: [u8; 16], reason: String },
    /// From an engine head (version 63): the release plan of its epoch on `gpu`, answering
    /// [`Event::DescribeRelease`]: the objects its regions and step pages give back for its epoch
    /// alone, in the order the head prefers, each with its exact bytes, the requests that hold
    /// pages in it, and its chain: a region's tail segments form one chain, tail first, and
    /// release in that order, while a step-page chunk is of no chain and releases as soon as no
    /// request holds it. What releases only when the epoch retires is not listed. A plan may cover
    /// only the part the demand needs; a later plan begins with the objects not yet released, in
    /// their order, and extends them, and `complete` states that the plan covers every object the
    /// epoch can release before it retires. The head fences the
    /// objects of the plan, so it allocates nothing new into them and a later plan leaves no more
    /// holdings in them by requests no command named. `lends` names the requests the epoch lent
    /// on `gpu` that no object of the plan names as a holder (their pages lie in no planned
    /// object): their lends keep the epoch from retiring, so before a demand is refused for the
    /// epoch's retirement the server hands each over through the host ([`Event::Hand`] with
    /// `host_stage`) and transfers its lend to the importing epoch. Responded with
    /// [`Response::ReclaimNoted`].
    ReleasePlan {
        gpu: [u8; 16],
        steps: Vec<ReleaseStep>,
        complete: bool,
        #[serde(default)]
        lends: Vec<RequestKey>,
    },
    /// From an engine head (version 63): the command `command` on `gpu` ([`Event::Release`],
    /// [`Event::Hand`]) is done. After a release the named objects' storage left the head's
    /// epoch; after a hand over the request holds nothing in the objects of the plan. Responded with
    /// [`Response::ReclaimNoted`].
    CommandDone { gpu: [u8; 16], command: u64 },
    /// From a worker or the Transfer Server (version 51): after a driver OOM inside a device
    /// operation, request reclaiming at least `bytes` on `gpu` before retrying. Responded with
    /// [`Response::ReclaimSettled`].
    RequestReclaim { gpu: [u8; 16], bytes: u64 },
    /// From a head (version 51): expire all pending queued admission or reclaim requests of
    /// `(deployment, epoch)` on update deadline or rollback, lifting any reclaim demands they
    /// alone held. Responded with [`Response::PendingExpired`].
    ExpirePending { deployment: String, epoch: u64 },
    /// From the connection that opened its engine's session, on the host (version 53): read the
    /// authoritative segment table currently held by the buffer pool for the memory space of
    /// device region `region`. From version 62 ([`TAIL_PAGES`]) a head may instead name the pages
    /// of the tail it needs to release (`tail`), which the server answers with
    /// [`Response::Cached`]. A server before version 62 ignores the field and answers
    /// [`Response::Segments`], which cannot establish that the tail is safe to release; such a
    /// server never serves a connection of version 62.
    Segments {
        region: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tail: Option<TailPages>,
    },
    /// From an engine head (version 57): report completion of a delegated [`Event::LocalCopy`]
    /// task `number`. When `fallback` is true, the engine host could not resolve all spans in
    /// process and the server dispatches the same spans through the Transfer Server instead.
    /// Responded with [`Response::LocalCopyNoted`].
    LocalCopyDone {
        number: u64,
        ok: bool,
        fallback: bool,
    },
    /// From an engine head (version 58): advertise whether this head currently runs an active
    /// [`Event::LocalCopy`] watcher loop able to execute same-PID device-to-device imports and
    /// reply with [`Request::LocalCopyDone`]. Plain heads without a live watcher default to
    /// `false` so their imports route through the Transfer Server without hanging. Responded with
    /// [`Response::LocalCopyNoted`].
    SetLocalCopy { enabled: bool },
    /// From a head of the deployment (version 59): ask whether a remote copy (`kind`, `task`,
    /// `token`) whose connection dropped or reported `TaskStatus::Lost` has provably stopped on
    /// this host. If still active, the server cancels a Transfer task and returns
    /// `Response::TaskStopped { stopped: false }`; if lingering on a Transfer Server or connector
    /// process that has not yet exited, it returns `stopped: false`. Once neither active nor
    /// lingering, the server returns `Response::TaskStopped { stopped: true }`. If the caller
    /// has not received a task number, the server also fences its token on each authenticated
    /// connection that could still deliver the original submission.
    ConfirmStopped {
        kind: RemoteTaskKind,
        task: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token: Option<[u8; 16]>,
    },
}

/// Which kind of remote copy [`Request::ConfirmStopped`] queries on a peer Storage Server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteTaskKind {
    /// A remote transfer task submitted via [`Request::Submit`].
    Transfer,
    /// A remote connector pages task submitted via [`Request::Pages`].
    Pages,
}

/// Monotonic identity of a peer host's Transfer Server process: its owning Storage Server's
/// persistent 128-bit identity (preserved across live switchover) paired with its strictly
/// increasing Transfer Server child generation (incremented only after the previous Transfer
/// Server's `pidfd` has exited).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PeerReader {
    pub server: [u8; 16],
    pub generation: u64,
}

/// A deployment's KV program as its head sets it on a Storage Server
/// ([`Request::Program`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvProgram {
    /// The program's name in its package (`[programs.<name>]`), which its
    /// saved state is filed under.
    pub name: String,
    /// The wasm32 module.
    #[serde(with = "serde_bytes")]
    pub module: Vec<u8>,
    /// The package's `args` table for it, which its `new` reads.
    pub args: serde_json::Value,
    /// How often the program's state is saved on every node, in milliseconds.
    pub period_ms: u64,
    /// The directory the program's state is saved in, as `<name>.state`
    /// (`{"args": ..., "state": ...}`): the node's `program-state/` of the
    /// deployment.
    pub state: std::path::PathBuf,
}

/// How a [`Request::Program`] started the program's instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramStart {
    /// The running instance goes on: the module, name and arguments are
    /// the ones it runs.
    Kept,
    /// A new instance, restored from the program's saved state.
    Restored,
    /// A new instance, created from the arguments: no saved state, or one
    /// that does not decode as the program's type.
    Created,
}

/// One thing the deployment's KV program did or had done to it
/// ([`Request::ProgramRecords`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramRecord {
    /// When, in nanoseconds since the Unix epoch.
    pub time: u64,
    /// The program's name.
    pub program: String,
    pub event: ProgramEvent,
}

/// What a [`ProgramRecord`] records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramEvent {
    /// A record the program wrote with the `log` crate.
    Log {
        level: hlse::kv::Level,
        text: String,
    },
    /// The instance ended: it panicked, ran past its fuel or memory,
    /// trapped or broke the call convention. The default rules take over
    /// until the head sets a program again.
    Ended { reason: String },
    /// An output the server did not take, at the hook named `handoff`, and
    /// why; the default rule decided instead.
    Refused { hook: String, reason: String },
}

impl Request {
    /// How long a server of another host may take to respond to this request: [`EXPOSURE`] for an
    /// exposure and its end, which wait for its Transfer Server's copies, [`RESPONSE`] for every
    /// other request a client of another host makes.
    pub fn remote_deadline(&self) -> Duration {
        match self {
            Self::Expose { .. } | Self::Unexpose { .. } | Self::Cancel { .. } => EXPOSURE,
            _ => RESPONSE,
        }
    }
}

/// The server's response to one request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Response {
    Published,
    /// The epochs a [`Request::GiveUp`] listed are given up.
    GivenUp,
    /// The connection that asked [`Request::TakeClaim`] holds the deployment's claim.
    ClaimTaken,
    Claimed {
        claim: Claim,
    },
    /// What a [`Request::Unclaim`] released: the tensors no epoch retains any more.
    Unclaimed {
        released: u64,
    },
    Retained {
        released: u64,
    },
    /// What a [`Request::Get`] found; the storages' descriptors travel with the response, in
    /// order.
    Tensors(Tensors),
    /// The storage a [`Request::Allocate`] created, numbered `storage` for the caller's
    /// [`Request::Put`], as its creator made it: `record` states its size as the creator
    /// observed it. Its descriptor travels with the response.
    Allocated {
        storage: u64,
        record: StorageRecord,
    },
    /// Version 53: the storages a [`Request::AllocateBatch`] created, in order, with their
    /// descriptors traveling alongside the response.
    AllocatedBatch {
        storages: Vec<(u64, StorageRecord)>,
    },
    Put,
    Promoted,
    Released,
    /// The host's listing, boxed: it states every link, end, pool and task of the host, many
    /// times the size of every other response (the wire form is the listing's own).
    Listing(Box<Listing>),
    /// The shared tensors and weights manifests a host retains for a deployment
    /// ([`Request::PeerWeights`], [`Request::Weights`]).
    Weights(RetainedWeights),
    /// The server serves with the settings of a [`Request::Configure`].
    Configured,
    /// What a [`Request::Status`] asks.
    Status(Box<crate::settings::Readiness>),
    Finished,
    /// What a [`Request::Quota`] or a [`Request::Usage`] names.
    Usage(Usage),
    /// The task a [`Request::Submit`] or a [`Request::Pages`] submitted.
    Submitted {
        task: u64,
    },
    SessionOpened {
        session: u64,
    },
    SessionClosed,
    /// How many tasks a [`Request::Cancel`] cancelled.
    Cancelled {
        tasks: u64,
    },
    Throttled,
    /// The server took a report of its Transfer Server's
    /// ([`Request::Measured`], [`Request::Copied`], [`Request::Registered`]).
    Noted,
    /// What an `Offload` or a `Restore` moved: its storages and their bytes.
    Moved {
        storages: u64,
        bytes: u64,
    },
    /// A [`Request::Derive`]'s copies landed and its tensors lie, read-only, in storage the
    /// server holds, `bytes` long in all as its creator made it.
    Derived {
        bytes: u64,
    },
    /// The ranges of a [`Request::Expose`], placed in the peer's staging, which the agent of
    /// its transport in this host's Transfer Server registered, for the exposure `exposure`:
    /// the agent's `metadata`, which the other side's agent loads to reach them (a NIXL
    /// agent's metadata; a Transfer Engine's segment name, `host:port`, which the other side's
    /// engine opens), and each range's place, in order: as many bytes as the range, from its
    /// first byte's place, laid out as the range is.
    Exposed {
        exposure: u64,
        metadata: Vec<u8>,
        regions: Vec<Registration>,
    },
    /// A [`Request::Unexpose`] was taken.
    Unexposed,
    /// A [`Request::WatchFabric`] subscription is active on this peer connection.
    WatchingFabric,
    /// The session a [`Request::Open`] opened. The descriptors of each
    /// scheduler's queue pair (`crate::QueueDescriptors`) travel with it, in
    /// the order of [`Open::schedulers`].
    Opened(Opened),
    Closed,
    Placed,
    Granted,
    Withdrawn,
    /// The rank's part of a host region, `units` units of the bytes the
    /// request stated: unit `u` at byte `u × bytes`. Its memfd travels with
    /// the response.
    HostPart {
        units: u32,
    },
    /// What a [`Request::Borrow`] borrowed.
    Borrowed {
        lent: Lent,
    },
    /// What a [`Request::Follow`] opened: the lender's rank layout and any blocks already
    /// committed at subscription time.
    Following {
        lent: Lent,
    },
    /// A [`Request::Return`] was taken.
    Returned,
    /// The KV program a [`Request::Program`] set runs, started as `start`;
    /// `None` when it set none.
    Programmed {
        start: Option<ProgramStart>,
    },
    /// What a [`Request::ProgramRecords`] drained.
    ProgramRecords {
        records: Vec<ProgramRecord>,
    },
    /// The server's spans, as a [`Request::Spans`] read them.
    Spans {
        spans: Vec<service::span::Span>,
    },
    /// A [`Request::AttachHost`] attached the host region under `region` with `units` active across all sessions
    /// units and `limit` maximum unit capacity (`0` from older servers that omit `limit`).
    HostAttached {
        region: u8,
        units: u32,
        #[serde(default)]
        limit: u32,
    },
    /// A [`Request::DetachHost`] detached the host region; `retired` is true when no open session
    /// names it and no live block holds a unit of it, so its host parts are already released.
    HostDetached {
        retired: bool,
    },
    /// A [`Request::ReserveHost`] reserved its units under `reservation`; the region holds
    /// `units` active units on this host, the prefix its parts' memory backs, which the head maps
    /// and states to the hosts of its other parts.
    HostReserved {
        reservation: u64,
        units: u32,
    },
    /// A [`Request::ReserveHost`] reserved nothing: the region lacks `units` units past its
    /// unreserved free units and the growth its limit and address range allow; `bytes` is the
    /// host memory of a growth this host could not admit (`0` when the limit or the range bound
    /// it).
    HostShort {
        units: u32,
        bytes: u64,
    },
    /// A [`Request::EndReservation`] ended the reservation, or found it ended with its session or
    /// region already.
    ReservationEnded,
    /// The caller now holds the exclusive per-GPU device measurement window ([`Request::WindowBegin`]).
    WindowEntered,
    /// The per-GPU device measurement window exited and settled the measured bytes ([`Request::WindowEnd`]).
    WindowSettled(Usage),
    /// A [`Request::Reclaimed`] report was recorded.
    ReclaimNoted,
    /// A demand for device memory is refused (version 63): `shortfall` bytes are missing after
    /// everything the deployment's leaving epoch can give, and with `retirement` that epoch's
    /// retirement would give them. A requester grows again when the leaving epoch retires.
    Refused {
        shortfall: u64,
        retirement: bool,
    },
    /// A [`Request::RequestReclaim`] settled after `freed` bytes left the GPU.
    ReclaimSettled {
        freed: u64,
    },
    /// A [`Request::ExpirePending`] expired `expired` queued requests.
    PendingExpired {
        expired: u64,
    },
    /// The authoritative segment table of a region's memory space ([`Request::Segments`]),
    /// together with the minimum mapped units of any other open session sharing the region and
    /// the open session count (version 54).
    Segments {
        segments: crate::runtime::Segments,
        #[serde(default)]
        peer_mapped_units: Option<u32>,
        #[serde(default)]
        sessions: Option<u32>,
    },
    /// The distinct readable, unheld blocks of the supplied tail pages.
    Cached {
        blocks: Vec<CachedBlock>,
    },
    /// A [`Request::LocalCopyDone`] completion report was recorded (version 57).
    LocalCopyNoted,
    /// Explicit peer stop-evidence answer to [`Request::ConfirmStopped`] (version 59): `stopped`
    /// is `true` only when the queried remote copy is neither active nor lingering on this host
    /// and any associated submission token has been fenced.
    TaskStopped {
        stopped: bool,
    },
    Error {
        kind: ErrorKind,
        message: String,
    },
}

impl Response {
    /// Reads the reply to a segment query carrying [`TailPages`].
    /// A server that answers with its segment table ignored the tail, as only a server before
    /// version [`TAIL_PAGES`] does: it has not identified any block, so the engine must refuse the
    /// reclaim before releasing pages.
    pub fn into_cached_blocks(self) -> crate::Result<Vec<CachedBlock>> {
        match self {
            Self::Cached { blocks } => Ok(blocks),
            Self::Segments { .. } => Err(crate::Error::Protocol(format!(
                "the storage server answered a segment tail's pages with its segment table, as a \
                 server before protocol version {TAIL_PAGES} does, so no cached block of the tail \
                 is known"
            ))),
            _ => Err(crate::Error::Protocol(
                "expected a cache block listing".into(),
            )),
        }
    }
}

/// A message the server sends outside the responses to requests: the
/// completion of a transfer, the connector's work and the Transfer Server's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    /// To a transfer's submitter: task `task` copied `bytes` of its spans
    /// so far.
    TaskProgress { task: u64, bytes: u64 },
    /// To a transfer's submitter: task `task` ended as `end`, having copied
    /// `bytes`. From then on the Transfer Server reads none of its sources
    /// and writes none of its destinations.
    TaskEnded {
        task: u64,
        bytes: u64,
        status: TaskStatus,
    },
    /// To the Transfer Server: an allocation of `bytes` in `storage`, whose
    /// descriptor travels with the event (a CUDA VMM allocation's POSIX
    /// handle, or a memfd), before the first task that copies it. It maps
    /// the allocation for writing when `writable`: a storage that holds an
    /// exclusive tensor, or a rank's part of a host region.
    Allocation {
        allocation: Allocation,
        end: LinkEnd,
        bytes: u64,
        writable: bool,
    },
    /// To the Transfer Server: the server released the allocation; it
    /// unmaps it once no task copies it.
    AllocationReleased { allocation: Allocation },
    /// To the Transfer Server of a version before 43: the server freed the ledger's storage
    /// `storage`, which this Transfer Server created with a fabric handle ([`Event::Allocate`]):
    /// it releases the creating handle, after which the fabric handle imports no more. Unlike
    /// [`Event::AllocationReleased`], which a storage the server still retains is given back by
    /// too, it names only storage the server freed.
    StorageReleased { storage: u64 },
    /// To the Transfer Server (version 43): the server freed the ledger's `storages`, which this
    /// Transfer Server holds, all those one request freed together: it was given their
    /// allocations ([`Event::Allocation`]) or created them with fabric handles
    /// ([`Event::Allocate`]). It takes back each allocation the server did not take back before,
    /// waits for the tasks that still copy them, tears down its mappings of them and releases
    /// their creating handles, after which their fabric handles import no more, and reports them
    /// once it holds nothing of them ([`Request::Released`]). It names only storage the server
    /// freed, as [`Event::StorageReleased`] does.
    StoragesReleased { storages: Vec<u64> },
    /// To the Transfer Server: copy `moves` as task `task` at `priority`,
    /// and report with [`Request::Copied`].
    Task {
        task: u64,
        priority: Priority,
        moves: Vec<Span<Allocation>>,
        /// The rounds the moves copy in ([`Rounds`]), one move per span the task was submitted
        /// or derived with; none: one round.
        #[serde(default)]
        rounds: Rounds,
        /// Per-link pre-copy bandwidth shares (`Priority::Warming` and `Priority::Background`),
        /// enforced through the Transfer Server's single per-link token bucket alongside
        /// serving-step feedback ([`Throttle`]). Empty leaves every link unthrottled at 1.0.
        #[serde(default)]
        pre_copy: Vec<LinkShare>,
    },
    /// Retain local GPU contexts between tasks of an operation. A session
    /// with no GPUs ends its holds; task holds remain independent.
    Session { session: u64, gpus: Vec<[u8; 16]> },
    /// To the Transfer Server: cancel task `task`.
    Cancel { task: u64 },
    /// To the Transfer Server: change the budgets of `links` and of every
    /// link a task of `tasks` copies over; a restoration with neither
    /// restores every link a halving reduced.
    Throttle {
        links: Vec<Link>,
        throttle: Throttle,
        tasks: Vec<u64>,
    },
    /// To the Transfer Server: cut its next chunks to last `chunk_us` microseconds at their
    /// link's bandwidth, and report a running task's progress at most every `progress_ms`
    /// milliseconds (`storage_config.transfer_chunk_us`, `transfer_progress_ms`).
    Pace { chunk_us: u64, progress_ms: u64 },
    /// To the Transfer Server: place `ranges`, each a byte range of an allocation given
    /// before, in the staging of the peer connection `peer` on the range's end, registered
    /// with its agent of `transport`, for the exposure `request` alone, copying each range
    /// into its place before reporting with [`Request::Registered`].
    Register {
        request: u64,
        peer: u64,
        ranges: Vec<Exposed>,
        transport: hlse::kv::Transport,
    },
    /// To the Transfer Server: create device storage of at least `bytes` on
    /// GPU `gpu`, retainable through a POSIX descriptor, and send its descriptor with
    /// [`Request::Allocated`] with the size it made it: the server holds the storage from then
    /// on, for a worker's [`Request::Allocate`] or a weight move's copy, as the ledger's storage
    /// `request`. The quota counts the size reported. Storage the GPU makes fabric-exportable is
    /// reported with its fabric handle, and the Transfer Server keeps its creating handle, and
    /// no GPU context for it, until [`Event::StorageReleased`] names `request`; of other storage
    /// it keeps no handle.
    Allocate {
        request: u64,
        gpu: [u8; 16],
        bytes: u64,
    },
    /// To the Transfer Server (version 53): create all `(storage_id, bytes)` device storages on
    /// GPU `gpu` in order on its allocator thread, rolling back any earlier creating handles if
    /// any allocation fails, and send all descriptors with one [`Request::AllocatedBatch`] keyed
    /// by `request`.
    AllocateBatch {
        request: u64,
        gpu: [u8; 16],
        storages: Vec<(u64, u64)>,
    },
    /// To the Transfer Server: the exposure `request` ended or is revoked: let its places and
    /// what it held go, and report with [`Request::Deregistered`].
    Deregister { request: u64 },
    /// To the Transfer Server: the connection of the peer `peer` ended, and with it every
    /// exposure it held: its staging is deregistered and released once no exposure holds it.
    PeerEnded { peer: u64 },
    /// To the Transfer Server: the peer secret of `deployment`, which its connections to other
    /// hosts' servers for the deployment's tasks prove ([`Request::Peers`]).
    Peers {
        deployment: String,
        secret: PeerSecret,
    },
    /// To the connector: a pool of pages, a rank's part of a buffer pool's
    /// host region, whose memfd travels with the event.
    Pool {
        pool: u64,
        shape: PageShape,
        slots: u64,
    },
    /// To the connector: the pool is released; the connector has no task on
    /// it, and unmaps it.
    PoolReleased { pool: u64 },
    /// To the connector: write the pages in these slots to the KV storage.
    Upload {
        task: u64,
        pool: u64,
        pages: Vec<(Key, u64)>,
    },
    /// To the connector: read these pages from the KV storage into their
    /// slots.
    Download {
        task: u64,
        pool: u64,
        pages: Vec<(Key, u64)>,
    },
    /// To the head that asked for task `task` ([`Request::Pages`]): one
    /// result per page, in the order the request named them; a page whose
    /// result is false did not move. From then on the connector touches
    /// none of the task's units.
    PagesMoved { task: u64, results: Vec<bool> },
    /// To an engine head (version 51): pending admission or OOM recovery on `gpu` needs at least
    /// `bytes` reclaimed from the engine's reclaimable device memory (offloading unheld cached KV
    /// blocks to a temporary host region and withdrawing freed tail segments).
    Reclaim { gpu: [u8; 16], bytes: u64 },
    /// To an engine head (version 51): no pending demand remains on `gpu`; lift any temporary
    /// allocator bound and detach any temporary switch host region. From version 63 it also tells
    /// the head of an epoch that no longer leaves its deployment (given up, serving again after a
    /// rollback, or retired) that its release plan on `gpu` and the commands not yet done are
    /// dropped, and the fences on the plan's objects are lifted.
    LiftReclaim { gpu: [u8; 16] },
    /// To an engine head (version 63): state the release plan of the head's epoch on `gpu`
    /// ([`Request::ReleasePlan`]); a demand of `need` bytes waits for it.
    DescribeRelease { gpu: [u8; 16], need: u64 },
    /// To an engine head (version 63): release the plan's `objects` on `gpu`, which release now,
    /// and report [`Request::CommandDone`] for `command`. The released bytes are booked to the
    /// epoch whose demand they grant.
    Release {
        gpu: [u8; 16],
        command: u64,
        objects: Vec<u64>,
    },
    /// To an engine head (version 63): hand `request` over to the deployment's other epoch now,
    /// and report [`Request::CommandDone`] for `command` once the request holds nothing in the
    /// objects of the head's plan on `gpu`: in a region the other epoch shares, its committed
    /// blocks are taken over in place; otherwise its blocks are stored to the host and their
    /// device copies released, and the other epoch loads them from there. `host_stage` states
    /// that the request's pages are lent to the other epoch's import, which waits for the memory
    /// they hold.
    Hand {
        gpu: [u8; 16],
        command: u64,
        request: RequestKey,
        host_stage: bool,
    },
    /// To an engine head (version 57): execute same-PID device-to-device copy `spans` for
    /// buffer-pool import task `number` directly through the host's in-process `CopyEngine`
    /// without Transfer Server IPC round-trips, and reply with [`Request::LocalCopyDone`].
    LocalCopy {
        number: u64,
        spans: Vec<Span>,
        /// When `true` ([`LOCAL_COPY_BACKGROUND`]), run on the engine's background copy lane
        /// (`CopyPriority::Background`, wave-chunked with `driver_gate` yielding) rather than the
        /// latency-critical cutover lane; omitted when `false` for wire compatibility.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        background: bool,
    },
    /// To a borrowing peer Storage Server (version 58): newly committed blocks of a followed
    /// running owner (`Request::Follow`), already retained under the peer's single borrow.
    FollowBatch {
        deployment: String,
        session: u32,
        owner: u64,
        pages: Vec<(u8, u32, Vec<NamedPage>)>,
        /// Refreshed lender rank layouts sent whenever the lender's placed unit runs changed
        /// since [`Response::Following`] or the previous batch ([`FOLLOW_BATCH_RANKS`]); omitted
        /// when unchanged or on connections before version 65.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ranks: Vec<LentRank>,
    },
    /// To a borrowing peer Storage Server (version 58): the followed running owner finished
    /// (`Lend`) or detached; no further [`Event::FollowBatch`] will follow for it.
    FollowEnded {
        deployment: String,
        session: u32,
        owner: u64,
    },
    /// To a peer Transfer Server's fabric watcher ([`FABRIC_IMPORT_CACHE`]): the lender freed the
    /// backing device storages for `handles`. The peer must drop every cached import for these
    /// handles, wait for any in-flight references to drop, flush deferred CUDA releases, and reply
    /// with [`Request::FabricEvicted`] carrying `seq`.
    EvictFabric {
        seq: u64,
        handles: Vec<FabricHandle>,
    },
}

/// A message from a client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientMessage {
    Hello(Hello),
    /// The proof, answering the server's challenge, that a connection from another host holds
    /// its deployment's peer secret ([`Hello::proof`]).
    Proof(Proof),
    Request {
        id: u64,
        request: Request,
    },
}

/// A message from the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerMessage {
    Welcome(Welcome),
    /// The answer to the hello of a connection from another host: the client proves it holds
    /// its deployment's peer secret by its proof of the hello and this fresh `nonce`
    /// ([`ClientMessage::Proof`]), which the server's [`Welcome`] then answers.
    Challenge {
        nonce: [u8; 32],
    },
    Response {
        id: u64,
        response: Response,
    },
    Event(Event),
}

/// The payload of a frame of the Storage Server's protocol: `message` in the workspace's
/// MessagePack codec (`service::msgpack`). Each such frame (`service::frame`) carries the
/// descriptors of the storage its message names.
///
/// # Errors
///
/// Fails with `InvalidInput` when the message does not encode.
pub fn encode<T: Serialize>(message: &T) -> std::io::Result<Vec<u8>> {
    service::msgpack::encode(message)
}

/// The message a frame's payload of the Storage Server's protocol holds ([`encode`]).
///
/// # Errors
///
/// Fails with `InvalidData` when the payload is no encoding of a `T`.
pub fn decode<T: serde::de::DeserializeOwned>(payload: &[u8]) -> std::io::Result<T> {
    service::msgpack::decode(payload)
}

impl service::Message for ClientMessage {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        encode(self)
    }

    fn decode(payload: &[u8]) -> std::io::Result<Self> {
        decode(payload)
    }
}

impl service::Message for ServerMessage {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        encode(self)
    }

    fn decode(payload: &[u8]) -> std::io::Result<Self> {
        decode(payload)
    }
}

/// Compact MessagePack wire codec for bulk `Vec<Key>` protocol fields.
///
/// Encodes `N` 32-byte keys as a single `32 * N`-byte binary blob instead of `N` nested 32-element
/// integer arrays, avoiding per-byte integer deserializations on large `Key` batch frames without
/// changing `Key`'s global `Serialize`/`Deserialize` representation.
mod compact_keys {
    use std::fmt;

    use serde::de::{self, Deserializer, Visitor};
    use serde::ser::{self, Serializer};

    use super::Key;

    const KEY_BYTES: usize = 32;

    pub(super) fn serialize<S>(keys: &[Key], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let total = keys
            .len()
            .checked_mul(KEY_BYTES)
            .ok_or_else(|| ser::Error::custom("key batch byte length overflow"))?;
        let mut bytes = vec![0_u8; total];
        let (chunks, _) = bytes.as_chunks_mut::<KEY_BYTES>();
        for (dst, key) in chunks.iter_mut().zip(keys) {
            *dst = key.0;
        }
        serializer.serialize_bytes(&bytes)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<Key>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct KeysVisitor;

        impl Visitor<'_> for KeysVisitor {
            type Value = Vec<Key>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a contiguous byte block of 32-byte keys")
            }

            fn visit_bytes<E>(self, bytes: &[u8]) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                let (chunks, remainder) = bytes.as_chunks::<KEY_BYTES>();
                if !remainder.is_empty() {
                    return Err(E::invalid_length(
                        bytes.len(),
                        &"a byte length that is a multiple of 32",
                    ));
                }
                let mut keys = Vec::with_capacity(chunks.len());
                keys.extend(chunks.iter().copied().map(Key));
                Ok(keys)
            }
        }

        deserializer.deserialize_bytes(KeysVisitor)
    }
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};
    use service::Versions;

    use super::*;

    fn operator(versions: Versions) -> Hello {
        Hello::new(versions, Role::Operator)
    }

    #[test]
    fn segment_queries_cross_a_server_handover_without_mistaking_an_unknown_tail_for_an_empty_one()
    {
        #[derive(Debug, Serialize, Deserialize, PartialEq)]
        #[serde(rename_all = "snake_case")]
        enum SegmentQuery {
            Segments { region: String },
        }

        let region = "kv".to_owned();
        let plain = SegmentQuery::Segments {
            region: region.clone(),
        };
        let received: Request = decode(&encode(&plain).unwrap()).unwrap();
        assert_eq!(
            received,
            Request::Segments {
                region: region.clone(),
                tail: None
            }
        );

        let query = Request::Segments {
            region,
            tail: Some(TailPages {
                arena: 0,
                groups: vec![crate::runtime::GroupId(0)],
                offsets: vec![0],
            }),
        };
        assert_eq!(
            decode::<SegmentQuery>(&encode(&query).unwrap()).unwrap(),
            plain
        );
        let reply = Response::Segments {
            segments: Vec::new(),
            peer_mapped_units: None,
            sessions: Some(1),
        };
        assert!(matches!(
            reply.into_cached_blocks(),
            Err(crate::Error::Protocol(_))
        ));
        assert!(
            Response::Cached { blocks: Vec::new() }
                .into_cached_blocks()
                .unwrap()
                .is_empty()
        );
    }

    /// A server serves a client in the newest version both windows hold, and states it in the
    /// fewest words: the hello's oldest as `Accepted`, a later one as `Agreed`.
    #[test]
    fn a_server_agrees_on_the_newest_version_both_speak() {
        let server = Versions::new(33, 34);

        let hello = operator(Versions::new(33, 34));
        assert_eq!(hello.agree(server), Ok(34));
        assert_eq!(
            Welcome::of_version(&hello, 34),
            Welcome::Agreed { version: 34 }
        );

        let hello = operator(Versions::new(34, 35));
        assert_eq!(hello.agree(server), Ok(34));
        assert_eq!(Welcome::of_version(&hello, 34), Welcome::Accepted);

        let hello = operator(Versions::one(33));
        assert_eq!(hello.agree(server), Ok(33));
        assert_eq!(Welcome::of_version(&hello, 33), Welcome::Accepted);
    }

    /// A client outside the server's window is refused with the refusal that names both
    /// windows.
    #[test]
    fn a_client_outside_the_window_is_refused_with_both_windows() {
        let refusal = operator(Versions::new(35, 36))
            .agree(Versions::new(33, 34))
            .unwrap_err();
        assert_eq!(
            refusal,
            Refusal::Version(VersionRefusal {
                offered: 35,
                spoken: 34,
                offered_newest: Some(36),
                spoken_oldest: Some(33),
            })
        );
        assert_eq!(
            refusal.to_string(),
            "the client speaks versions 35 to 36 of the storage protocol and the server 33 to \
             34, which share none"
        );
    }

    /// A client reads its welcome's version in its own window: `Accepted` is its oldest, and an
    /// agreement outside its window breaks the protocol.
    #[test]
    fn a_client_speaks_the_version_its_welcome_states() {
        let offered = Versions::new(33, 34);
        assert_eq!(Welcome::Accepted.version(offered), Ok(Some(33)));
        assert_eq!(
            Welcome::Agreed { version: 34 }.version(offered),
            Ok(Some(34))
        );
        assert!(Welcome::Agreed { version: 35 }.version(offered).is_err());
    }

    /// The hello and the refusal as a peer of one version writes and reads them: its hello
    /// states one `version` and no newest, and it reads a refusal's `offered` and `spoken`.
    #[derive(Debug, Serialize, Deserialize)]
    struct SingleHello {
        version: u32,
        role: Role,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum SingleRefusal {
        Version { offered: u32, spoken: u32 },
    }

    /// A peer of one version and a server of a window read each other's hellos and refusals:
    /// the hello of one version is a window of it alone, and the refusal of a window states the
    /// fields a peer of one version reads.
    #[test]
    fn a_peer_of_one_version_reads_the_hello_and_its_refusal() {
        let single = encode(&SingleHello {
            version: 33,
            role: Role::Operator,
        })
        .unwrap();
        let hello: Hello = decode(&single).unwrap();
        assert_eq!(hello.newest, None);
        assert_eq!(hello.agree(Versions::new(33, 34)), Ok(33));
        assert_eq!(Welcome::of_version(&hello, 33), Welcome::Accepted);

        let refusal = operator(Versions::one(32))
            .agree(Versions::new(33, 34))
            .unwrap_err();
        let read: SingleRefusal = decode(&encode(&refusal).unwrap()).unwrap();
        assert_eq!(
            read,
            SingleRefusal::Version {
                offered: 32,
                spoken: 34
            }
        );
    }

    fn synthetic_keys(count: usize) -> Vec<Key> {
        (0..count)
            .map(|i| {
                let mut raw = [0_u8; 32];
                let mut state =
                    (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
                for word in raw.as_chunks_mut::<8>().0 {
                    state = state.wrapping_mul(0x2545_F491_4F6C_DD1D).rotate_left(13) ^ (i as u64);
                    *word = state.to_le_bytes();
                }
                Key(raw)
            })
            .collect()
    }

    /// Bulk `Vec<Key>` wire messages round-trip byte-exactly as compact binary blocks without
    /// altering `Key`'s global serde representation.
    #[test]
    fn compact_key_batches_roundtrip_and_keep_global_key_serde() {
        let sample = synthetic_keys(128);
        let requests = [
            Request::Retain {
                keys: sample.clone(),
                at: vec![Location::Host { numa_node: None }],
            },
            Request::Unretain {
                keys: sample.clone(),
                at: Vec::new(),
            },
            Request::KeepWeights {
                epochs: vec![1, 2],
                cache_keys: sample.clone(),
            },
            Request::Get {
                keys: sample.clone(),
                mode: Mode::Read,
                at: Vec::new(),
            },
            Request::Promote {
                keys: sample.clone(),
            },
            Request::Release {
                keys: sample.clone(),
            },
        ];
        for request in requests {
            let wire = encode(&request).unwrap();
            assert!(
                wire.len() < sample.len() * 32 + 256,
                "expected compact request payload, got {} B for {request:?}",
                wire.len()
            );
            assert_eq!(decode::<Request>(&wire).unwrap(), request);
        }

        // `Key`'s global `Serialize`/`Deserialize` (used by JSON, WAL, and manifests) stays
        // unchanged as a 32-element byte array.
        let global_key = sample[0];
        let json = serde_json::to_string(&global_key).unwrap();
        let expected_json = serde_json::to_string(&global_key.0).unwrap();
        assert_eq!(json, expected_json);
        assert_eq!(serde_json::from_str::<Key>(&json).unwrap(), global_key);
    }

    /// Compact key wire fields reject any binary blob whose byte length is not a multiple of 32
    /// and accept valid multiples (0, 32, 64).
    #[test]
    fn compact_keys_reject_non_multiple_of_32_byte_lengths() {
        use std::io;

        #[derive(Serialize)]
        #[serde(rename_all = "snake_case")]
        enum RawRequest {
            Promote {
                #[serde(with = "serde_bytes")]
                keys: Vec<u8>,
            },
        }

        for bad_len in [1_usize, 15, 31, 33, 63, 65] {
            let req = RawRequest::Promote {
                keys: vec![0xAB; bad_len],
            };
            let err = decode::<Request>(&encode(&req).unwrap()).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        for good_keys in [0_usize, 1, 2] {
            let raw_bytes: Vec<u8> = (0..(good_keys * 32) as u8).collect();
            let req = RawRequest::Promote {
                keys: raw_bytes.clone(),
            };
            let Request::Promote { keys } = decode::<Request>(&encode(&req).unwrap()).unwrap()
            else {
                panic!("expected Request::Promote");
            };
            assert_eq!(keys.len(), good_keys);
            for (i, key) in keys.iter().enumerate() {
                assert_eq!(&key.0[..], &raw_bytes[i * 32..(i + 1) * 32]);
            }
        }
    }

    /// `Request::Expose::fabric_only` is omitted on the wire when `false` and defaults to `false`
    /// when decoded from an older peer's frame without the field, preserving cross-build v66
    /// wire compatibility.
    #[test]
    fn expose_fabric_only_wire_backward_compatibility() {
        #[derive(Serialize)]
        #[serde(rename_all = "snake_case")]
        enum LegacyRequest {
            Expose {
                deployment: String,
                ranges: Vec<Extent>,
                transport: hlse::kv::Transport,
                #[serde(default, skip_serializing_if = "Option::is_none")]
                reader: Option<PeerReader>,
            },
        }

        let ranges = vec![Extent {
            region: Region::Tensor {
                key: Key([0x11; 32]),
                at: Some(Location::Device { gpu: [0x22; 16] }),
            },
            offset: 0,
            bytes: 4096,
        }];
        let legacy = LegacyRequest::Expose {
            deployment: "dep".into(),
            ranges: ranges.clone(),
            transport: hlse::kv::Transport::Nixl,
            reader: None,
        };
        let legacy_wire = encode(&legacy).unwrap();

        let modern_default = Request::Expose {
            deployment: "dep".into(),
            ranges: ranges.clone(),
            transport: hlse::kv::Transport::Nixl,
            reader: None,
            fabric_only: false,
        };
        assert_eq!(encode(&modern_default).unwrap(), legacy_wire);
        assert_eq!(decode::<Request>(&legacy_wire).unwrap(), modern_default);

        let modern_fabric_only = Request::Expose {
            deployment: "dep".into(),
            ranges,
            transport: hlse::kv::Transport::Nixl,
            reader: None,
            fabric_only: true,
        };
        let fabric_wire = encode(&modern_fabric_only).unwrap();
        assert_eq!(decode::<Request>(&fabric_wire).unwrap(), modern_fabric_only);
    }

    /// `LentRank::host_part` is omitted on the wire when `None` and defaults to `None` when
    /// decoded from an older peer's frame without the field, preserving cross-build v66 wire
    /// compatibility.
    #[test]
    fn lent_rank_host_part_wire_backward_compatibility() {
        #[derive(Serialize)]
        struct LegacyLentRank {
            region: String,
            part: u32,
            endpoint: Option<String>,
            runs: Vec<UnitRun>,
            layout: Option<UnitLayout>,
        }

        let legacy = LegacyLentRank {
            region: "kv".into(),
            part: 2,
            endpoint: None,
            runs: Vec::new(),
            layout: None,
        };
        let legacy_wire = encode(&legacy).unwrap();

        let modern_device = LentRank {
            region: "kv".into(),
            part: 2,
            endpoint: None,
            runs: Vec::new(),
            layout: None,
            host_part: None,
        };
        assert_eq!(encode(&modern_device).unwrap(), legacy_wire);
        assert_eq!(decode::<LentRank>(&legacy_wire).unwrap(), modern_device);

        let modern_host = LentRank {
            region: "switch".into(),
            part: 2,
            endpoint: None,
            runs: Vec::new(),
            layout: None,
            host_part: Some("switch".into()),
        };
        let host_wire = encode(&modern_host).unwrap();
        assert_eq!(decode::<LentRank>(&host_wire).unwrap(), modern_host);
    }
}
