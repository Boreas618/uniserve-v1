//! Off-thread execution of blocking Storage Server RPCs for [`super::Local`].
//!
//! Storage operations such as `KeepWeights` (which offloads model weights to host storage) and
//! `Claim` (which restores offloaded weights back to GPUs) can take hundreds of seconds. Running
//! them inline on the leader or member supervision service thread would starve heartbeat renewals
//! past `node_lease / 3` and cause healthy nodes to self-fence and terminate their engines.
//!
//! [`StorageQueue`] moves ownership of [`StorageNode`] to a single worker thread while one storage
//! operation runs, wakes the service thread's `poll(2)` loop via a non-blocking Unix socket pair
//! when it finishes, and serializes any further storage requests in strict FIFO order without
//! introducing a shadow state machine.

use std::collections::VecDeque;
use std::io::Read as _;
use std::os::fd::{AsRawFd as _, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use anyhow::Context as _;
use proto::process::{
    self, PendingExpired, Reply, StorageConfigured, TransfersThrottled, UsageReport, reply,
};

use crate::supervision::claims::StorageNode;
use crate::supervision::gpus::StorageRetention;
use crate::supervision::supervisor::Requester;

/// Cached fast-path metadata mirrored from [`StorageNode`] while it is loaned to the worker
/// thread so non-blocking queries (protocol version publication, default storage settings,
/// deployment name, describe socket lookup) never wait behind an in-flight storage transfer.
pub(super) struct StorageMeta {
    pub(super) deployment: String,
    pub(super) default_settings: proto::process::StorageSettings,
    pub(super) peer_secret: Option<storage::protocol::PeerSecret>,
    pub(super) version: Option<u32>,
    pub(super) current_endpoint: Option<String>,
    pub(super) serving: bool,
    pub(super) socket: Option<PathBuf>,
}

impl StorageMeta {
    pub(super) fn of(claims: &StorageNode) -> Self {
        Self {
            deployment: claims.deployment().to_owned(),
            default_settings: claims.default_storage_settings(),
            peer_secret: claims.current_peer_secret(),
            version: claims.version(),
            current_endpoint: claims.current_endpoint(),
            serving: claims.serving(),
            socket: claims.socket().ok(),
        }
    }

    pub(super) fn refresh(&mut self, claims: &StorageNode) {
        self.default_settings = claims.default_storage_settings();
        if let Some(secret) = claims.current_peer_secret() {
            self.peer_secret = Some(secret);
        }
        self.version = claims.version();
        self.current_endpoint = claims.current_endpoint();
        self.serving = claims.serving();
        if let Ok(socket) = claims.socket() {
            self.socket = Some(socket);
        }
    }
}

/// One serialized storage request awaiting execution on the worker thread.
pub(super) enum QueuedStorage {
    Claim {
        owner: storage::Claimant,
        asker: Requester,
        id: u64,
        claim: process::Claim,
        /// `true` once `StorageNode::admit` already confirmed the server is serving (e.g. from
        /// `awaiting` after `Starting` settled).
        admitted: bool,
    },
    KeepWeights {
        asker: Requester,
        id: u64,
        keep: process::KeepWeights,
    },
    PublishEpochs {
        asker: Requester,
        id: u64,
        publish: process::PublishEpochs,
    },
    GiveUpEpochs {
        asker: Requester,
        id: u64,
        give_up: process::GiveUpEpochs,
    },
    Usage {
        asker: Requester,
        id: u64,
        query: process::UsageQuery,
    },
    ThrottleTransfers {
        asker: Requester,
        id: u64,
        throttle: process::ThrottleTransfers,
    },
    ExpirePending {
        asker: Requester,
        id: u64,
        expire: process::ExpirePending,
    },
    ConfigureStorage {
        asker: Requester,
        id: u64,
        deployment: String,
        settings: storage::Settings,
    },
    Spans {
        asker: Requester,
        id: u64,
        deployment: String,
        since: u64,
        cutoff: u64,
        page_bytes: usize,
    },
    Commit,
}

/// Work dispatched to the off-thread worker with sole ownership of [`StorageNode`].
enum StorageWork {
    Claim {
        owner: storage::Claimant,
        asker: Requester,
        id: u64,
        claim: process::Claim,
        reconcile_if_idle: bool,
    },
    KeepWeights {
        asker: Requester,
        id: u64,
        keep: process::KeepWeights,
    },
    PublishEpochs {
        asker: Requester,
        id: u64,
        publish: process::PublishEpochs,
    },
    GiveUpEpochs {
        asker: Requester,
        id: u64,
        give_up: process::GiveUpEpochs,
    },
    Usage {
        asker: Requester,
        id: u64,
        query: process::UsageQuery,
    },
    ThrottleTransfers {
        asker: Requester,
        id: u64,
        throttle: process::ThrottleTransfers,
    },
    ExpirePending {
        asker: Requester,
        id: u64,
        expire: process::ExpirePending,
    },
    ConfigureStorage {
        asker: Requester,
        id: u64,
        deployment: String,
        settings: storage::Settings,
    },
    Spans {
        asker: Requester,
        id: u64,
        deployment: String,
        since: u64,
        cutoff: u64,
        page_bytes: usize,
    },
    ReconcileRetention,
    Commit,
}

/// Result produced by the storage worker thread and handed back to the service thread.
pub(super) enum StorageOutcome {
    Claimed {
        owner: storage::Claimant,
        asker: Requester,
        claim: Box<process::Claim>,
        reply: Reply,
        succeeded: bool,
        retention: Option<StorageRetention>,
    },
    Replied {
        asker: Requester,
        reply: Reply,
    },
    Spans {
        asker: Requester,
        id: u64,
        since: u64,
        cutoff: u64,
        page_bytes: usize,
        result: anyhow::Result<Vec<service::span::Span>>,
    },
    Reconciled(Option<StorageRetention>),
    Committed,
}

/// Handle to a running off-thread storage worker; joins cleanly on drop so a thread never leaks.
struct BusyWorker {
    thread: Option<std::thread::JoinHandle<(Box<StorageNode>, StorageOutcome)>>,
    /// Non-blocking end of a Unix socket pair; reaches EOF when the worker thread finishes.
    ended: UnixStream,
}

impl BusyWorker {
    fn ended(&self) -> bool {
        let mut byte = [0_u8; 1];
        match (&self.ended).read(&mut byte) {
            Ok(0) => true,
            Ok(_) | Err(_) => false,
        }
    }

    fn join(mut self) -> (Box<StorageNode>, StorageOutcome) {
        let Some(handle) = self.thread.take() else {
            unreachable!("BusyWorker always holds a JoinHandle");
        };
        match handle.join() {
            Ok(done) => done,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

impl Drop for BusyWorker {
    fn drop(&mut self) {
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Ownership state of [`StorageNode`]: either held directly by the service thread or loaned to a
/// single worker thread executing one [`StorageWork`] item.
enum StorageSlot {
    Idle(Box<StorageNode>),
    Busy(BusyWorker),
    /// Transient placeholder only during the non-panicking `std::mem::replace` swap into `Busy`.
    Swapping,
}

impl StorageSlot {
    fn worker_ended(&self) -> bool {
        matches!(self, Self::Busy(worker) if worker.ended())
    }

    fn take_completed(&mut self) -> Option<StorageOutcome> {
        if !self.worker_ended() {
            return None;
        }
        let Self::Busy(worker) = std::mem::replace(self, Self::Swapping) else {
            unreachable!("worker_ended only returns true for Busy");
        };
        let (claims, outcome) = worker.join();
        *self = Self::Idle(claims);
        Some(outcome)
    }

    /// Blocks the current thread until any in-flight worker completes and returns [`StorageNode`]
    /// to [`Self::Idle`]. Only used when transitioning out of the service loop (e.g. member
    /// switchover / commit while `renewal::beating` keeps heartbeats alive on the service thread).
    fn finish_blocking(&mut self) -> Option<StorageOutcome> {
        if !matches!(self, Self::Busy(_)) {
            return None;
        }
        let Self::Busy(worker) = std::mem::replace(self, Self::Swapping) else {
            unreachable!("checked Busy above");
        };
        let (claims, outcome) = worker.join();
        *self = Self::Idle(claims);
        Some(outcome)
    }
}

/// Manages off-thread storage execution, FIFO queuing, and metadata mirroring for [`super::Local`].
pub(super) struct StorageQueue {
    slot: StorageSlot,
    meta: StorageMeta,
    queue: VecDeque<QueuedStorage>,
    reconcile_pending: bool,
    deferred_stopping: bool,
}

impl StorageQueue {
    pub(super) fn new(claims: StorageNode) -> Self {
        let meta = StorageMeta::of(&claims);
        Self {
            slot: StorageSlot::Idle(Box::new(claims)),
            meta,
            queue: VecDeque::new(),
            reconcile_pending: false,
            deferred_stopping: false,
        }
    }

    pub(super) fn is_idle(&self) -> bool {
        matches!(self.slot, StorageSlot::Idle(_)) && self.queue.is_empty()
    }

    pub(super) fn is_worker_busy(&self) -> bool {
        matches!(self.slot, StorageSlot::Busy(_))
    }

    pub(super) fn meta(&self) -> &StorageMeta {
        &self.meta
    }

    pub(super) fn claims_mut(&mut self) -> Option<&mut StorageNode> {
        match &mut self.slot {
            StorageSlot::Idle(claims) => Some(claims),
            StorageSlot::Busy(_) | StorageSlot::Swapping => None,
        }
    }

    pub(super) fn refresh_meta(&mut self) {
        if let StorageSlot::Idle(claims) = &self.slot {
            self.meta.refresh(claims);
        }
    }

    /// Returns the deployment's peer secret, generating it if not yet issued even while the
    /// storage worker is busy.
    pub(super) fn peer_secret(&mut self) -> anyhow::Result<storage::protocol::PeerSecret> {
        if let Some(claims) = self.claims_mut() {
            let secret = claims.peer_secret()?;
            self.meta.peer_secret = Some(secret);
            return Ok(secret);
        }
        if let Some(secret) = self.meta.peer_secret {
            return Ok(secret);
        }
        let mut secret = [0_u8; 32];
        let filled = rustix::rand::getrandom(&mut secret, rustix::rand::GetRandomFlags::empty())
            .context("drawing the deployment's peer secret")?;
        anyhow::ensure!(
            filled == secret.len(),
            "the kernel gave {filled} of the peer secret's 32 random bytes"
        );
        let secret = storage::protocol::PeerSecret(secret);
        self.meta.peer_secret = Some(secret);
        Ok(secret)
    }

    pub(super) fn begin_stopping(&mut self) {
        self.deferred_stopping = true;
        if let Some(claims) = self.claims_mut() {
            claims.begin_stopping();
            self.deferred_stopping = false;
        }
    }

    pub(super) fn enqueue(&mut self, op: QueuedStorage) {
        self.queue.push_back(op);
    }

    pub(super) fn enqueue_front(&mut self, op: QueuedStorage) {
        self.queue.push_front(op);
    }

    pub(super) fn request_reconcile(&mut self) {
        self.reconcile_pending = true;
    }

    pub(super) fn descriptor(&self) -> Option<RawFd> {
        match &self.slot {
            StorageSlot::Idle(claims) => claims.descriptor(),
            StorageSlot::Busy(worker) => Some(worker.ended.as_raw_fd()),
            StorageSlot::Swapping => None,
        }
    }

    /// Collects the completed off-thread storage operation if finished, refreshing cached
    /// metadata and applying any deferred `begin_stopping`.
    pub(super) fn take_completed(&mut self) -> Option<StorageOutcome> {
        let outcome = self.slot.take_completed()?;
        self.on_returned_idle();
        Some(outcome)
    }

    /// Waits for an in-flight worker to return [`StorageNode`] to idle.
    pub(super) fn finish_blocking(&mut self) -> Option<StorageOutcome> {
        let outcome = self.slot.finish_blocking()?;
        self.on_returned_idle();
        Some(outcome)
    }

    fn on_returned_idle(&mut self) {
        if let StorageSlot::Idle(claims) = &mut self.slot {
            if self.deferred_stopping {
                claims.begin_stopping();
                self.deferred_stopping = false;
            }
            self.meta.refresh(claims);
        }
    }

    /// Advances the FIFO queue while the worker slot is idle.
    ///
    /// Returns any immediate outcomes (for example, a `Claim` that failed `admit()` or needs to
    /// wait in `awaiting` while `"storage-start"` runs) without blocking the service thread.
    pub(super) fn pump(
        &mut self,
        awaiting: &mut Vec<(storage::Claimant, Requester, u64, process::Claim)>,
        has_idle_retained_gpus: bool,
    ) -> Vec<(Requester, Reply)> {
        let mut immediate = Vec::new();
        while matches!(self.slot, StorageSlot::Idle(_)) {
            let Some(op) = self.queue.pop_front() else {
                if self.reconcile_pending {
                    self.reconcile_pending = false;
                    if let Err(error) = self.spawn_worker(StorageWork::ReconcileRetention) {
                        tracing::warn!(
                            %error,
                            "spawning storage retention reconcile worker failed"
                        );
                    }
                }
                break;
            };
            match op {
                QueuedStorage::Claim {
                    owner,
                    asker,
                    id,
                    claim,
                    admitted,
                } => {
                    if !admitted {
                        let Some(claims) = self.claims_mut() else {
                            unreachable!("slot checked Idle");
                        };
                        let admitted_res = claims.admit(&claim);
                        self.refresh_meta();
                        match admitted_res {
                            Ok(true) => {}
                            Ok(false) => {
                                awaiting.push((owner, asker, id, claim));
                                continue;
                            }
                            Err(error) => {
                                immediate.push((
                                    asker,
                                    Reply {
                                        id,
                                        error: format!("{error:#}"),
                                        ..Reply::default()
                                    },
                                ));
                                continue;
                            }
                        }
                    }
                    if let Err(error) = self.spawn_worker(StorageWork::Claim {
                        owner,
                        asker,
                        id,
                        claim,
                        reconcile_if_idle: has_idle_retained_gpus,
                    }) {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::KeepWeights { asker, id, keep } => {
                    if let Err(error) =
                        self.spawn_worker(StorageWork::KeepWeights { asker, id, keep })
                    {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::PublishEpochs { asker, id, publish } => {
                    if let Err(error) =
                        self.spawn_worker(StorageWork::PublishEpochs { asker, id, publish })
                    {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::GiveUpEpochs { asker, id, give_up } => {
                    if let Err(error) =
                        self.spawn_worker(StorageWork::GiveUpEpochs { asker, id, give_up })
                    {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::Usage { asker, id, query } => {
                    if let Err(error) = self.spawn_worker(StorageWork::Usage { asker, id, query }) {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::ThrottleTransfers {
                    asker,
                    id,
                    throttle,
                } => {
                    if let Err(error) = self.spawn_worker(StorageWork::ThrottleTransfers {
                        asker,
                        id,
                        throttle,
                    }) {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::ExpirePending { asker, id, expire } => {
                    if let Err(error) =
                        self.spawn_worker(StorageWork::ExpirePending { asker, id, expire })
                    {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::ConfigureStorage {
                    asker,
                    id,
                    deployment,
                    settings,
                } => {
                    if let Err(error) = self.spawn_worker(StorageWork::ConfigureStorage {
                        asker,
                        id,
                        deployment,
                        settings,
                    }) {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::Spans {
                    asker,
                    id,
                    deployment,
                    since,
                    cutoff,
                    page_bytes,
                } => {
                    if let Err(error) = self.spawn_worker(StorageWork::Spans {
                        asker,
                        id,
                        deployment,
                        since,
                        cutoff,
                        page_bytes,
                    }) {
                        immediate.push((
                            asker,
                            Reply {
                                id,
                                error: format!("{error:#}"),
                                ..Reply::default()
                            },
                        ));
                    }
                }
                QueuedStorage::Commit => {
                    if let Err(error) = self.spawn_worker(StorageWork::Commit) {
                        tracing::warn!(%error, "spawning storage commit worker failed");
                    }
                }
            }
        }
        immediate
    }

    fn spawn_worker(&mut self, work: StorageWork) -> anyhow::Result<()> {
        let (ended, signal) =
            UnixStream::pair().context("making the storage worker's wake pair")?;
        ended
            .set_nonblocking(true)
            .context("making the storage worker's wake pair non-blocking")?;
        let StorageSlot::Idle(claims) = std::mem::replace(&mut self.slot, StorageSlot::Swapping)
        else {
            unreachable!("spawn_worker called while storage slot is not Idle");
        };
        let handoff = std::sync::Arc::new(std::sync::Mutex::new(Some(claims)));
        let worker_handoff = std::sync::Arc::clone(&handoff);
        let spawned = std::thread::Builder::new()
            .name("storage-op".to_owned())
            .spawn(move || {
                // Dropped last as the worker finishes so `ended` reaches EOF and wakes `poll(2)`.
                let _signal = signal;
                let Some(mut claims) = ::service::lock(&worker_handoff).take() else {
                    unreachable!("storage worker handoff slot populated before spawn");
                };
                let outcome = execute_work(&mut claims, work);
                (claims, outcome)
            });
        match spawned {
            Ok(thread) => {
                self.slot = StorageSlot::Busy(BusyWorker {
                    thread: Some(thread),
                    ended,
                });
                Ok(())
            }
            Err(error) => {
                let Some(claims) = ::service::lock(&handoff).take() else {
                    unreachable!("storage worker handoff slot intact after failed spawn");
                };
                self.slot = StorageSlot::Idle(claims);
                Err(anyhow::Error::new(error).context("starting the storage operation thread"))
            }
        }
    }
}

fn execute_work(claims: &mut StorageNode, work: StorageWork) -> StorageOutcome {
    match work {
        StorageWork::Claim {
            owner,
            asker,
            id,
            claim,
            reconcile_if_idle,
        } => {
            let opening_claim = !claims.has_claim();
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            let (succeeded, retention) = match claims.claim(owner, &claim) {
                Ok(claimed) => {
                    let retention = if opening_claim || reconcile_if_idle {
                        claims.retained_storage()
                    } else {
                        None
                    };
                    reply.kind = Some(reply::Kind::Claimed(claimed));
                    (true, retention)
                }
                Err(error) => {
                    let retention = claims.retained_storage();
                    reply.error = format!("{error:#}");
                    (false, retention)
                }
            };
            StorageOutcome::Claimed {
                owner,
                asker,
                claim: Box::new(claim),
                reply,
                succeeded,
                retention,
            }
        }
        StorageWork::KeepWeights { asker, id, keep } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.keep_weights(
                &keep.deployment,
                &keep.epochs,
                keep.to_host,
                &keep.cache_keys,
            ) {
                Ok(kept) => reply.kind = Some(reply::Kind::WeightsKept(kept)),
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::PublishEpochs { asker, id, publish } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.publish_epochs(&publish.deployment, &publish.epochs) {
                Ok(()) => {
                    reply.kind = Some(reply::Kind::EpochsPublished(
                        proto::process::EpochsPublished {},
                    ));
                }
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::GiveUpEpochs { asker, id, give_up } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.give_up_epochs(&give_up.deployment, &give_up.epochs) {
                Ok(given_up) => {
                    reply.kind = Some(reply::Kind::EpochsGivenUp(proto::process::EpochsGivenUp {
                        given_up,
                    }));
                }
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::Usage { asker, id, query } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.usage(&query.deployment) {
                Ok(usage) => {
                    let devices = if query.devices {
                        super::gpu_memory(&usage.quotas)
                    } else {
                        Vec::new()
                    };
                    match storage::protocol::encode(&usage) {
                        Ok(usage) => {
                            reply.kind = Some(reply::Kind::Usage(UsageReport { usage, devices }));
                        }
                        Err(error) => reply.error = format!("{error:#}"),
                    }
                }
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::ThrottleTransfers {
            asker,
            id,
            throttle,
        } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.throttle(&throttle.deployment, throttle.halve) {
                Ok(()) => {
                    reply.kind = Some(reply::Kind::TransfersThrottled(TransfersThrottled {}));
                }
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::ExpirePending { asker, id, expire } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.expire_pending(&expire.deployment, expire.epoch) {
                Ok(expired) => {
                    reply.kind = Some(reply::Kind::PendingExpired(PendingExpired { expired }));
                }
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::ConfigureStorage {
            asker,
            id,
            deployment,
            settings,
        } => {
            let mut reply = Reply {
                id,
                ..Reply::default()
            };
            match claims.configure(&deployment, settings) {
                Ok(()) => {
                    reply.kind = Some(reply::Kind::StorageConfigured(StorageConfigured {}));
                }
                Err(error) => reply.error = format!("{error:#}"),
            }
            StorageOutcome::Replied { asker, reply }
        }
        StorageWork::Spans {
            asker,
            id,
            deployment,
            since,
            cutoff,
            page_bytes,
        } => {
            let result = claims.spans(&deployment, since);
            StorageOutcome::Spans {
                asker,
                id,
                since,
                cutoff,
                page_bytes,
                result,
            }
        }
        StorageWork::ReconcileRetention => StorageOutcome::Reconciled(claims.retained_storage()),
        StorageWork::Commit => {
            claims.commit();
            StorageOutcome::Committed
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// Enqueuing multiple storage RPCs (`KeepWeights` followed by `Usage`) runs each off the
    /// service thread, exposes a wakeable poll descriptor while busy, and settles replies in
    /// strict FIFO arrival order without blocking the caller.
    #[test]
    fn storage_queue_executes_off_thread_in_fifo_order_with_poll_wake() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = ::service::RuntimeDirectory::within(dir.path()).unwrap();
        let claims = StorageNode::new(
            runtime,
            "dep".to_owned(),
            "leader".to_owned(),
            false,
            None,
            storage::Settings::default(),
        );
        let mut queue = StorageQueue::new(claims);
        assert!(queue.is_idle());

        let mut awaiting = Vec::new();
        queue.enqueue(QueuedStorage::KeepWeights {
            asker: Requester::Updater,
            id: 101,
            keep: process::KeepWeights {
                host: "leader".to_owned(),
                deployment: "dep".to_owned(),
                epochs: vec![1],
                to_host: true,
                cache_keys: Vec::new(),
            },
        });
        queue.enqueue(QueuedStorage::Usage {
            asker: Requester::Updater,
            id: 102,
            query: process::UsageQuery {
                host: "leader".to_owned(),
                deployment: "dep".to_owned(),
                devices: false,
            },
        });

        let immediate = queue.pump(&mut awaiting, false);
        assert!(immediate.is_empty());
        assert!(!queue.is_idle());
        assert!(queue.is_worker_busy());
        assert_eq!(queue.meta().deployment, "dep");

        let mut completed_ids = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !queue.is_idle() {
            assert!(
                std::time::Instant::now() < deadline,
                "storage queue did not drain within 5s"
            );
            if let Some(fd) = queue.descriptor() {
                let mut fds = [::service::readable_fd(fd)];
                ::service::wait_ready(&mut fds, Some(Duration::from_secs(1))).unwrap();
            }
            if let Some(StorageOutcome::Replied { reply, .. }) = queue.take_completed() {
                completed_ids.push(reply.id);
            }
            let more = queue.pump(&mut awaiting, false);
            assert!(more.is_empty());
        }
        assert_eq!(completed_ids, vec![101, 102]);
        assert!(queue.is_idle());
    }
}
