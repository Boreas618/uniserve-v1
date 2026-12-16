//! Coordination between the authoritative ledger, buffer-pool sessions, host-region parts,
//! Transfer Server allocations/tasks, and delegated same-PID local copies.

use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Allocation, Claim, ErrorKind, Event, Key, Location, Priority, RemoteTaskKind, Response,
    StorageRecord, TaskStatus,
};
use hlse_core::device_storage::Refusal as LedgerRefusal;

use super::connections::{Attachment, StepQueue};
use super::kv_storage::{self, Task};
use super::ledger::{Answer, Backing, Input, refused};
use super::transfers::PendingLocalCopy;
use super::{Handling, Server, StorageId, sessions, tensors, transfers};
use crate::control::{invalid, resource};
use crate::{ClientId, memory};

impl Server {
    /// See [`::storage::protocol::Request::Open`], from the local head `id` of `epoch` of
    /// `deployment`, the main process of the engine of launch `generation`, stating `claim`. The
    /// ledger opens the session only under the deployment's current claim, for an epoch the claim
    /// holds, while no session of the engine is open or closing; the buffer pool then takes the
    /// layout, and a pool that refuses it leaves no session open. The connection that opens the
    /// session owns it from then on ([`sessions::Sessions::open_pool`]).
    pub(super) fn open_session(
        &mut self,
        id: ClientId,
        (deployment, epoch, generation): (&str, u64, u64),
        claim: Option<Claim>,
        layout: &::storage::runtime::Open,
    ) -> Result<Handling, (ErrorKind, String)> {
        let open = match self.take(Input::OpenSession {
            head: id,
            epoch,
            generation,
            token: tensors::stated(claim),
        }) {
            Answer::Open(open) => open,
            Answer::Refused(LedgerRefusal::StaleClaim) if claim.is_none() => {
                return Err(invalid(&format!(
                    "a head of {deployment} that states no claim reaches no session: a session \
                     opens only under the deployment's current claim"
                )));
            }
            Answer::Refused(LedgerRefusal::StaleClaim | LedgerRefusal::UnheldEpoch) => {
                return Err(invalid(&format!(
                    "a head of epoch {epoch} of {deployment} states no current claim of the \
                     deployment that holds the epoch"
                )));
            }
            Answer::Refused(LedgerRefusal::SessionOpen) => {
                return Err((
                    ErrorKind::Held,
                    format!(
                        "the session of engine {generation} of epoch {epoch} of {deployment} is \
                         open, or its engine's processes have not left yet"
                    ),
                ));
            }
            Answer::Refused(reason) => {
                return Err(refused(
                    reason,
                    &format!("opening a session of {deployment}"),
                ));
            }
            _ => {
                return Err(invalid(
                    "opening a session: the server's ledger gave no answer",
                ));
            }
        };
        match self
            .sessions
            .open_pool(id, (deployment, epoch, generation), layout)
        {
            Ok(handling) => Ok(handling),
            Err(refusal) => {
                self.report(open.refused());
                Err(refusal)
            }
        }
    }

    /// Refuses a head's session request unless the head states `deployment`'s current claim and
    /// `epoch` is an epoch the claim holds. The token is the server's own, issued to the claim's
    /// holder, which passes it only to the processes it launches: a process that names the
    /// deployment in its hello without it grows and places nothing of the deployment's buffer
    /// pool.
    pub(super) fn session_claim(
        &self,
        deployment: &str,
        epoch: u64,
        claim: Option<Claim>,
    ) -> Result<(), (ErrorKind, String)> {
        let Some(claim) = claim else {
            return Err(invalid(&format!(
                "a head of {deployment} that states no claim reaches no session: a session \
                 opens only under the deployment's current claim"
            )));
        };
        if !self.holds(deployment, epoch, claim) {
            return Err(invalid(&format!(
                "a head of epoch {epoch} of {deployment} states no current claim of the \
                 deployment that holds the epoch"
            )));
        }
        Ok(())
    }

    /// Resolves rank `rank`'s part of the host region `region` of `deployment` to its storage id
    /// and byte size for transfer span resolution.
    pub(super) fn resolve_part_storage(
        &self,
        deployment: &str,
        region: &str,
        rank: u32,
    ) -> Option<(StorageId, u64)> {
        let storage = self.sessions.part_storage_id(deployment, region, rank)?;
        let entry = self.store.storage(&storage)?;
        Some((storage, entry.record.bytes))
    }

    /// Dispatches a Transfer Server progress or completion report to its owner and records
    /// completion in the server trace.
    pub(super) fn on_transfer_progress(
        &mut self,
        task: u64,
        owner: transfers::Owner,
        bytes: u64,
        end: Option<TaskStatus>,
    ) {
        let finished = end.is_some();
        match (owner, end) {
            (transfers::Owner::Client { id: client, .. }, Some(status)) => {
                let ended = Event::TaskEnded {
                    task,
                    bytes,
                    status,
                };
                self.connections.push_event(client, ended, Vec::new());
            }
            (transfers::Owner::Client { id: client, .. }, None) => {
                self.connections.push_event(
                    client,
                    Event::TaskProgress { task, bytes },
                    Vec::new(),
                );
            }
            (transfers::Owner::Move { number, index }, Some(status)) => {
                self.moved(number, index, &status);
            }
            (transfers::Owner::Derive { number }, Some(status)) => {
                self.derived(number, &status);
            }
            (transfers::Owner::Pool { number }, Some(status)) => {
                if let TaskStatus::Failed { failure, message } = &status {
                    tracing::warn!(task, ?failure, %message, "a buffer pool's transfer task failed");
                }
                let pid = self.transfers.process.pid();
                self.sessions.transfer_ended(number, &status, pid);
            }
            (transfers::Owner::Timing { started, storages }, Some(status)) => {
                self.task_timed(started, storages, &status);
            }
            (
                transfers::Owner::Move { .. }
                | transfers::Owner::Derive { .. }
                | transfers::Owner::Pool { .. }
                | transfers::Owner::Timing { .. },
                None,
            ) => {}
        }
        if finished {
            self.traced(|_| serde_json::json!({ "kind": "task_end", "task": task }));
        }
    }

    /// Dispatches the failed end of a transfer task whose Transfer Server exited.
    pub(super) fn on_transfer_lost_ended(
        &mut self,
        task: u64,
        owner: transfers::Owner,
        bytes: u64,
        failed: TaskStatus,
    ) {
        match owner {
            transfers::Owner::Client { id: client, .. } => {
                self.connections.push_event(
                    client,
                    Event::TaskEnded {
                        task,
                        bytes,
                        status: failed,
                    },
                    Vec::new(),
                );
            }
            transfers::Owner::Move { number, index } => self.moved(number, index, &failed),
            transfers::Owner::Derive { number } => self.derived(number, &failed),
            transfers::Owner::Pool { number } => self.sessions.end_pool_task(number, false),
            transfers::Owner::Timing { started, storages } => {
                self.task_timed(started, storages, &failed);
            }
        }
    }

    /// See [`::storage::protocol::Request::HostPart`], from a current worker of `deployment`. A
    /// rank's part of a host region lives with its deployment's buffer pool, outside the ledger:
    /// its number is one of the range the ledger never reaches ([`super::ledger::PARTS`]).
    pub(super) fn host_part(
        &mut self,
        deployment: &str,
        (region, part): (&str, u32),
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let deployment = deployment.to_owned();
        let limit = match self
            .sessions
            .check_host_part(&deployment, (region, part), bytes)?
        {
            Ok((limit, storage)) => {
                return Ok(Handling::Response(
                    Response::HostPart { units: limit },
                    vec![Attachment::Storage(storage)],
                ));
            }
            Err(limit) => limit,
        };
        // The part's backing spans the region's whole address range; the host memory it promises
        // is the region's active prefix, which the host allocates as it is written.
        let total = u64::from(limit) * bytes;
        let promised = u64::from(
            self.sessions
                .promised_units(&deployment, region)
                .unwrap_or(limit),
        ) * bytes;
        if let Err(refusal) = self.admit_host(promised) {
            self.sessions
                .mark_host_admission_failed(&deployment, region);
            return Err(refusal);
        }
        let (descriptor, _) =
            memory::shared_memory("hlse-host-region", total, numa_node, false).map_err(resource)?;
        let storage = self.store.alloc_part(Backing {
            record: StorageRecord {
                location: Location::Host { numa_node },
                bytes: total,
                segment: None,
                fabric: None,
            },
            descriptor,
        });
        self.sessions
            .insert_host_part(&deployment, (region, part), storage, bytes);
        self.offer_parts();
        tracing::info!(
            deployment,
            region,
            part,
            bytes = total,
            "created a part of a host region"
        );
        Ok(Handling::Response(
            Response::HostPart { units: limit },
            vec![Attachment::Storage(storage)],
        ))
    }

    /// Releases the parts of a retired host region, each `(storage, pool)`: the server hands
    /// every retired host `memfd` descriptor to the background closer thread so kernel
    /// `shmem_evict_inode` reclamation never stalls `Server::turn`, the Transfer Server unmaps it
    /// once no task copies it, and the connector unmaps its pool of pages once it runs no task on
    /// it. The memory returns to the host once the engines that mapped a part have let go of it
    /// too.
    pub(super) fn release_host_parts(&mut self, parts: Vec<(StorageId, u64)>) {
        for (storage, pool) in parts {
            if let Some(backing) = self.store.remove_backing(&storage) {
                self.close_host_fd_async(backing.descriptor);
            }
            self.allocation_released(Allocation::Storage { storage });
            // Host memory: nothing waits for the Transfer Server's unmap of it.
            self.mapped_freed(storage);
            if let Some((connector, event)) = self.kv_storage.release(pool) {
                self.connections.push_event(connector, event, Vec::new());
            }
        }
    }

    /// Sends a retired host `memfd` descriptor to the server's background closer thread, falling
    /// back to synchronous drop if the thread cannot be spawned.
    fn close_host_fd_async(&mut self, descriptor: std::os::fd::OwnedFd) {
        let descriptor = match &mut self.host_fd_closer {
            Some(closer) => match closer.send(descriptor) {
                Ok(()) => return,
                Err(descriptor) => descriptor,
            },
            None => descriptor,
        };
        if let Some(closer) = super::HostFdCloser::spawn(descriptor) {
            self.host_fd_closer = Some(closer);
        }
    }

    /// Frees the storages the ledger released: their descriptors close, and the Transfer Server
    /// lets go of each it holds, the allocation it was given once no task copies it and the
    /// creating handle of each it recorded a fabric handle of. A storage the Transfer Server
    /// holds is released only once it reports nothing of it left ([`Self::storage_released`]),
    /// so the request that freed it is responded when its memory has left the GPU.
    pub(super) fn release_storages(&mut self, storages: &[StorageId]) {
        for storage in storages {
            if let Some(backing) = self.store.remove_backing(storage) {
                let device_release = match backing.record.location {
                    Location::Device { gpu } => self
                        .store
                        .names
                        .find_gpu(&gpu)
                        .map(|loc| (loc, backing.record.bytes)),
                    Location::Host { .. } => None,
                };
                if self.storage_freed(*storage, backing.record.fabric.is_some()) {
                    self.storage_released(*storage, device_release);
                }
                if let Some((loc, _)) = device_release {
                    self.reclaim.note_freed_gpu(loc);
                }
            }
        }
    }

    /// The session of `engine` closes in its buffer pool ([`sessions::Sessions::close_engine`]);
    /// the host regions it alone named become unnamed, and keep their parts until new host
    /// storage needs their memory ([`Self::admit_host`]). Its epoch, if a claim retired it
    /// meanwhile, is no longer live: what it left in the pool's tables leaves them.
    pub(super) fn close_engine(&mut self, engine: &sessions::Engine) {
        let released = self.sessions.close_engine(engine);
        self.release_host_parts(released);
        self.reclaim_segments(&engine.0);
    }

    /// Withdraws from `deployment`'s buffer pool every table entry that nothing live holds, as
    /// the ledger records who holds what ([`Self::segment_holders`],
    /// [`sessions::Sessions::reclaim`]), so a later session of the layout finds only the entries
    /// a live epoch granted or holds storage for.
    pub(super) fn reclaim_segments(&mut self, deployment: &str) {
        let holders = self.segment_holders(deployment);
        self.sessions.reclaim(deployment, holders);
    }

    /// Gives the connector every part of a host region it does not map yet.
    pub(super) fn offer_parts(&mut self) {
        let Some(connector) = self.kv_storage.client() else {
            return;
        };
        let kv_storage = &mut self.kv_storage;
        let to_offer = self
            .sessions
            .unoffered_parts(|pool| kv_storage.mark_offered(pool));
        for (pool, shape, limit, storage) in to_offer {
            self.connections.push_event(
                connector,
                Event::Pool {
                    pool,
                    shape,
                    slots: u64::from(limit),
                },
                vec![Attachment::Storage(storage)],
            );
        }
    }

    /// See [`::storage::protocol::Request::Pages`], from the head `id` of `deployment`, which
    /// runs a task of its buffer pool on another host.
    pub(super) fn pages_for(
        &mut self,
        id: ClientId,
        deployment: &str,
        (region, part): (&str, u32),
        pages: &[(Key, u32)],
        upload: bool,
        token: Option<[u8; 16]>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Some(tok) = token
            && self.connections.clients[&id]
                .cancelled_tokens
                .contains(&tok)
        {
            return Err(invalid(
                "a remote pages submission token already confirmed stopped cannot start",
            ));
        }
        if !self.kv_storage.is_connected() {
            return Err((
                ErrorKind::Unavailable,
                "no connector is connected".to_owned(),
            ));
        }
        let pool = self
            .sessions
            .pages_pool(deployment, (region, part), pages)?;
        self.offer_parts();
        let task = self.assign(Task {
            owner: kv_storage::Owner::Client(id),
            pool,
            pages: pages.to_vec(),
            upload,
            deployment: Some(deployment.to_owned()),
            token,
        });
        Ok(Handling::Response(Response::Submitted { task }, Vec::new()))
    }

    /// See [`::storage::protocol::Request::ConfirmStopped`]: queries whether a remote transfer or
    /// connector pages task of `deployment` identified by `(task, token)` has provably stopped on
    /// this host.
    pub(super) fn confirm_stopped(
        &mut self,
        deployment: &str,
        kind: RemoteTaskKind,
        task: Option<u64>,
        token: Option<[u8; 16]>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let stopped = match kind {
            RemoteTaskKind::Transfer => self.confirm_stopped_transfer(deployment, task, token),
            RemoteTaskKind::Pages => self.kv_storage.confirm_stopped(deployment, task, token),
        };
        // A task number proves that the peer already accepted the submission. Without
        // one, a delayed request can still be in an authenticated head's input queue.
        // The sender submits once, so connections established later cannot carry it.
        if stopped
            && task.is_none()
            && let Some(token) = token
        {
            for client in self.connections.clients.values_mut() {
                if client.pid == 0
                    && matches!(&client.role, Some(storage::protocol::Role::Head { deployment: name, .. }) if name == deployment)
                {
                    client.cancelled_tokens.insert(token);
                }
            }
        }
        Ok(Handling::ok(Response::TaskStopped { stopped }))
    }

    /// Runs all notices waiting from the buffer pool's thread and its remote helpers.
    ///
    /// Copy-manifest planning runs off the main loop on the buffer-pool thread (`Pools::plan_import`)
    /// and peer calibration runs on helper threads (`measure_peer_at`), so every notice arriving
    /// here performs only lightweight main-loop state transitions and drains immediately.
    pub(super) fn take_notices(&mut self) {
        for notice in self.sessions.take_notices() {
            self.dispatch_notice(notice);
        }
    }

    /// Prepares and dispatches one buffer-pool or helper notice on the server's main loop.
    fn dispatch_notice(&mut self, notice: sessions::Pending) {
        let connector_connected = self.kv_storage.is_connected();
        let calibration = self.transfers.calibration_arc();
        let port = self.connections.tcp_port();
        match self
            .sessions
            .prepare_notice(notice, connector_connected, &calibration, port)
        {
            None => {}
            Some(sessions::Dispatch::ReclaimSegments(deployment)) => {
                self.reclaim_segments(&deployment);
            }
            Some(sessions::Dispatch::CancelTransfer(number)) => {
                self.cancel_pool_transfer(number);
            }
            Some(sessions::Dispatch::Release(parts)) => self.release_host_parts(parts),
            Some(sessions::Dispatch::PeerWeights {
                client,
                request,
                result,
            }) => self.finish_peer_weights(client, request, result),
            Some(sessions::Dispatch::PoolReply {
                client,
                request,
                response,
            }) => {
                self.sessions.note_pool_query_finished();
                self.respond(client, request, response, &[]);
                self.send_events();
                self.connections.clear_held(client);
                if self.has_active_local_imports() {
                    while self.serve_one(client, true) == StepQueue::Continued {}
                } else {
                    self.serve_queue(client);
                }
            }
            Some(sessions::Dispatch::RegionCapLifted { engine }) => {
                self.notify_region_cap_lifted(&engine);
            }
            Some(sessions::Dispatch::PeerEvent { peer, mut event }) => {
                if let ::storage::protocol::Event::FollowBatch { ref mut ranks, .. } = event
                    && self.connections.version(peer) < ::storage::protocol::FOLLOW_BATCH_RANKS
                {
                    ranks.clear();
                }
                self.connections.push_event(peer, event, Vec::new());
                self.send_events();
            }
            Some(sessions::Dispatch::Pages {
                number,
                upload,
                local,
            }) => {
                self.offer_parts();
                for (pool, pages, keys) in local {
                    self.assign(Task {
                        owner: kv_storage::Owner::Pool { number, keys },
                        pool,
                        pages,
                        upload,
                        deployment: None,
                        token: None,
                    });
                }
            }
            Some(sessions::Dispatch::Transfer {
                session,
                number,
                priority,
                local,
                remote,
                local_heads,
            }) => {
                if let Some(spans) = local {
                    let background = matches!(priority, Priority::Warming | Priority::Background);
                    if let Some((dst_head, lender_head)) = local_heads
                        && self.can_delegate_local_copy(dst_head, lender_head, &spans, background)
                    {
                        self.transfers.in_flight.local_copies.insert(
                            number,
                            PendingLocalCopy {
                                head: dst_head,
                                session: session.clone(),
                                priority,
                                spans: spans.clone(),
                            },
                        );
                        self.connections.push_event(
                            dst_head,
                            Event::LocalCopy {
                                number,
                                spans,
                                background,
                            },
                            Vec::new(),
                        );
                        let port = self.connections.tcp_port();
                        self.sessions.finish_transfer_start(
                            session,
                            number,
                            priority,
                            Ok(()),
                            remote,
                            port,
                        );
                        // Flush `Event::LocalCopy` onto `dst_head`'s Unix socket immediately
                        // rather than waiting for the rest of the notice batch, and pump any
                        // ready high-priority completions (such as `LocalCopyDone`) on it.
                        self.send_events();
                        let flush_failed = self
                            .connections
                            .clients
                            .get_mut(&dst_head)
                            .is_some_and(|client| client.connection.try_flush().is_err());
                        if flush_failed {
                            self.disconnect(dst_head);
                        } else if self.switching.is_none() {
                            self.read(dst_head);
                            while self.serve_one(dst_head, true) == StepQueue::Continued {}
                        }
                        return;
                    }
                    if self.transfers.starting() {
                        self.transfers.in_flight.pending_pool_transfers.push(
                            transfers::PendingPoolTransfer {
                                session,
                                number,
                                priority,
                                local: spans,
                                remote,
                            },
                        );
                        return;
                    }
                    self.finish_pool_transfer(session, number, priority, Some(spans), remote);
                } else {
                    self.finish_pool_transfer(session, number, priority, None, remote);
                }
            }
        }
    }

    /// Dispatches buffer pool transfers that arrived while the Transfer Server was starting up,
    /// once it has either connected or failed to start.
    pub(super) fn drain_pending_pool_transfers(&mut self) {
        if self.transfers.starting() {
            return;
        }
        let pending = std::mem::take(&mut self.transfers.in_flight.pending_pool_transfers);
        for transfer in pending {
            self.finish_pool_transfer(
                transfer.session,
                transfer.number,
                transfer.priority,
                Some(transfer.local),
                transfer.remote,
            );
        }
        let fallbacks = std::mem::take(&mut self.transfers.in_flight.fallback_local_copies);
        for fallback in fallbacks {
            let number = fallback.number;
            let session = fallback.session;
            if let Err((_, message)) = self.submit_for(
                transfers::Owner::Pool { number },
                &session.0,
                (&fallback.spans, &::storage::protocol::Rounds::default()),
                fallback.priority,
                None,
                &[],
            ) {
                tracing::warn!(
                    deployment = session.0,
                    number,
                    %message,
                    "fallback Transfer Server submission failed for delegated local copy"
                );
                self.sessions.end_pool_task(number, false);
            }
        }
    }

    /// Returns whether local import `spans` between `lender_head` and `dst_head` can run directly
    /// inside their shared `hlse engine` OS process via [`Event::LocalCopy`] instead of the
    /// Transfer Server: both heads must be local Unix clients sharing one OS PID, `dst_head` must
    /// have explicitly opted into handling `Event::LocalCopy` via
    /// [`::storage::protocol::Request::SetLocalCopy`] (so plain heads without an active event
    /// watcher loop never hang), and every span must be a device-to-device tensor copy.
    pub(super) fn can_delegate_local_copy(
        &self,
        dst_head: ClientId,
        lender_head: ClientId,
        spans: &[::storage::protocol::Span],
        background: bool,
    ) -> bool {
        if spans.is_empty() {
            return false;
        }
        let (Some(dst), Some(lender)) = (
            self.connections.clients.get(&dst_head),
            self.connections.clients.get(&lender_head),
        ) else {
            return false;
        };
        if dst.pidfd.is_none()
            || lender.pidfd.is_none()
            || dst.pid != lender.pid
            || !dst.local_copy_enabled
        {
            return false;
        }
        if background && dst.version < ::storage::protocol::LOCAL_COPY_BACKGROUND {
            return false;
        }
        spans.iter().all(|span| {
            matches!(
                (&span.source, &span.destination),
                (
                    ::storage::protocol::Region::Tensor {
                        at: Some(::storage::Location::Device { .. }),
                        ..
                    },
                    ::storage::protocol::Region::Tensor {
                        at: Some(::storage::Location::Device { .. }),
                        ..
                    }
                )
            )
        })
    }

    /// Handles [`::storage::protocol::Request::LocalCopyDone`]: completes a same-PID delegated
    /// import or falls back to the Transfer Server when the engine host reports `fallback = true`.
    pub(super) fn local_copy_done(
        &mut self,
        id: ClientId,
        number: u64,
        ok: bool,
        fallback: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(pending) = self.transfers.in_flight.local_copies.remove(&number) else {
            return Err(invalid(&format!(
                "local_copy_done named unknown or already completed task {number}"
            )));
        };
        if pending.head != id {
            self.transfers
                .in_flight
                .local_copies
                .insert(number, pending);
            return Err(invalid(&format!(
                "local_copy_done for task {number} was sent by another client"
            )));
        }
        if fallback {
            if self.transfers.starting() {
                self.transfers
                    .in_flight
                    .fallback_local_copies
                    .push(transfers::FallbackLocalCopy {
                        session: pending.session,
                        number,
                        priority: pending.priority,
                        spans: pending.spans,
                    });
            } else if let Err((_, message)) = self.submit_for(
                transfers::Owner::Pool { number },
                &pending.session.0,
                (&pending.spans, &::storage::protocol::Rounds::default()),
                pending.priority,
                None,
                &[],
            ) {
                tracing::warn!(
                    deployment = pending.session.0,
                    number,
                    %message,
                    "fallback Transfer Server submission failed for delegated local copy"
                );
                self.sessions.end_pool_task(number, false);
            }
        } else {
            self.sessions.end_pool_task(number, ok);
        }
        Ok(Handling::ok(Response::LocalCopyNoted))
    }

    /// Fails every in-flight [`Event::LocalCopy`] task delegated to a disconnected head client.
    pub(super) fn fail_local_copies_for(&mut self, id: ClientId) {
        let lost: Vec<u64> = self
            .transfers
            .in_flight
            .local_copies
            .iter()
            .filter_map(|(&number, pending)| (pending.head == id).then_some(number))
            .collect();
        for number in lost {
            self.transfers.in_flight.local_copies.remove(&number);
            self.sessions.end_pool_task(number, false);
        }
    }

    fn finish_pool_transfer(
        &mut self,
        session: (String, u64),
        number: u64,
        priority: Priority,
        local: Option<Vec<::storage::protocol::Span>>,
        remote: sessions::RemoteTransfers,
    ) {
        let local_ok = match local {
            Some(spans) => self
                .submit_for(
                    transfers::Owner::Pool { number },
                    &session.0,
                    (&spans, &::storage::protocol::Rounds::default()),
                    priority,
                    None,
                    &[],
                )
                .map(|_| ())
                .map_err(|(_, message)| message),
            None => Ok(()),
        };
        let port = self.connections.tcp_port();
        self.sessions
            .finish_transfer_start(session, number, priority, local_ok, remote, port);
    }

    /// Ends the lost tasks whose child process has exited: the pools' tasks and the connector
    /// tasks of heads of other hosts.
    pub(super) fn settle_lost(&mut self) {
        self.sessions
            .settle_lost([self.transfers.process.pid(), self.kv_storage.pid()]);
        for (client, task, pages) in self.kv_storage.take_settled_lost() {
            let results = vec![false; pages];
            let event = Event::PagesMoved { task, results };
            self.connections.push_event(client, event, Vec::new());
        }
    }

    /// Dispatches the Transfer Server's response to an allocation request to whichever subsystem
    /// initiated it (a worker allocation, a weight move target, or a derivation storage). Storage
    /// with a fabric handle that no subsystem still awaits is released at once, so the Transfer
    /// Server holds no creating handle of it.
    pub(super) fn allocated(
        &mut self,
        storage: u64,
        allocated: (u64, Option<::storage::protocol::FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        if self.transfers.in_flight.allocating.contains_key(&storage) {
            self.worker_allocated(storage, allocated, failure, descriptor);
        } else if self.moves.has_allocating(storage) {
            self.target_allocated(storage, allocated, failure, descriptor);
        } else if self.derives.has_allocating(storage) {
            self.derive_allocated(storage, allocated, failure, descriptor);
        } else if allocated.1.is_some() {
            // No allocation waits for it any more: the storage is not the server's.
            self.storage_released(storage, None);
        }
    }

    /// The Transfer Server ended: every allocation it owed fails, and the request, move, or
    /// derivation that waits for it learns why.
    pub(super) fn transfer_allocations_lost(&mut self) {
        self.fail_worker_allocations();
        self.fail_move_allocations();
        self.fail_derive_allocations();
    }
}
