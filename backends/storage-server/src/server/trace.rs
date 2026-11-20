//! The server's trace (`storage_config.server_trace`): every event that changes what the device
//! storage model (`tools/verification/device-storage`) states of the server, each with the
//! server's state after it in the model's terms, so that a run is checked as one behaviour of the
//! model from the server's first state (`tools/verification/device-storage/scripts/trace.py`).
//!
//! Full JSON trace recording is compiled only when the `verification` feature is enabled; in
//! production builds [`Trace`] and the `Server::trace_*` methods compile to zero-sized no-ops.

#[cfg(not(feature = "verification"))]
mod stub {
    use std::os::fd::OwnedFd;
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::Value;

    use super::super::{Handling, Server};
    use crate::ClientId;

    /// Zero-sized no-op trace stub when the `verification` feature is disabled.
    #[derive(Default)]
    pub(crate) struct Trace(());

    impl Trace {
        pub(crate) fn open(directory: Option<&Path>) -> Self {
            if let Some(directory) = directory {
                tracing::warn!(
                    path = %directory.display(),
                    "server_trace is configured, but this build omits the `verification` feature; trace recording is disabled"
                );
            }
            Self(())
        }

        #[inline(always)]
        pub(crate) fn on(&self) -> bool {
            false
        }

        #[inline(always)]
        pub(crate) fn name(&mut self, _pidfd: &Arc<OwnedFd>, _id: ClientId) {}

        #[inline(always)]
        pub(crate) fn status(
            &self,
            _result: &Result<Handling, (::storage::protocol::ErrorKind, String)>,
        ) -> Value {
            Value::Null
        }
    }

    #[inline(always)]
    pub(crate) fn client(id: ClientId) -> String {
        format!("c{id}")
    }

    impl Server {
        #[inline(always)]
        pub(crate) fn traced(&mut self, _event: impl FnOnce(&Self) -> Value) {}

        #[inline(always)]
        pub(crate) fn trace_hello(&mut self, _id: ClientId) {}

        #[inline(always)]
        pub(crate) fn trace_request(
            &mut self,
            _id: ClientId,
            _request: &::storage::protocol::Request,
            _first: u64,
            _status: Value,
        ) {
        }

        #[inline(always)]
        pub(crate) fn trace_shot(&mut self, _before: &[Arc<OwnedFd>]) {}
    }
}

#[cfg(not(feature = "verification"))]
pub(crate) use stub::{Trace, client};

#[cfg(feature = "verification")]
mod recording {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fs::File;
    use std::io::{BufWriter, Write as _};
    use std::os::fd::OwnedFd;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Weak};

    use ::storage::protocol::{Key, Location, Region, Role, Scope, Sharing};
    use serde_json::{Value, json};

    use super::super::{Handling, Holder, Server};
    use crate::ClientId;

    /// The servers this process started, which name their files apart.
    static SERVERS: AtomicU64 = AtomicU64::new(0);

    /// A server's trace: its file while it records, and the names of the processes it follows.
    #[derive(Default)]
    pub(crate) struct Trace {
        out: Option<BufWriter<File>>,
        /// The name of each worker process keyed by `Arc::as_ptr(pidfd)` and guarded by a
        /// [`Weak<OwnedFd>`]: keeping the `Weak` prevents allocator address reuse while the entry
        /// stays in the map (preventing ABA collisions), and dead weak entries are pruned on insert
        /// so the table cannot leak unboundedly.
        names: HashMap<usize, (Weak<OwnedFd>, String)>,
        next: u64,
    }

    impl Trace {
        /// A trace into a new file of `directory`, or none.
        pub(crate) fn open(directory: Option<&Path>) -> Self {
            let Some(directory) = directory else {
                return Self::default();
            };
            // The process keeps its id across an exec, and its next image counts from 0 again: the
            // file is the first number of this process id no file holds yet.
            let mut number = SERVERS.fetch_add(1, Ordering::Relaxed);
            let mut path;
            let out = loop {
                path = directory.join(format!("server-{}-{number}.jsonl", std::process::id()));
                let created = std::fs::create_dir_all(directory).and_then(|()| {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&path)
                });
                match created {
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                        number = SERVERS.fetch_add(1, Ordering::Relaxed);
                    }
                    created => break created.map(BufWriter::new),
                }
            };
            match out {
                Ok(out) => Self {
                    out: Some(out),
                    ..Self::default()
                },
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "the server's trace cannot start");
                    Self::default()
                }
            }
        }

        pub(crate) fn on(&self) -> bool {
            self.out.is_some()
        }

        /// Names the process behind `pidfd` after client `id`, pruning stale entries whose
        /// `Arc<OwnedFd>` has already dropped so the cache cannot grow unboundedly.
        pub(crate) fn name(&mut self, pidfd: &Arc<OwnedFd>, id: ClientId) {
            if self.on() {
                self.names.retain(|_, (weak, _)| weak.strong_count() > 0);
                self.names.insert(
                    Arc::as_ptr(pidfd) as usize,
                    (Arc::downgrade(pidfd), client(id)),
                );
            }
        }

        fn holder(&self, holder: &Holder) -> String {
            self.process(&holder.pidfd, holder.client, holder.pid)
        }

        /// The name of the process behind `pidfd`: its client's, or its process id's when its
        /// client was named before an exec. Verifies the cached [`Weak`] still upgrades to `pidfd`
        /// so pointer address reuse cannot return another client's name.
        fn process(&self, pidfd: &Arc<OwnedFd>, id: Option<ClientId>, pid: i32) -> String {
            id.map(client)
                .or_else(|| {
                    self.names
                        .get(&(Arc::as_ptr(pidfd) as usize))
                        .and_then(|(weak, name)| {
                            weak.upgrade()
                                .filter(|live| Arc::ptr_eq(live, pidfd))
                                .map(|_| name.clone())
                        })
                })
                .unwrap_or_else(|| format!("p{pid}"))
        }

        /// What a request came to, as its record states it: served, waiting for the processes it
        /// shoots down, or refused with the kind of its error.
        pub(crate) fn status(
            &self,
            result: &Result<Handling, (::storage::protocol::ErrorKind, String)>,
        ) -> Value {
            match result {
                Ok(Handling::Wait(victims)) => json!({
                    "status": "wait",
                    "victims": victims.iter().map(|victim| self.holder(victim)).collect::<BTreeSet<_>>(),
                }),
                Ok(Handling::Response(::storage::protocol::Response::Submitted { task }, _)) => {
                    json!({ "status": "ok", "task": task })
                }
                Ok(_) => json!({ "status": "ok" }),
                Err((kind, message)) => {
                    json!({ "status": "refused", "error": format!("{kind:?}"), "message": message })
                }
            }
        }

        fn write(&mut self, event: &Value, state: Value) {
            let Some(out) = &mut self.out else {
                return;
            };
            let record = json!({ "seq": self.next, "event": event, "state": state });
            self.next += 1;
            let written = serde_json::to_writer(&mut *out, &record)
                .map_err(std::io::Error::other)
                .and_then(|()| out.write_all(b"\n"))
                .and_then(|()| out.flush());
            if let Err(error) = written {
                tracing::warn!(%error, "the server's trace stops");
                self.out = None;
                self.names.clear();
            }
        }
    }

    pub(crate) fn client(id: ClientId) -> String {
        format!("c{id}")
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    pub(crate) fn key(key: &Key) -> String {
        hex(&key.0)
    }

    pub(crate) fn location(location: &Location) -> String {
        match location {
            Location::Device { gpu } => format!("gpu:{}", hex(gpu)),
            Location::Host { numa_node: None } => "host".into(),
            Location::Host {
                numa_node: Some(node),
            } => format!("host:{node}"),
        }
    }

    pub(crate) fn scope(scope: &Scope) -> String {
        format!("{}/{}", scope.group, scope.rank)
    }

    fn access(access: Sharing) -> &'static str {
        match access {
            Sharing::Shared => "ro",
            Sharing::Private => "x",
        }
    }

    /// A task's region as the model names it: a tensor by its key and location, or what the model
    /// leaves out.
    pub(crate) fn region(region: &Region) -> Value {
        match region {
            Region::Tensor { key: k, at } => json!({
                "tensor": key(k),
                "at": at.as_ref().map(location),
            }),
            Region::Part { .. } => json!({ "outside": "part" }),
            Region::Fabric { .. } => json!({ "outside": "fabric" }),
            Region::Remote { .. } => json!({ "outside": "remote" }),
        }
    }

    impl Server {
        /// Records `event` with the server's state after it, when the server records its trace.
        pub(crate) fn traced(&mut self, event: impl FnOnce(&Self) -> Value) {
            if !self.trace.on() {
                return;
            }
            let event = event(self);
            let state = self.trace_state();
            self.trace.write(&event, state);
        }

        /// The client `id`'s hello, as the model names it: a head of this host, a worker or the
        /// Transfer Server; other roles are not the model's.
        pub(crate) fn trace_hello(&mut self, id: ClientId) {
            let Some(client) = self.clients.get(&id) else {
                return;
            };
            if let (Some(Role::Worker { .. }), Some(pidfd)) = (&client.role, &client.pidfd) {
                let pidfd = Arc::clone(pidfd);
                self.trace.name(&pidfd, id);
            }
            self.traced(|server| {
                let client = &server.clients[&id];
                match &client.role {
                    Some(Role::Head { deployment, .. }) if client.pidfd.is_some() => json!({
                        "kind": "head_hello", "client": self::client(id), "deployment": deployment,
                    }),
                    Some(Role::Worker {
                        scope,
                        generation,
                        claim,
                        epoch,
                    }) => json!({
                        "kind": "worker_hello", "client": self::client(id),
                        "deployment": scope.deployment, "scope": self::scope(scope),
                        "generation": generation, "claim": hex(&claim.0), "epoch": epoch,
                    }),
                    Some(Role::Transfer) => {
                        json!({ "kind": "transfer_hello", "client": self::client(id) })
                    }
                    _ => json!({ "kind": "hello", "client": self::client(id) }),
                }
            });
        }

        /// The server's state in the model's terms (`DeviceStorage`'s server variables).
        fn trace_state(&self) -> Value {
            let deployments: BTreeMap<&String, Value> = self
                .deployments
                .iter()
                .map(|(name, entry)| {
                    let claimed: BTreeMap<String, BTreeMap<String, Vec<String>>> = entry
                        .claimed
                        .iter()
                        .map(|(epoch, claimants)| {
                            let named = claimants
                                .iter()
                                .map(|(claimant, scopes)| {
                                    (format!("{claimant:?}"), scopes.iter().map(scope).collect())
                                })
                                .collect();
                            (epoch.to_string(), named)
                        })
                        .collect();
                    let value = json!({
                        "claim": hex(&entry.claim.0),
                        "head": entry.head.map(client),
                        "epochs": entry.epochs,
                        "published": entry.published,
                        "discarded": entry.discarded,
                        "claimed": claimed,
                    });
                    (name, value)
                })
                .collect();
            let mut heads = Vec::new();
            let mut workers = BTreeMap::new();
            for (id, client) in &self.clients {
                match &client.role {
                    Some(Role::Head { deployment, .. }) if client.pidfd.is_some() => {
                        heads.push(json!([self::client(*id), deployment]));
                    }
                    Some(Role::Worker {
                        scope,
                        generation,
                        claim,
                        epoch,
                    }) => {
                        workers.insert(
                            self::client(*id),
                            json!({
                                "deployment": scope.deployment, "scope": self::scope(scope),
                                "generation": generation, "claim": hex(&claim.0), "epoch": epoch,
                            }),
                        );
                    }
                    _ => {}
                }
            }
            // The processes a shoot-down runs for, and those whose shoot-down failed. One that
            // finished is out: the server forgets it once nothing names it, and the model's
            // `done` changes nothing a request decides about a process nothing names.
            let (killing, failed) = self
                .shootdowns
                .trace_state(|pidfd| self.trace.process(pidfd, None, 0));
            let shot = json!({ "killing": killing, "failed": failed });
            let mut tensors: Vec<Value> = self
            .tensors
            .iter()
            .map(|((k, at), tensor)| {
                let retainers: BTreeSet<(String, String, u64)> = tensor
                    .retainers
                    .iter()
                    .map(|retainer| {
                        (
                            retainer.scope.deployment.clone(),
                            scope(&retainer.scope),
                            retainer.epoch,
                        )
                    })
                    .collect();
                json!({
                    "key": key(k),
                    "location": location(at),
                    "access": access(tensor.access),
                    "retainers": retainers,
                    "publisher": [tensor.publisher.0, tensor.publisher.1],
                    "writer": tensor.writer.as_ref().map(|holder| self.trace.holder(holder)),
                    "standby": tensor.standby.iter().map(|holder| self.trace.holder(holder)).collect::<BTreeSet<_>>(),
                    "storage": tensor.storage,
                })
            })
            .collect();
            tensors
                .sort_by_key(|tensor| (tensor["key"].to_string(), tensor["location"].to_string()));
            // The storages the model states: those tensors lie in; a host region's parts and a
            // move's storages are named apart, as the model leaves them out.
            let storages: BTreeMap<String, Value> = self
            .storages
            .iter()
            .map(|(id, storage)| {
                let value = if storage.part || storage.moving || storage.moved_from.is_some() {
                    json!({ "outside": true })
                } else {
                    json!({ "bytes": storage.record.bytes, "location": location(&storage.record.location) })
                };
                (id.to_string(), value)
            })
            .collect();
            json!({
                "deployments": deployments,
                "heads": heads,
                "workers": workers,
                "shot": shot,
                "tensors": tensors,
                "storages": storages,
                "quotas": self.quotas.trace_state(),
                // The Transfer Server's process is up from its hello until it is reaped.
                "transfer": {
                    "up": self.transfers.process.pid().is_some() && self.transfers.process.has_connected(),
                    "connected": self.transfers.client.is_some(),
                },
                "tasks": self.trace_tasks(),
                // An exec is agreed on as soon as it is asked (`exec::begin_exec`).
                "restart": if self.exec.is_some() { "agreed" } else { "none" },
            })
        }
    }

    /// The requests that change nothing the server holds, which the trace leaves out.
    fn reads(request: &::storage::protocol::Request) -> bool {
        use ::storage::protocol::Request;
        matches!(
            request,
            Request::List
                | Request::Status
                | Request::Usage { .. }
                | Request::Spans { .. }
                | Request::Hits { .. }
                | Request::ProgramRecords
                | Request::Holdings { .. }
                | Request::Measured { .. }
                | Request::Registered { .. }
                | Request::Copied { .. }
        )
    }

    impl Server {
        /// Records client `id`'s `request` with its status; `first` is the number the server gave
        /// the first storage it creates while handling it.
        pub(crate) fn trace_request(
            &mut self,
            id: ClientId,
            request: &::storage::protocol::Request,
            first: u64,
            status: Value,
        ) {
            use ::storage::protocol::Request;

            if !self.trace.on() || reads(request) {
                return;
            }
            let keys = |keys: &[Key]| keys.iter().map(key).collect::<Vec<_>>();
            let at = |at: &[Location]| at.iter().map(location).collect::<Vec<_>>();
            let scopes = |scopes: &[Scope]| scopes.iter().map(scope).collect::<Vec<_>>();
            let role = match self
                .clients
                .get(&id)
                .and_then(|client| client.role.as_ref())
            {
                Some(Role::Worker { .. }) => "worker",
                Some(Role::Head { .. }) => "head",
                Some(Role::Transfer) => "transfer",
                _ => "other",
            };
            let arguments = match request {
                Request::Claim {
                    claimant,
                    scopes: named,
                    epoch,
                    retire,
                } => json!({
                    "request": "claim", "claimant": format!("{claimant:?}"), "scopes": scopes(named),
                    "epoch": epoch, "retire": retire,
                }),
                Request::Unclaim {
                    epoch,
                    scopes: named,
                } => json!({ "request": "unclaim", "epoch": epoch, "scopes": scopes(named) }),
                Request::Publish { epochs } => json!({ "request": "publish", "epochs": epochs }),
                Request::KeepWeights { epochs, cache_keys } => json!({
                    "request": "keep_weights", "epochs": epochs, "keys": keys(cache_keys),
                }),
                Request::Retain {
                    keys: named,
                    at: on,
                } => json!({
                    "request": "retain", "keys": keys(named), "at": at(on),
                }),
                Request::Get {
                    keys: named,
                    mode,
                    at: on,
                } => json!({
                    "request": "get", "keys": keys(named), "at": at(on),
                    "mode": format!("{mode:?}").to_lowercase(),
                }),
                Request::Put { tensors, storages } => json!({
                    "request": "put",
                    "tensors": tensors.iter().map(|tensor| json!({
                        "key": key(&tensor.key), "storage": tensor.storage, "access": access(tensor.access),
                    })).collect::<Vec<_>>(),
                    "storages": storages.iter().map(|storage| json!({
                        "location": location(&storage.location), "bytes": storage.bytes,
                    })).collect::<Vec<_>>(),
                    "first": first,
                }),
                Request::AllocateHost { key: k, bytes, .. } => json!({
                    "request": "allocate_host", "key": key(k), "bytes": bytes,
                    "location": location(&Location::Host { numa_node: None }), "first": first,
                }),
                Request::Promote { keys: named } => {
                    json!({ "request": "promote", "keys": keys(named) })
                }
                Request::Release { keys: named } => {
                    json!({ "request": "release", "keys": keys(named) })
                }
                Request::Quota {
                    gpu,
                    limit,
                    reservations,
                    ..
                } => json!({
                    "request": "quota", "gpu": location(&Location::Device { gpu: *gpu }), "limit": limit,
                    "items": reservations.iter().map(|(item, bytes)| json!([item.name(), bytes])).collect::<Vec<_>>(),
                }),
                Request::Submit {
                    spans, priority, ..
                } => json!({
                    "request": "submit",
                    "sources": spans.iter().map(|span| region(&span.source)).collect::<Vec<_>>(),
                    "destinations": spans.iter().map(|span| region(&span.destination)).collect::<Vec<_>>(),
                    "priority": 4 - priority.rank(),
                }),
                Request::Cancel { tasks, update } => json!({
                    "request": "cancel", "tasks": tasks, "update": update,
                }),
                other => json!({ "request": <&str>::from(other), "outside": true }),
            };
            self.traced(|_| {
                let mut event = json!({ "kind": "request", "client": client(id), "role": role });
                if let Some(fields) = event.as_object_mut() {
                    for part in [arguments, status] {
                        if let Value::Object(more) = part {
                            fields.extend(more);
                        }
                    }
                }
                event
            });
        }
    }

    impl Server {
        /// Records the shoot-downs of `before`, those running before the server followed them, that
        /// ended: each process that finished is out, and the access it held is cleared; one that
        /// failed is named apart.
        pub(crate) fn trace_shot(&mut self, before: &[Arc<OwnedFd>]) {
            if !self.trace.on() {
                return;
            }
            let (out, failed) = self
                .shootdowns
                .trace_ended(before, |pidfd| self.trace.process(pidfd, None, 0));
            if out.is_empty() && failed.is_empty() {
                return;
            }
            self.traced(|_| json!({ "kind": "shoot_done", "processes": out, "failed": failed }));
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        fn fake_pidfd() -> Arc<OwnedFd> {
            let fd = rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap();
            Arc::new(fd)
        }

        #[test]
        fn trace_names_prunes_dropped_pidfds_and_prevents_aba_collisions() {
            let dir = tempfile::tempdir().unwrap();
            let mut trace = Trace::open(Some(dir.path()));
            assert!(trace.on());

            let first = fake_pidfd();
            trace.name(&first, 7);
            assert_eq!(trace.process(&first, None, 100), "c7");
            assert_eq!(trace.names.len(), 1);

            // Drop `first`; its weak entry remains dead until the next `name()` prunes it, and any
            // new `Arc<OwnedFd>` allocated meanwhile cannot reuse `first`'s control block address
            // while `Weak` is held, nor match `Arc::ptr_eq`.
            drop(first);
            let second = fake_pidfd();
            assert_eq!(trace.process(&second, None, 200), "p200");

            trace.name(&second, 9);
            assert_eq!(
                trace.names.len(),
                1,
                "dropped pidfd entry must be pruned on subsequent insert"
            );
            assert_eq!(trace.process(&second, None, 200), "c9");
        }
    }
}

#[cfg(feature = "verification")]
pub(crate) use recording::{Trace, client};
