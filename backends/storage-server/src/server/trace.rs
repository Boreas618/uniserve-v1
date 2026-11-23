//! The server's trace (`storage_config.server_trace`): every input its ledger takes
//! ([`super::ledger`]) and every event around it (hellos, requests with their status,
//! disconnects, the Transfer Server's tasks, an exec), each with the server's state after it: the
//! ledger's image, what its numbers stand for, and the Transfer Server's tasks. A run's ledger
//! inputs replay on a machine of their own (`evoserve_core::machine::replay`), and every state
//! is one the ledger's invariant holds of.
//!
//! Full JSON trace recording is compiled only when the `verification` feature is enabled; in
//! production builds [`Trace`] and the `Server::trace_*` methods compile to zero-sized no-ops.

#[cfg(not(feature = "verification"))]
mod stub {
    use std::path::Path;

    use serde_json::Value;

    use super::super::ledger::Input;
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
        pub(crate) fn trace_input(&mut self, _input: &Input) {}

        #[inline(always)]
        pub(crate) fn trace_request(
            &mut self,
            _id: ClientId,
            _request: &::storage::protocol::Request,
            _status: Value,
        ) {
        }
    }
}

#[cfg(not(feature = "verification"))]
pub(crate) use stub::{Trace, client};

#[cfg(feature = "verification")]
mod recording {
    use std::fs::File;
    use std::io::{BufWriter, Write as _};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use ::storage::protocol::Role;
    use serde_json::{Value, json};

    use super::super::ledger::Input;
    use super::super::{Handling, Server};
    use crate::ClientId;

    /// The servers this process started, which name their files apart.
    static SERVERS: AtomicU64 = AtomicU64::new(0);

    /// A server's trace: its file while it records.
    #[derive(Default)]
    pub(crate) struct Trace {
        out: Option<BufWriter<File>>,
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
                    next: 0,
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

        /// What a request came to, as its record states it: served, waiting for the fences the
        /// ledger started, held until what it started ends, or refused with the kind of its
        /// error.
        pub(crate) fn status(
            &self,
            result: &Result<Handling, (::storage::protocol::ErrorKind, String)>,
        ) -> Value {
            match result {
                Ok(Handling::Wait) => json!({ "status": "wait" }),
                Ok(Handling::Held) => json!({ "status": "held" }),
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
            }
        }
    }

    pub(crate) fn client(id: ClientId) -> String {
        format!("c{id}")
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

        /// The client `id`'s hello, with the role it states.
        pub(crate) fn trace_hello(&mut self, id: ClientId) {
            self.traced(|server| {
                let role = server
                    .clients
                    .get(&id)
                    .and_then(|client| client.role.as_ref());
                let role = match role {
                    Some(Role::Head { .. }) => "head",
                    Some(Role::Worker { .. }) => "worker",
                    Some(Role::Transfer) => "transfer",
                    _ => "other",
                };
                json!({ "kind": "hello", "client": client(id), "role": role })
            });
        }

        /// An input the ledger is about to take, as it states it.
        pub(crate) fn trace_input(&mut self, input: &Input) {
            if !self.trace.on() {
                return;
            }
            let event = json!({ "kind": "input", "input": format!("{input:?}") });
            // The state recorded beside an input is the one before it; the next record states
            // the one after.
            let state = self.trace_state();
            self.trace.write(&event, state);
        }

        /// The server's state: the ledger's image, what its numbers stand for, the Transfer
        /// Server's process and its tasks, and whether an exec is under way.
        fn trace_state(&self) -> Value {
            json!({
                "ledger": serde_json::to_value(self.ledger.image()).unwrap_or(Value::Null),
                "names": serde_json::to_value(&self.names).unwrap_or(Value::Null),
                // The Transfer Server's process is up from its hello until it is reaped.
                "transfer": {
                    "up": self.transfers.process.pid().is_some() && self.transfers.process.has_connected(),
                    "connected": self.transfers.client.is_some(),
                },
                "tasks": self.trace_tasks(),
                "exec": self.exec.is_some(),
            })
        }

        /// Records client `id`'s `request` with its status.
        pub(crate) fn trace_request(
            &mut self,
            id: ClientId,
            request: &::storage::protocol::Request,
            status: Value,
        ) {
            if !self.trace.on() {
                return;
            }
            self.traced(|_| {
                let mut event = json!({
                    "kind": "request",
                    "client": client(id),
                    "request": <&str>::from(request),
                });
                if let (Some(fields), Value::Object(more)) = (event.as_object_mut(), status) {
                    fields.extend(more);
                }
                event
            });
        }
    }
}

#[cfg(feature = "verification")]
pub(crate) use recording::{Trace, client};
