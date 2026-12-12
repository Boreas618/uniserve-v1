//! The server's trace (`storage_config.server_trace`): every input its ledger takes
//! ([`super::ledger`]) and every event around it (hellos, requests with their status and a task's
//! regions, disconnects, the Transfer Server's tasks, a switchover, the server's stop), each with
//! the server's state after it: the ledger's image, what its numbers stand for, and the Transfer
//! Server's tasks. A run's ledger inputs replay on a machine of their own
//! (`hlse_core::machine::replay`), and every state is one the ledger's invariant holds of.
//!
//! When `storage_config.server_trace` is unset (`out: None`), [`Trace::on`] returns `false` and
//! every `Server::trace_*` call returns immediately without allocating or serializing.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::Path;

use ::storage::protocol::Role;
use hlse_core::device_storage::Image;
use serde_json::{Value, json};

use super::ledger::Input;
use super::{Handling, Server};
use crate::ClientId;

/// A server's trace: its buffered JSONL file while recording is configured.
#[derive(Default)]
pub(crate) struct Trace {
    out: Option<BufWriter<File>>,
    next: u64,
}

impl Trace {
    /// Opens a new trace file in `directory`, or returns a disabled trace when `directory` is
    /// `None`.
    pub(crate) fn open(directory: Option<&Path>) -> Self {
        let Some(directory) = directory else {
            return Self::default();
        };
        // Multiple servers in one process (for example two ends of a switchover test) share a PID:
        // probe monotonically with `create_new` (`O_CREAT | O_EXCL`) to claim a unique file name
        // without process-global mutable state.
        let pid = std::process::id();
        let mut number = 0_u64;
        let mut path;
        let out = loop {
            path = directory.join(format!("server-{pid}-{number}.jsonl"));
            let created = std::fs::create_dir_all(directory).and_then(|()| {
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
            });
            match created {
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    number = number.saturating_add(1);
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

    #[inline]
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
        if !self.on() {
            return Value::Null;
        }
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

/// The ledger's image as JSON, each deployment's claim token (`secret`, 128 bits) as its
/// decimal string: a JSON value holds integers of 64 bits at most, so `serde_json` refuses to
/// make one of a token past them.
fn ledger_image(mut image: Image) -> Value {
    let secrets: Vec<String> = image
        .deployments
        .iter_mut()
        .map(|(_, deployment)| std::mem::take(&mut deployment.secret).to_string())
        .collect();
    let mut value = match serde_json::to_value(&image) {
        Ok(value) => value,
        Err(error) => {
            tracing::warn!(%error, "the ledger's image does not encode for the trace");
            return Value::Null;
        }
    };
    let deployments = value
        .get_mut("deployments")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten();
    for (entry, secret) in deployments.zip(secrets) {
        if let Some(deployment) = entry.get_mut(1).and_then(Value::as_object_mut) {
            deployment.insert("secret".to_owned(), Value::String(secret));
        }
    }
    value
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
                .connections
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
    /// Server's process and its tasks, and whether a switchover is under way.
    fn trace_state(&self) -> Value {
        json!({
            "ledger": ledger_image(self.store.ledger().image()),
            "names": serde_json::to_value(&self.store.names).unwrap_or(Value::Null),
            // The Transfer Server's process is up from its hello until it is reaped.
            "transfer": {
                "up": self.transfers.process.pid().is_some() && self.transfers.process.has_connected(),
                "connected": self.transfers.client().is_some(),
            },
            "tasks": self.trace_tasks(),
            "handing": self.switching.is_some(),
        })
    }

    /// A task's region as the trace states it: a retained tensor by its key (hex) and the
    /// ledger's number of the location the region names (`null` for the key's only copy),
    /// or what else it is, which the device storage model leaves out.
    fn trace_region(&self, region: &::storage::protocol::Region) -> Value {
        use ::storage::protocol::Region;
        match region {
            Region::Tensor { key, at } => {
                let hex: String = key.0.iter().map(|byte| format!("{byte:02x}")).collect();
                let at = at
                    .as_ref()
                    .map(|location| match self.store.names.find_location(location) {
                        Some(id) => json!(id),
                        // A location the server has not seen holds no copy.
                        None => json!("unknown"),
                    })
                    .unwrap_or(Value::Null);
                json!({ "key": hex, "at": at })
            }
            Region::Part { .. } => json!({ "outside": "a host region's part" }),
            Region::Fabric { .. } => {
                json!({ "outside": "another host's NVLink fabric allocation" })
            }
            Region::Remote { .. } => json!({ "outside": "another host's storage" }),
        }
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
        self.traced(|server| {
            let mut event = json!({
                "kind": "request",
                "client": client(id),
                "request": <&str>::from(request),
            });
            // A task's regions, which the model's `Submit` names (each span's source and
            // destination), and its priority as the model orders them (a larger one first,
            // as the tasks' states state it).
            if let ::storage::protocol::Request::Submit {
                spans, priority, ..
            } = request
            {
                event["priority"] = json!(4 - priority.rank());
                let spans: Vec<Value> = spans
                    .iter()
                    .map(|span| {
                        json!([
                            server.trace_region(&span.source),
                            server.trace_region(&span.destination),
                        ])
                    })
                    .collect();
                event["spans"] = Value::Array(spans);
            }
            if let (Some(fields), Value::Object(more)) = (event.as_object_mut(), status) {
                fields.extend(more);
            }
            event
        });
    }
}
