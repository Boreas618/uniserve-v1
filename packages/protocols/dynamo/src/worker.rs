//! The deployment as a Dynamo worker: its registration in Dynamo's discovery and its answer to
//! Dynamo's planner, kept by a [`Controller`] the base calls every third of the lease's time to
//! live and at every lifecycle event, an update's preparation included.
//!
//! - **Discovery.** The worker holds an etcd lease whose id is its instance id. Under it, the
//!   worker writes its model card (`v1/mdc/<namespace>/backend/generate/<id>`) and then its
//!   instance (`v1/instances/...`, the TCP address of its request plane), so a frontend finds the
//!   card before it can reach the worker. Each call renews the lease. A lease that expired
//!   anyway (a call that came late) is replaced by a new registration at the next call. A
//!   controller that starts with no lease, such as the next module's after an update, adopts the
//!   lease of the instance registered at its address, so one deployment is one instance. When
//!   the serving options state other data-parallel ranks than the card, the worker writes the
//!   card again under its lease. At the node's `stopping` event the worker deletes its instance
//!   and revokes its lease, which removes every key it holds.
//! - **Worker.** The deployment is one aggregated worker (component `backend`, worker type
//!   `aggregated`). Its data-parallel ranks are its replicas, among which the deployment's
//!   schedule chooses.
//! - **Planner.** Dynamo's planner states the workers it wants through its virtual connector:
//!   `num_decode_workers`, `num_prefill_workers` and `decision_id` under
//!   `v1/<namespace>/planner/`. An aggregated deployment takes the decode workers as its
//!   replicas (`data_parallel_size`). The worker proposes the change as the deployment's next
//!   options, and once the options that serve state it and no update is on trial (a trial's
//!   options may still roll back), the worker acknowledges the decision (`scaled_decision_id`).
//!   Options proposed while an update is in flight are not submitted, so the worker proposes a
//!   decision's options again a period after it last proposed them. Options the deployment
//!   refuses (more replicas than its devices hold) are lent back as a `revision` event of kind
//!   `refused`: the decision then stays unacknowledged and unproposed until the planner decides
//!   again. A decision for prefill workers is not one an aggregated worker applies: it is logged
//!   and left unacknowledged.

use hlse::abi::Level;
use hlse::base;
use hlse::controller::{self, Controller};
use hlse::options::Options;
use hlse::time::{Duration, Instant};
use hlse::{Error, Result};
use serde_json::{Map, Value};

use crate::etcd::Etcd;
use crate::wire::{self, Card, Kind};

/// The name the worker is registered under as a controller ([`register_with`]), which the base
/// names as the submitter of the options it proposes.
///
/// [`register_with`]: crate::register_with
pub const CONTROLLER: &str = "dynamo.worker";

/// What a deployment states of its Dynamo worker, in its `main`
/// ([`register_with`](crate::register_with)).
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The `host:port` of etcd's JSON gateway, which the deployment's `server_config.egress`
    /// lists.
    pub etcd: String,
    /// The Dynamo namespace the worker registers in. A frontend's frames name it in their path,
    /// and the engine takes a frame on the server's listener for the request plane by a path that
    /// names `dynamo`, so the namespace contains `dynamo`.
    pub namespace: String,
    /// The `host:port` at which frontends reach the deployment's request plane: its server's
    /// listener, as the network between them names it.
    pub address: String,
    /// The lease's time to live. The base calls no controller while an update prepares, so a
    /// lease shorter than a preparation lapses during it and the worker registers again after.
    pub lease_ttl: Duration,
    /// How long one etcd call waits for its answer.
    pub timeout: Duration,
    /// The tokens of one KV page, `kv_cache_config.block_size`: the block size a KV-aware
    /// router hashes the worker's pages by.
    pub block_size: u32,
    /// The name requests name the model by; the served checkpoint's when `None`.
    pub served_model_name: Option<String>,
    /// The card's checked files, as Dynamo's `ModelDeploymentCard` states them (`model_info`,
    /// `tokenizer`, `prompt_formatter`, `gen_config`: each a path or URL with its BLAKE3
    /// checksum), which a frontend reads to render and tokenize requests. Without them the card
    /// serves token requests (`model_input: Tokens`) alone.
    pub files: Map<String, Value>,
    /// Whether the worker applies the decisions of Dynamo's planner.
    pub planner: bool,
    /// The first port of the worker's event plane, or none to publish no KV events: the
    /// publisher of the deployment's scheduler `n` (Dynamo's data-parallel rank `n`) binds a
    /// ZMQ PUB socket on every interface of the leader's node at this port plus `n`, which
    /// routers dial at the host of [`Self::address`]. The schedulers state their pages while
    /// the deployment states `kv_events_config.endpoint`.
    pub events: Option<u16>,
}

impl Settings {
    /// The settings of a worker registered through the etcd gateway at `etcd`, reached at
    /// `address`, with KV pages of `block_size` tokens: namespace `dynamo`, a 30-second lease,
    /// 5-second calls, the served checkpoint's name, no card files, and the planner applied.
    pub fn new(etcd: impl Into<String>, address: impl Into<String>, block_size: u32) -> Self {
        Self {
            etcd: etcd.into(),
            namespace: "dynamo".to_owned(),
            address: address.into(),
            lease_ttl: Duration::from_secs(30),
            timeout: Duration::from_secs(5),
            block_size,
            served_model_name: None,
            files: Map::new(),
            planner: true,
            events: None,
        }
    }
}

/// The planner's decision as its virtual connector states it (Dynamo's `PlannerDecision`):
/// `-1` for workers it states no count of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decision {
    id: i64,
    prefill: i64,
    decode: i64,
    /// The decision the deployment acknowledged last (`scaled_decision_id`).
    scaled: Option<i64>,
}

/// The registration the worker holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lease {
    id: i64,
    /// The instance id frontends address the worker by: the lease id.
    instance: u64,
    /// The data-parallel ranks the registered card states; 0 for a card this worker did not
    /// write (an adopted registration), which it writes again.
    ranks: u32,
}

/// The planner's decision the worker took up and has not seen served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Applying {
    /// The decision's id.
    decision: i64,
    /// When the worker last proposed the decision's options; `None` for a decision it does not
    /// apply (prefill workers), which it logged once.
    proposed: Option<Instant>,
    /// Whether the deployment refused the options the worker proposed for the decision: it does
    /// not propose them again.
    refused: bool,
}

/// The deployment's Dynamo worker.
pub struct Worker {
    settings: Settings,
    etcd: Etcd,
    lease: Option<Lease>,
    /// Whether the node is coming down: the worker is retired and registers nothing more.
    retired: bool,
    /// The planner's decision being applied.
    applying: Option<Applying>,
}

impl Worker {
    /// The worker `settings` state.
    pub fn new(settings: Settings) -> Self {
        let etcd = Etcd::new(settings.etcd.clone(), settings.timeout);
        Self {
            settings,
            etcd,
            lease: None,
            retired: false,
            applying: None,
        }
    }

    fn log(level: Level, message: &str) {
        base::log(level, &format!("dynamo: {message}"));
    }

    /// The component and key of the worker's instance with id `instance`.
    fn instance_key(&self, instance: u64) -> String {
        wire::instance_key(
            &self.settings.namespace,
            Kind::Aggregated.component(),
            instance,
        )
    }

    /// The lease of the instance registered at this worker's address that is still alive, if
    /// one is: a registration an earlier controller of the deployment made.
    fn adopt(&self) -> Result<Option<Lease>> {
        for instance in registered(&self.etcd, &self.settings)? {
            let id = i64::try_from(instance)
                .map_err(|_| Error::new(format!("instance {instance:x} is no etcd lease id")))?;
            if self.etcd.keep_alive(id)? > 0 {
                return Ok(Some(Lease {
                    id,
                    instance,
                    ranks: 0,
                }));
            }
        }
        Ok(None)
    }

    /// Registers the worker under a new lease: its card, then its instance.
    fn register(&self, options: &Options) -> Result<Lease> {
        if !self.settings.namespace.contains("dynamo") {
            return Err(Error::new(format!(
                "namespace `{}` names no `dynamo`: the engine would not take its frames for the \
                 request plane",
                self.settings.namespace
            )));
        }
        let id = self.etcd.grant(self.settings.lease_ttl.as_secs().max(1))?;
        let instance =
            u64::try_from(id).map_err(|_| Error::new(format!("etcd granted lease {id}")))?;
        let namespace = &self.settings.namespace;
        let component = Kind::Aggregated.component();
        let records = [
            (
                wire::card_key(namespace, component, instance),
                self.card(options, instance),
            ),
            (
                self.instance_key(instance),
                wire::instance(namespace, component, instance, &self.settings.address),
            ),
        ];
        for (key, record) in &records {
            if !self.etcd.create(key, record.to_string().as_bytes(), id)? {
                return Err(Error::new(format!("{key} is registered already")));
            }
        }

        Self::log(
            Level::Info,
            &format!(
                "registered instance {instance:x} at {}",
                self.settings.address
            ),
        );
        Ok(Lease {
            id,
            instance,
            ranks: options.data_parallel_size,
        })
    }

    /// The model card of the worker's instance `instance` serving `options`.
    fn card(&self, options: &Options, instance: u64) -> Value {
        let model = self
            .settings
            .served_model_name
            .as_deref()
            .unwrap_or(&options.model);
        Card {
            namespace: &self.settings.namespace,
            instance,
            kind: Kind::Aggregated,
            model,
            source: &options.model,
            context_length: options.max_model_len,
            block_size: self.settings.block_size,
            total_blocks: None,
            // The options read an unset count as 0: the card states no bound then, rather than
            // a bound of none.
            max_num_seqs: stated(options.max_running_requests),
            max_num_batched_tokens: stated(options.max_num_batched_tokens),
            ranks: options.data_parallel_size,
            bootstrap: None,
            files: self.settings.files.clone(),
            events: self.settings.events.is_some(),
        }
        .record()
    }

    /// Writes the card again, under the worker's lease, when the serving options state other
    /// data-parallel ranks than it does: a router that addresses the worker's ranks reads them
    /// there. Options read on an update's trial may still roll back, so they are not stated.
    fn restate(&mut self, options: &Options) -> Result<()> {
        let Some(lease) = self.lease else {
            return Ok(());
        };
        if lease.ranks == options.data_parallel_size || controller::trial().is_some() {
            return Ok(());
        }
        let key = wire::card_key(
            &self.settings.namespace,
            Kind::Aggregated.component(),
            lease.instance,
        );
        let card = self.card(options, lease.instance);
        self.etcd
            .put_leased(&key, card.to_string().as_bytes(), lease.id)?;
        self.lease = Some(Lease {
            ranks: options.data_parallel_size,
            ..lease
        });
        Self::log(
            Level::Info,
            &format!(
                "the card of instance {:x} states {} data-parallel ranks",
                lease.instance, options.data_parallel_size
            ),
        );
        Ok(())
    }

    /// Keeps the worker registered: renews its lease, or registers it again.
    fn keep(&mut self, options: &Options) -> Result<()> {
        if let Some(lease) = self.lease {
            if self.etcd.keep_alive(lease.id)? > 0 {
                return Ok(());
            }
            Self::log(
                Level::Warn,
                &format!("the lease of instance {:x} expired", lease.instance),
            );
            self.lease = None;
        }

        let lease = match self.adopt()? {
            Some(lease) => lease,
            None => self.register(options)?,
        };
        self.lease = Some(lease);
        Ok(())
    }

    /// Takes the worker out of discovery: its instance first, then its lease and every key the
    /// lease holds.
    fn retire(&mut self) -> Result<()> {
        self.retired = true;
        let Some(lease) = self.lease.take() else {
            return Ok(());
        };
        self.etcd.delete(&self.instance_key(lease.instance))?;
        self.etcd.revoke(lease.id)?;
        Self::log(
            Level::Info,
            &format!("retired instance {:x}", lease.instance),
        );
        Ok(())
    }

    /// The planner's decision, when it stated one.
    fn decision(&self) -> Result<Option<Decision>> {
        let prefix = wire::planner_prefix(&self.settings.namespace);
        let mut values = std::collections::BTreeMap::new();
        for (key, value) in self.etcd.range(&prefix)? {
            let Some(name) = key.strip_prefix(&prefix) else {
                continue;
            };
            let text = String::from_utf8_lossy(&value);
            let number: i64 = text.trim().parse().map_err(|error| {
                Error::new(format!("the planner states {name} = `{text}`: {error}"))
            })?;
            values.insert(name.to_owned(), number);
        }
        let Some(&id) = values.get(wire::DECISION) else {
            return Ok(None);
        };
        let stated = |name: &str| values.get(name).copied().unwrap_or(-1);
        Ok(Some(Decision {
            id,
            prefill: stated(wire::PREFILL_WORKERS),
            decode: stated(wire::DECODE_WORKERS),
            scaled: values.get(wire::SCALED).copied(),
        }))
    }

    /// Applies the planner's decision: the replicas it asks for as the deployment's next
    /// options, acknowledged once the serving options state them.
    fn plan(&mut self, options: &Options) -> Result<Option<Options>> {
        let Some(Decision {
            id: decision,
            prefill,
            decode,
            scaled,
        }) = self.decision()?
        else {
            return Ok(None);
        };
        if decision < 0 || scaled.is_some_and(|scaled| scaled >= decision) {
            self.applying = None;
            return Ok(None);
        }
        if prefill > 0 {
            if self
                .applying
                .is_none_or(|applying| applying.decision != decision)
            {
                Self::log(
                    Level::Warn,
                    &format!(
                        "planner decision {decision} asks for {prefill} prefill workers; an \
                         aggregated worker applies decode workers alone"
                    ),
                );
                self.applying = Some(Applying {
                    decision,
                    proposed: None,
                    refused: false,
                });
            }
            return Ok(None);
        }
        let replicas = u32::try_from(decode)
            .ok()
            .filter(|&replicas| replicas > 0)
            .ok_or_else(|| {
                Error::new(format!(
                    "planner decision {decision} asks for {decode} decode workers"
                ))
            })?;

        // Options read on an update's trial are the trial's, which may still roll back: the
        // decision is acknowledged once they serve with no trial in flight.
        if controller::trial().is_some() {
            return Ok(None);
        }
        if options.data_parallel_size == replicas {
            self.etcd.put(
                &format!(
                    "{}{}",
                    wire::planner_prefix(&self.settings.namespace),
                    wire::SCALED
                ),
                decision.to_string().as_bytes(),
            )?;
            self.applying = None;
            Self::log(
                Level::Info,
                &format!("applied planner decision {decision}: {replicas} replicas"),
            );
            return Ok(None);
        }

        // A decision proposed before and still not served was refused or is still being applied:
        // it is proposed again a period after the last proposal.
        let now = Instant::now();
        if let Some(Applying {
            decision: applying,
            proposed: Some(proposed),
            refused,
        }) = self.applying
            && applying == decision
        {
            // The deployment refused the decision's options (more replicas than its devices
            // hold): they stay unproposed, and the decision unacknowledged, until the planner
            // decides again.
            if refused || now - proposed < self.period() {
                return Ok(None);
            }
            Self::log(
                Level::Warn,
                &format!(
                    "planner decision {decision}: the deployment serves {} replicas, not {replicas}; \
                     proposing them again",
                    options.data_parallel_size
                ),
            );
        }
        self.applying = Some(Applying {
            decision,
            proposed: Some(now),
            refused: false,
        });
        Ok(Some(Options {
            data_parallel_size: replicas,
            ..options.clone()
        }))
    }
}

/// The instances registered at the address of `settings` in the etcd `etcd` reaches: the
/// registrations of the deployment's worker, the live one among them.
pub(crate) fn registered(etcd: &Etcd, settings: &Settings) -> Result<Vec<u64>> {
    let component = Kind::Aggregated.component();
    let prefix = format!(
        "v1/instances/{}/{component}/{}/",
        settings.namespace,
        wire::ENDPOINT
    );
    let mut instances = Vec::new();
    for (_, value) in etcd.range(&prefix)? {
        let Ok(record) = serde_json::from_slice::<Value>(&value) else {
            continue;
        };
        let Some(instance) = record.get("instance_id").and_then(Value::as_u64) else {
            continue;
        };
        let path = wire::endpoint_path(instance, &settings.namespace, component);
        let at_address = record
            .pointer("/transport/tcp")
            .and_then(Value::as_str)
            .is_some_and(|tcp| tcp == format!("{}/{path}", settings.address));
        if at_address {
            instances.push(instance);
        }
    }
    Ok(instances)
}

/// `count` as a bound the card states: `None` for 0, which the options read for an unset count.
fn stated(count: u32) -> Option<u64> {
    (count > 0).then_some(u64::from(count))
}

/// Magic header and version tag for [`Worker`] checkpoint snapshots.
const CHECKPOINT_MAGIC: [u8; 4] = *b"DYNW";
const CHECKPOINT_VERSION: u8 = 1;

impl hlse::Checkpointable for Worker {
    fn save(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 1 + 1 + 21 + 26);
        out.extend_from_slice(&CHECKPOINT_MAGIC);
        out.push(CHECKPOINT_VERSION);
        out.push(u8::from(self.retired));
        match self.lease {
            Some(lease) => {
                out.push(1);
                out.extend_from_slice(&lease.id.to_le_bytes());
                out.extend_from_slice(&lease.instance.to_le_bytes());
                out.extend_from_slice(&lease.ranks.to_le_bytes());
            }
            None => out.push(0),
        }
        match self.applying {
            Some(applying) => {
                out.push(1);
                out.extend_from_slice(&applying.decision.to_le_bytes());
                match applying.proposed {
                    Some(at) => {
                        out.push(1);
                        out.extend_from_slice(&at.as_nanos().to_le_bytes());
                    }
                    None => out.push(0),
                }
                out.push(u8::from(applying.refused));
            }
            None => out.push(0),
        }
        out
    }

    fn restore(&mut self, state: Vec<u8>) {
        if state.len() < 7 || state[0..4] != CHECKPOINT_MAGIC || state[4] != CHECKPOINT_VERSION {
            return;
        }
        fn take<'a>(buf: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            let (head, rest) = buf.split_at_checked(n)?;
            *buf = rest;
            Some(head)
        }
        let mut cursor = &state[5..];
        let Some(&[retired]) = take(&mut cursor, 1) else {
            return;
        };
        let Some(&[has_lease]) = take(&mut cursor, 1) else {
            return;
        };
        let lease = if has_lease == 1 {
            let Some(id_bytes) = take(&mut cursor, 8) else {
                return;
            };
            let Some(inst_bytes) = take(&mut cursor, 8) else {
                return;
            };
            let Some(ranks_bytes) = take(&mut cursor, 4) else {
                return;
            };
            let (Ok(id), Ok(inst), Ok(ranks)) = (
                id_bytes.try_into().map(i64::from_le_bytes),
                inst_bytes.try_into().map(u64::from_le_bytes),
                ranks_bytes.try_into().map(u32::from_le_bytes),
            ) else {
                return;
            };
            Some(Lease {
                id,
                instance: inst,
                ranks,
            })
        } else {
            None
        };
        let Some(&[has_applying]) = take(&mut cursor, 1) else {
            return;
        };
        let applying = if has_applying == 1 {
            let Some(dec_bytes) = take(&mut cursor, 8) else {
                return;
            };
            let Some(&[has_proposed]) = take(&mut cursor, 1) else {
                return;
            };
            let proposed = if has_proposed == 1 {
                let Some(at_bytes) = take(&mut cursor, 8) else {
                    return;
                };
                let Ok(at) = at_bytes.try_into().map(u64::from_le_bytes) else {
                    return;
                };
                Some(Instant::from_nanos(at))
            } else {
                None
            };
            let Some(&[refused]) = take(&mut cursor, 1) else {
                return;
            };
            let Ok(decision) = dec_bytes.try_into().map(i64::from_le_bytes) else {
                return;
            };
            Some(Applying {
                decision,
                proposed,
                refused: refused != 0,
            })
        } else {
            None
        };
        if !cursor.is_empty() {
            return;
        }
        self.retired = retired != 0;
        self.lease = lease;
        self.applying = applying;
    }
}

impl Controller for Worker {
    fn period(&self) -> Duration {
        Duration::from_secs((self.settings.lease_ttl.as_secs() / 3).max(1))
    }

    fn tune(&mut self, options: &Options) -> Option<Options> {
        // The node's lifecycle: retired as it comes down, registered again as it serves.
        for event in controller::events() {
            match (event.source.as_str(), event.kind.as_str()) {
                ("node", "stopping") => {
                    if let Err(error) = self.retire() {
                        Self::log(Level::Warn, &format!("retiring the worker: {error}"));
                    }
                }
                ("node", "serving") => self.retired = false,
                // The deployment refused the options this worker proposed.
                ("revision", "refused")
                    if event.labels.get("submitter").map(String::as_str) == Some(CONTROLLER) =>
                {
                    if let Some(applying) = &mut self.applying
                        && applying.proposed.is_some()
                        && !applying.refused
                    {
                        applying.refused = true;
                        let reason = event.labels.get("reason").cloned().unwrap_or_default();
                        Self::log(
                            Level::Warn,
                            &format!(
                                "the deployment refused planner decision {}: {reason}",
                                applying.decision
                            ),
                        );
                    }
                }
                _ => {}
            }
        }
        if self.retired {
            return None;
        }

        if let Err(error) = self.keep(options) {
            Self::log(Level::Warn, &format!("keeping the registration: {error}"));
            return None;
        }
        if let Err(error) = self.restate(options) {
            Self::log(Level::Warn, &format!("writing the card again: {error}"));
        }
        if !self.settings.planner {
            return None;
        }
        match self.plan(options) {
            Ok(next) => next,
            Err(error) => {
                Self::log(
                    Level::Warn,
                    &format!("reading the planner's decision: {error}"),
                );
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hlse::Checkpointable;

    use super::*;

    #[test]
    fn worker_checkpoint_preserves_lease_retired_and_refused_decision() {
        let settings = Settings::new("127.0.0.1:2379", "127.0.0.1:8000", 64);
        let mut worker = Worker::new(settings.clone());
        worker.retired = true;
        worker.lease = Some(Lease {
            id: 42,
            instance: 0x2a,
            ranks: 4,
        });
        worker.applying = Some(Applying {
            decision: 99,
            proposed: Some(Instant::from_nanos(123_456)),
            refused: true,
        });

        let snap = worker.save();
        let mut restored = Worker::new(settings);
        restored.restore(snap);
        assert!(restored.retired);
        assert_eq!(restored.lease, worker.lease);
        assert_eq!(restored.applying, worker.applying);
    }
}
