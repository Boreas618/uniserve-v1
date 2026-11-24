//! The deployment as a Dynamo worker: its registration in Dynamo's discovery and its answer to
//! Dynamo's planner, kept by a [`Controller`] the base calls every third of the lease's time to
//! live and at every lifecycle event.
//!
//! - **Discovery.** The worker holds an etcd lease whose id is its instance id. Under it, the
//!   worker writes its model card (`v1/mdc/<namespace>/backend/generate/<id>`) and then its
//!   instance (`v1/instances/...`, the TCP address of its request plane), so a frontend finds the
//!   card before it can reach the worker. Each call renews the lease. A lease that expired (the
//!   base calls no controller while an update prepares) is replaced by a new registration at the
//!   next call. A controller that starts with no lease, such as the next module's after an
//!   update, adopts the lease of the instance registered at its address, so one deployment is
//!   one instance. At the node's `stopping` event the worker deletes its instance and revokes
//!   its lease, which removes every key it holds.
//! - **Worker.** The deployment is one aggregated worker (component `backend`, worker type
//!   `aggregated`). Its data-parallel ranks are its replicas, among which the deployment's
//!   schedule chooses.
//! - **Planner.** Dynamo's planner states the workers it wants through its virtual connector:
//!   `num_decode_workers`, `num_prefill_workers` and `decision_id` under
//!   `v1/<namespace>/planner/`. An aggregated deployment takes the decode workers as its
//!   replicas (`data_parallel_size`). The worker proposes the change as the deployment's next
//!   options, and once the options that serve state it and no update is on trial (a trial's
//!   options may still roll back), the worker acknowledges the decision (`scaled_decision_id`). The base calls the worker at every lifecycle event, and an update
//!   the deployment refuses (more replicas than its devices hold) records several, so the
//!   worker proposes one decision's options again only a period after it last proposed them: a
//!   refused decision stays unacknowledged and is tried once a period, not at every event. A
//!   decision for prefill workers is not one an aggregated worker applies: it is logged and left
//!   unacknowledged.

use evoserve::abi::Level;
use evoserve::base;
use evoserve::controller::{self, Controller};
use evoserve::options::Options;
use evoserve::time::{Duration, Instant};
use evoserve::{Error, Result};
use serde_json::{Map, Value};

use crate::etcd::Etcd;
use crate::wire::{self, Card, Kind};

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
}

/// The planner's decision the worker took up and has not seen served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Applying {
    /// The decision's id.
    decision: i64,
    /// When the worker last proposed the decision's options; `None` for a decision it does not
    /// apply (prefill workers), which it logged once.
    proposed: Option<Instant>,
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

    /// The `tcp` transport of the worker's instance `instance`.
    fn transport(&self, instance: u64) -> String {
        let path = wire::endpoint_path(
            instance,
            &self.settings.namespace,
            Kind::Aggregated.component(),
        );
        format!("{}/{path}", self.settings.address)
    }

    /// The lease of the instance registered at this worker's address that is still alive, if
    /// one is: a registration an earlier controller of the deployment made.
    fn adopt(&self) -> Result<Option<Lease>> {
        let prefix = format!(
            "v1/instances/{}/{}/{}/",
            self.settings.namespace,
            Kind::Aggregated.component(),
            wire::ENDPOINT
        );
        for (_, value) in self.etcd.range(&prefix)? {
            let Ok(record) = serde_json::from_slice::<Value>(&value) else {
                continue;
            };
            let Some(instance) = record.get("instance_id").and_then(Value::as_u64) else {
                continue;
            };
            let at_address = record
                .pointer("/transport/tcp")
                .and_then(Value::as_str)
                .is_some_and(|tcp| tcp == self.transport(instance));
            if !at_address {
                continue;
            }
            let id = i64::try_from(instance)
                .map_err(|_| Error::new(format!("instance {instance:x} is no etcd lease id")))?;
            if self.etcd.keep_alive(id)? > 0 {
                return Ok(Some(Lease { id, instance }));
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
        let model = self
            .settings
            .served_model_name
            .as_deref()
            .unwrap_or(&options.model);

        let card = Card {
            namespace,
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
        };
        let records = [
            (
                wire::card_key(namespace, component, instance),
                card.record(),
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
        Ok(Lease { id, instance })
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
        }) = self.applying
            && applying == decision
        {
            if now - proposed < self.period() {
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
        });
        Ok(Some(Options {
            data_parallel_size: replicas,
            ..options.clone()
        }))
    }
}

/// `count` as a bound the card states: `None` for 0, which the options read for an unset count.
fn stated(count: u32) -> Option<u64> {
    (count > 0).then_some(u64::from(count))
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
