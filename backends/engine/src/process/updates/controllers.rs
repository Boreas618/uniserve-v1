//! Engine-hosted WebAssembly [`Controller`](hlse::controller::Controller) runtime.
//!
//! Runs `hlse-builtins` (including the built-in `trial` controller) layered under any
//! deployment-supplied package through the single wasm32 [`registry::Registry`]. The daemon
//! drives controllers over [`proto::request::wire::TuneControllers`], and the engine also
//! invokes `ControllerHost` directly once the on-demand sanitizer passed a generation's
//! probe steps during preparation, so both phases of an update are judged by the same
//! `Controller` package interface.

use std::collections::BTreeMap;
use std::sync::Arc;

use arc_swap::ArcSwap;
use hlse::controller::{Event, TargetLost, Trial};
use hlse::objects::{Metrics, Scheduler};
use hlse::observation::{EventRow, Instrument, StatRow};
use hlse::options::Options;
use hlse::time::Duration;
use proto::config::PolicyState;
use registry::{Access, Budget, Module, Objects, PolicyKind, Registry};

/// Interface name of deployment controllers.
const INTERFACE: &str = PolicyKind::Controller.interface();

/// Method indices of `#[interface] pub trait Controller` (`hlse::controller`).
const PERIOD: u32 = 0;
const TUNE: u32 = 1;
const TARGET_LOST: u32 = 2;

/// Aggregated statistics of one named time series visible to controllers during a `tune` call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SeriesReadings {
    pub(crate) p50: f64,
    pub(crate) p99: f64,
    pub(crate) rate: f64,
    pub(crate) sum: f64,
    pub(crate) max: f64,
    pub(crate) count: u64,
}

impl SeriesReadings {
    /// Builds readings from raw observations (such as paired-forward relative diffs).
    pub(crate) fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self {
                p50: f64::NAN,
                p99: f64::NAN,
                rate: f64::NAN,
                sum: 0.0,
                max: f64::NAN,
                count: 0,
            };
        }
        let mut sorted = samples.to_vec();
        let has_nan = sorted.iter().any(|v| v.is_nan());
        let sum: f64 = sorted.iter().copied().sum();
        let max = if has_nan {
            f64::NAN
        } else {
            sorted.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        };
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pick = |q: f64| -> f64 {
            if has_nan {
                return f64::NAN;
            }
            let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        };
        Self {
            p50: pick(0.5),
            p99: pick(0.99),
            rate: sum,
            sum,
            max,
            count: samples.len() as u64,
        }
    }
}

/// Snapshot of host-side context lent to controllers for one `tune` invocation.
#[derive(Clone, Debug, Default)]
pub(crate) struct ControllerContext {
    pub(crate) trial: Option<Trial>,
    /// The call's instant on the base's clock (nanoseconds since the UNIX epoch), at which the
    /// controllers called periodically are due ([`Asked::Due`]).
    pub(crate) now_ns: u64,
    /// The readings the call lends of the preparation it judges (the shadow sandbox's metrics,
    /// `comparison.*`): a controller reading one of these names reads it whatever
    /// window it asks, and every other name of the deployment's series (`crate::stats::store`),
    /// a trial's readings among them, over the window it asks.
    pub(crate) series: BTreeMap<String, SeriesReadings>,
    /// The lifecycle events the call lends (`controller::events()`), oldest first.
    pub(crate) events: Vec<Event>,
    /// Optional raw JSON array of [`StatRow`] observations lent to controllers reading
    /// `hlse::base::observation_stats` (for example `telemetry::OtlpExporter`).
    pub(crate) stats_json: Vec<u8>,
    /// Optional raw JSON array of [`EventRow`] observations lent to controllers reading
    /// `hlse::base::observation_events`.
    pub(crate) events_json: Vec<u8>,
}

/// What a controller's call lends it, which the host replaces before each call.
#[derive(Clone)]
pub(in crate::process) struct SharedState {
    ctx: Arc<ArcSwap<ControllerContext>>,
}

impl SharedState {
    /// The state of a host that lends `ctx` until its next call.
    pub(in crate::process) fn new(ctx: ControllerContext) -> Self {
        Self {
            ctx: Arc::new(ArcSwap::from_pointee(ctx)),
        }
    }
}

impl Scheduler for SharedState {
    fn trial(&self) -> Option<Trial> {
        self.ctx.load().trial.clone()
    }

    fn events(&self) -> Vec<Event> {
        self.ctx.load().events.clone()
    }
}

impl Metrics for SharedState {
    fn stats_snapshot(&self, names: &[String]) -> hlse::Result<Vec<u8>> {
        let ctx = self.ctx.load();
        if !ctx.stats_json.is_empty() {
            if names.is_empty() {
                return Ok(ctx.stats_json.clone());
            }
            let Ok(rows) = serde_json::from_slice::<Vec<serde_json::Value>>(&ctx.stats_json) else {
                return Ok(b"[]".to_vec());
            };
            let kept: Vec<serde_json::Value> = rows
                .into_iter()
                .filter(|row| {
                    row.get("name")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|name| names.iter().any(|wanted| wanted == name))
                })
                .collect();
            return Ok(serde_json::to_vec(&kept).unwrap_or_else(|_| b"[]".to_vec()));
        }
        if ctx.series.is_empty() {
            return Ok(b"[]".to_vec());
        }
        let now = i64::try_from(ctx.now_ns).unwrap_or(i64::MAX);
        let rows: Vec<StatRow> = ctx
            .series
            .iter()
            .filter(|(name, _)| names.is_empty() || names.iter().any(|wanted| wanted == *name))
            .map(|(name, reading)| StatRow {
                time: now,
                end_ns: now,
                name: name.clone(),
                instrument: Instrument::Gauge,
                labels: BTreeMap::new(),
                value: reading.sum,
                histogram: None,
                revision: 0,
            })
            .collect();
        Ok(serde_json::to_vec(&rows).unwrap_or_else(|_| b"[]".to_vec()))
    }

    fn events_snapshot(
        &self,
        kinds: &[String],
        after_id: u64,
        limit: u32,
    ) -> hlse::Result<Vec<u8>> {
        let ctx = self.ctx.load();
        if !ctx.events_json.is_empty() {
            if kinds.is_empty() && after_id == 0 && limit == 0 {
                return Ok(ctx.events_json.clone());
            }
            let Ok(rows) = serde_json::from_slice::<Vec<serde_json::Value>>(&ctx.events_json)
            else {
                return Ok(b"[]".to_vec());
            };
            let mut kept: Vec<serde_json::Value> = rows
                .into_iter()
                .filter(|row| {
                    let id_ok = row
                        .get("id")
                        .and_then(serde_json::Value::as_u64)
                        .is_some_and(|id| id > after_id);
                    let kind_ok = kinds.is_empty()
                        || row
                            .get("kind")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|kind| kinds.iter().any(|wanted| wanted == kind));
                    id_ok && kind_ok
                })
                .collect();
            if limit > 0 {
                kept.truncate(limit as usize);
            }
            return Ok(serde_json::to_vec(&kept).unwrap_or_else(|_| b"[]".to_vec()));
        }
        if ctx.events.is_empty() {
            return Ok(b"[]".to_vec());
        }
        let mut rows: Vec<EventRow> = ctx
            .events
            .iter()
            .enumerate()
            .filter_map(|(idx, event)| {
                let id = (idx as u64).saturating_add(1);
                if id <= after_id {
                    return None;
                }
                if !kinds.is_empty() && !kinds.iter().any(|wanted| wanted == &event.kind) {
                    return None;
                }
                let mut labels = event.labels.clone();
                labels
                    .entry("source".to_owned())
                    .or_insert_with(|| event.source.clone());
                Some(EventRow {
                    id,
                    time: i64::try_from(event.at.as_nanos()).unwrap_or(i64::MAX),
                    kind: event.kind.clone(),
                    labels,
                    fields: BTreeMap::new(),
                    revision: 0,
                })
            })
            .collect();
        if limit > 0 {
            rows.truncate(limit as usize);
        }
        Ok(serde_json::to_vec(&rows).unwrap_or_else(|_| b"[]".to_vec()))
    }
}

/// The series a controller reads: the readings its call lends of the update it judges, by name,
/// and the deployment's series over the window asked for every other name.
struct CallSeries {
    shared: SharedState,
    store: Arc<crate::stats::Store>,
}

impl CallSeries {
    fn lent(&self, name: &str) -> Option<SeriesReadings> {
        self.shared.ctx.load().series.get(name).copied()
    }
}

impl registry::Series for CallSeries {
    fn quantile(&self, name: &str, window: std::time::Duration, quantile: f64) -> f64 {
        match self.lent(name) {
            Some(lent) if quantile >= 0.9 => lent.p99,
            Some(lent) => lent.p50,
            None => self.store.quantile(name, window, quantile),
        }
    }

    fn rate(&self, name: &str, window: std::time::Duration) -> f64 {
        self.lent(name)
            .map_or_else(|| self.store.rate(name, window), |lent| lent.rate)
    }

    fn sum(&self, name: &str, window: std::time::Duration) -> f64 {
        self.lent(name)
            .map_or_else(|| self.store.sum(name, window), |lent| lent.sum)
    }

    fn max(&self, name: &str, window: std::time::Duration) -> f64 {
        self.lent(name)
            .map_or_else(|| self.store.max(name, window), |lent| lent.max)
    }

    fn count(&self, name: &str, window: std::time::Duration) -> u64 {
        self.lent(name)
            .map_or_else(|| self.store.count(name, window), |lent| lent.count)
    }
}

/// The shortest period a controller is called at, whatever its `period` states.
const MIN_PERIOD_NS: u64 = 100_000_000;

/// The period of a controller whose `period` call fails.
const FAILED_PERIOD_NS: u64 = 1_000_000_000;

/// Which controllers a [`ControllerHost::tune`] call asks.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Asked {
    /// Every registered controller: an update's judgment, during its preparation or its trial,
    /// in which the answer `Some(trial.kept)` keeps the kept side; and a call that lends
    /// lifecycle events, which every controller observes once.
    Every,
    /// The controllers whose period has elapsed at this instant (nanoseconds of the base's
    /// clock), each then due again one period later: the daemon's periodic call.
    Due(u64),
}

impl Asked {
    /// Which controllers a call lending `context` asks: every one for an update's judgment and
    /// for a call that lends lifecycle events, so each controller observes each event once;
    /// otherwise, when the daemon `answers` per controller (from `CONTROLLER_ANSWERS` on), the
    /// ones due at the call's instant. A daemon of an earlier version asks every controller.
    pub(crate) fn of(context: &ControllerContext, answers: bool) -> Self {
        if answers && context.trial.is_none() && context.events.is_empty() {
            Self::Due(context.now_ns)
        } else {
            Self::Every
        }
    }
}

/// One controller's answer to `Controller::tune`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Answer {
    /// The key the controller is registered under.
    pub(crate) controller: String,
    /// The options it returned; `None` changes nothing.
    pub(crate) proposed: Option<Options>,
}

/// What one [`ControllerHost::tune`] call heard.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Tuned {
    /// Each asked controller's answer, in key order; a controller whose call failed is left out.
    pub(crate) answers: Vec<Answer>,
    /// When the next controller is due; `None` when no controller is registered.
    pub(crate) next_ns: Option<u64>,
    /// Updated [`hlse::Checkpointable`] soft state captured from registered controllers after this
    /// call, returned to the leader daemon for persistence across epoch updates, faults, and
    /// restarts.
    pub(crate) policy_states: Vec<PolicyState>,
}

impl Tuned {
    /// The first controller, in key order, that answered exactly `kept`: the one that keeps the
    /// kept side of the update being judged.
    pub(crate) fn keeping(&self, kept: &Options) -> Option<&str> {
        self.answers
            .iter()
            .find(|answer| answer.proposed.as_ref() == Some(kept))
            .map(|answer| answer.controller.as_str())
    }
}

/// The object table of a controller's instance: `store` and `egress`, its series read through the
/// call ([`CallSeries`]), with the update it judges and the lifecycle events it is lent
/// (`ControllerHost`).
pub(in crate::process) fn objects(
    shared: &SharedState,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> Objects {
    let mut objects = Objects::new(
        Arc::new(CallSeries {
            shared: shared.clone(),
            store: Arc::clone(store),
        }),
        store.sink(),
        egress,
    );
    objects.register_service::<dyn Scheduler>(Box::new(shared.clone()), Access::Read);
    objects.set_observation(Box::new(shared.clone()));
    objects
}

/// Engine-hosted wasm [`Controller`](hlse::controller::Controller) runtime.
pub(crate) struct ControllerHost {
    registry: Registry,
    shared: SharedState,
    /// When each controller called periodically is due next, by key, in nanoseconds of the
    /// base's clock; a controller not yet called is due at once.
    due: BTreeMap<String, u64>,
    /// Last soft state restored into or saved from each controller key on this host instance,
    /// avoiding redundant restores on consecutive calls to the same engine while automatically
    /// restoring whenever the daemon's state advances (new engine, program swap, trap reload, or
    /// failover from another replica).
    last_saved: BTreeMap<String, Vec<u8>>,
    /// Whether this host instance has been synchronized with daemon-owned policy state via
    /// [`Self::tune_with_policies`]. A host lazily opened only for [`Self::target_lost`] (for
    /// example on an untuned DP sibling or after a `Program` hot-swap) stays unsynced so
    /// `snapshot_only` never overwrites daemon-persisted controller records with zeroed or stale
    /// instance state.
    synced: bool,
}

impl ControllerHost {
    /// Opens a controller runtime layered over `builtins` and an optional deployment `package`.
    #[cfg(test)]
    pub(crate) fn open(builtins: &Module, package: Option<&Module>) -> Result<Self, String> {
        Self::open_with(
            builtins,
            package,
            &Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
    }

    /// Opens a controller runtime wired to the slot-owned `store` and `egress`.
    pub(crate) fn open_with(
        builtins: &Module,
        package: Option<&Module>,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Self, String> {
        let shared = SharedState::new(ControllerContext::default());
        let registry = Registry::with_builtins(
            builtins,
            package,
            objects(&shared, store, egress),
            Budget::MODEL,
        )
        .map_err(|error| format!("opening controller host registry: {error}"))?;
        Ok(Self {
            registry,
            shared,
            due: BTreeMap::new(),
            last_saved: BTreeMap::new(),
            synced: false,
        })
    }

    /// Restores any `Controller` soft states from `states` whose bytes differ from what this host
    /// instance last saved or restored (covering fresh engine starts, program swaps, post-trap
    /// reinstantiation, and multi-replica failover).
    pub(crate) fn restore_policies(&mut self, states: &[PolicyState]) {
        for policy in states {
            if PolicyKind::from_interface(&policy.interface) != Some(PolicyKind::Controller)
                || policy.state.is_empty()
            {
                continue;
            }
            if self.last_saved.get(&policy.key).map(Vec::as_slice) == Some(policy.state.as_slice())
            {
                continue;
            }
            if !self.registry.resolves(INTERFACE, &policy.key) {
                continue;
            }
            match self.registry.restore_policy(
                PolicyKind::Controller,
                &policy.key,
                policy.state.clone(),
            ) {
                Ok(()) => {
                    self.last_saved
                        .insert(policy.key.clone(), policy.state.clone());
                }
                Err(error) => {
                    tracing::warn!(
                        controller = policy.key,
                        "restoring controller soft state failed: {error}"
                    );
                }
            }
        }
    }

    /// Snapshots [`hlse::Checkpointable`] soft state from every registered controller only if this
    /// host instance has already synchronized with daemon-owned state through
    /// [`Self::tune_with_policies`]. Returns an empty vector when unsynced (for example when the
    /// host was lazily opened only by `ReadTargetLost`), preventing zeroed or stale controller
    /// instances from clobbering the daemon's authoritative store on `snapshot_only`.
    pub(crate) fn save_synced_policies(&mut self) -> Vec<PolicyState> {
        if !self.synced {
            return Vec::new();
        }
        self.save_policies()
    }

    /// Snapshots [`hlse::Checkpointable`] soft state from every registered controller through the
    /// unified [`PolicyKind::Controller`] registry path.
    pub(crate) fn save_policies(&mut self) -> Vec<PolicyState> {
        let mut saved = Vec::new();
        for key in self.registry.keys(INTERFACE) {
            match self.registry.save_policy(PolicyKind::Controller, &key) {
                Ok(bytes) => {
                    if bytes.is_empty() && !self.last_saved.contains_key(&key) {
                        continue;
                    }
                    if bytes.is_empty() {
                        self.last_saved.remove(&key);
                    } else {
                        self.last_saved.insert(key.clone(), bytes.clone());
                    }
                    saved.push(PolicyState {
                        interface: INTERFACE.to_owned(),
                        key,
                        state: bytes,
                    });
                }
                Err(error) => {
                    tracing::warn!(
                        controller = key,
                        "saving controller soft state failed: {error}"
                    );
                }
            }
        }
        saved
    }

    /// Calls `tune` of each controller `asked` names with `options`, lending `context`, and
    /// returns every answer without restoring external policy states.
    pub(crate) fn tune(
        &mut self,
        options: &Options,
        context: ControllerContext,
        asked: Asked,
    ) -> Tuned {
        self.tune_with_policies(options, context, asked, &[])
    }

    /// Restores any daemon-owned `Controller` soft states in `incoming_states`, calls `tune` of
    /// each controller `asked` names with `options` and `context`, and captures updated
    /// [`hlse::Checkpointable`] soft state for all registered controllers.
    ///
    /// Each controller is asked on its own: one whose call fails (its instance trapped, it ran
    /// out of fuel) answers nothing, is logged, and leaves the others to answer. A deployment's
    /// instance that trapped is loaded again before the next call and restores the daemon's last
    /// saved state before running again.
    pub(crate) fn tune_with_policies(
        &mut self,
        options: &Options,
        context: ControllerContext,
        asked: Asked,
        incoming_states: &[PolicyState],
    ) -> Tuned {
        self.shared.ctx.store(Arc::new(context));
        if let Some(ended) = self.registry.deployment_ended() {
            match self.registry.reinstantiate_deployment() {
                Ok(()) => {
                    self.last_saved.clear();
                    self.synced = false;
                    tracing::info!("the deployment's controllers are loaded again after: {ended}")
                }
                Err(error) => {
                    tracing::warn!("the deployment's controllers are not loaded again: {error}")
                }
            }
        }

        self.restore_policies(incoming_states);
        self.synced = true;

        let mut answers = Vec::new();
        for key in self.registry.keys(INTERFACE) {
            if let Asked::Due(now) = asked
                && self.due.get(&key).is_some_and(|due| *due > now)
            {
                continue;
            }
            match self
                .registry
                .call::<_, Option<Options>>(INTERFACE, &key, TUNE, &(options,))
            {
                Ok(proposed) => answers.push(Answer {
                    controller: key.clone(),
                    proposed,
                }),
                Err(error) => {
                    tracing::warn!(
                        controller = key,
                        "a controller failed and answers nothing: {error}"
                    );
                }
            }
            if let Asked::Due(now) = asked {
                let period = self.period(&key);
                self.due.insert(key, now.saturating_add(period));
            }
        }

        let policy_states = self.save_policies();

        Tuned {
            answers,
            next_ns: self.due.values().min().copied(),
            policy_states,
        }
    }

    /// What a target lost once an epoch update's switch began makes of the update, as the
    /// registered controllers state it (`Controller::target_lost`): [`TargetLost::Relaunch`]
    /// when at least one states it and none states [`TargetLost::Rollback`], else
    /// [`TargetLost::Rollback`]. A controller that states nothing, whose call fails, or whose
    /// module was built before the method existed, states nothing.
    pub(crate) fn target_lost(&mut self) -> TargetLost {
        let mut relaunch = false;
        for key in self.registry.keys(INTERFACE) {
            match self
                .registry
                .call::<_, Option<TargetLost>>(INTERFACE, &key, TARGET_LOST, &())
            {
                Ok(Some(TargetLost::Rollback)) => return TargetLost::Rollback,
                Ok(Some(TargetLost::Relaunch)) => relaunch = true,
                Ok(None) => {}
                Err(error) => {
                    tracing::debug!(
                        controller = key,
                        "a controller states nothing of a lost target: {error}"
                    );
                }
            }
        }
        if relaunch {
            TargetLost::Relaunch
        } else {
            TargetLost::Rollback
        }
    }

    /// The period of the controller at `key`, in nanoseconds: what its `period` states, at least
    /// [`MIN_PERIOD_NS`]; [`FAILED_PERIOD_NS`] when the call fails.
    fn period(&mut self, key: &str) -> u64 {
        match self
            .registry
            .call::<_, Duration>(INTERFACE, key, PERIOD, &())
        {
            Ok(period) => u64::try_from(period.as_nanos())
                .unwrap_or(u64::MAX)
                .max(MIN_PERIOD_NS),
            Err(error) => {
                tracing::warn!(
                    controller = key,
                    "a controller's period is not known: {error}"
                );
                FAILED_PERIOD_NS
            }
        }
    }
}

/// Builds the deployment [`Options`] exposed to controllers from an engine config: the
/// thresholds they judge an update by are their own parameters.
pub(crate) fn engine_options(config: &proto::config::EngineConfig) -> Options {
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    Options {
        model: config.model.model.clone(),
        max_model_len: config.model.max_model_len,
        max_num_batched_tokens: config
            .max_num_batched_tokens
            .map_or(count(config.scheduler.max_num_batched_tokens), |t| {
                count(t.get())
            }),
        max_running_requests: count(config.max_running_requests.get()),
        chunked_prefill_size: config
            .scheduler
            .chunked_prefill_size
            .map_or(u32::MAX, |size| count(size.get())),
        tensor_parallel_size: count(config.parallel.tensor_parallel_size.get()),
        data_parallel_size: count(config.parallel.data_parallel_size.get()),
        extra: BTreeMap::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::OnceLock;

    use hlse::controller::{Trial, TrialPhase};
    use hlse::time::Instant;

    use super::*;

    fn sample_options(extra: &[(&str, &str)]) -> Options {
        Options {
            model: "qwen36".to_owned(),
            max_model_len: 131_072,
            max_num_batched_tokens: 8192,
            max_running_requests: 128,
            chunked_prefill_size: 4096,
            tensor_parallel_size: 4,
            data_parallel_size: 1,
            extra: extra
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        }
    }

    /// The context of an update in `phase` whose kept side is `kept`, at `now_ns`, each named
    /// series reading the one sample given.
    fn judging(
        kept: &Options,
        phase: TrialPhase,
        now_ns: u64,
        series: &[(&str, f64)],
    ) -> ControllerContext {
        ControllerContext {
            trial: Some(Trial {
                kept: kept.clone(),
                since: Instant::from_nanos(0),
                phase,
            }),
            now_ns,
            series: series
                .iter()
                .map(|(name, value)| ((*name).to_owned(), SeriesReadings::from_samples(&[*value])))
                .collect(),
            ..ControllerContext::default()
        }
    }

    /// The context of a periodic call at `now_ns`: no update is being judged.
    fn periodic(now_ns: u64) -> ControllerContext {
        ControllerContext {
            now_ns,
            ..ControllerContext::default()
        }
    }

    /// The lifecycle event of an engine of replica `replica` entering `state` at `at_ns`.
    fn engine_event(at_ns: u64, replica: u32, state: &str) -> Event {
        Event {
            at: Instant::from_nanos(at_ns),
            source: "engine".to_owned(),
            kind: state.to_owned(),
            labels: [("replica".to_owned(), replica.to_string())].into(),
        }
    }

    /// The registry's test deployment (`backends/registry/tests/deployment`), whose controller
    /// `stepping` asks for one more running request every second and traps on demand.
    fn deployment() -> &'static Module {
        static MODULE: OnceLock<Module> = OnceLock::new();
        MODULE.get_or_init(|| {
            let directory =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../registry/tests/deployment");
            crate::package::module(&proto::config::Package {
                directory: directory.to_string_lossy().into_owned(),
                digest: String::new(),
                kernels: proto::config::Kernels::new(),
            })
            .expect("the registry's test deployment builds")
        })
    }

    /// A test deployment whose root package registers the `trial` controller with
    /// `target_lost: Relaunch` (`tests/deployments/trial-relaunch`).
    fn relaunching() -> &'static Module {
        static MODULE: OnceLock<Module> = OnceLock::new();
        MODULE.get_or_init(|| {
            let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/deployments/trial-relaunch");
            crate::package::module(&proto::config::Package {
                directory: directory.to_string_lossy().into_owned(),
                digest: String::new(),
                kernels: proto::config::Kernels::new(),
            })
            .expect("the trial-relaunch deployment builds")
        })
    }

    /// The keys of the controllers that answered, in order.
    fn asked(tuned: &Tuned) -> Vec<&str> {
        tuned
            .answers
            .iter()
            .map(|answer| answer.controller.as_str())
            .collect()
    }

    /// The built-in `trial` controller leaves a preparation to the shadow sandbox, which judged
    /// it before the controllers are asked, whatever the comparison's readings, and judges a
    /// trial by its thresholds.
    #[test]
    fn the_wasm_trial_controller_leaves_a_preparation_to_the_shadow_sandbox() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host = ControllerHost::open(builtins, None).expect("open controller host");
        let kept = sample_options(&[("trial.side", "kept")]);
        let target = sample_options(&[]);

        let diff = "comparison.max_relative_diff";
        for reading in [0.004, 0.05, f64::NAN] {
            let preparing = host.tune(
                &target,
                judging(
                    &kept,
                    TrialPhase::Preparing,
                    1_000_000_000,
                    &[(diff, reading)],
                ),
                Asked::Every,
            );
            assert_eq!(preparing.keeping(&kept), None);
        }

        // Trial phase: the default thresholds state no bound, so the trial goes on.
        let trial = judging(&kept, TrialPhase::Trial, 2_000_000_000, &[]);
        let going = host.tune(&target, trial, Asked::Every);
        assert_eq!(going.keeping(&kept), None);
    }

    /// The registered controllers state what a lost target makes of an epoch update: the
    /// built-in `trial` registration rolls it back, and a deployment that registers `trial`
    /// again with `target_lost: Relaunch` covers it and has the target started again.
    #[test]
    fn the_controllers_state_what_a_lost_target_makes_of_an_update() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host = ControllerHost::open(builtins, None).expect("open controller host");
        assert_eq!(host.target_lost(), TargetLost::Rollback);

        let mut host =
            ControllerHost::open(builtins, Some(deployment())).expect("open controller host");
        assert_eq!(host.target_lost(), TargetLost::Rollback);

        let mut host =
            ControllerHost::open(builtins, Some(relaunching())).expect("open controller host");
        assert_eq!(host.target_lost(), TargetLost::Relaunch);
    }

    /// A controller whose call traps answers nothing and keeps no other from answering: the
    /// built-in `trial` still answers after the deployment's `stepping`, asked before it,
    /// trapped; and the deployment's instance is loaded again, so `stepping` answers the next
    /// call.
    #[test]
    fn a_controller_that_traps_leaves_the_others_answering() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host =
            ControllerHost::open(builtins, Some(deployment())).expect("open controller host");
        let kept = sample_options(&[("trial.side", "kept")]);
        let beyond = |now_ns: u64| {
            judging(
                &kept,
                TrialPhase::Preparing,
                now_ns,
                &[("comparison.max_relative_diff", 0.05)],
            )
        };

        let trapping = sample_options(&[("registry_deployment.traps", "yes")]);
        let judged = host.tune(&trapping, beyond(2_000_000_000), Asked::Every);
        assert!(!asked(&judged).contains(&"stepping"), "{judged:?}");
        assert!(asked(&judged).contains(&"trial"), "{judged:?}");

        let target = sample_options(&[]);
        let judged = host.tune(&target, beyond(3_000_000_000), Asked::Every);
        // `stepping` asks for one more running request, and one more per event lent.
        let mut stepped = target.clone();
        stepped.max_running_requests += 1;
        assert!(
            judged.answers.contains(&Answer {
                controller: "stepping".to_owned(),
                proposed: Some(stepped),
            }),
            "{judged:?}"
        );
        assert!(asked(&judged).contains(&"trial"), "{judged:?}");
    }

    /// A controller called periodically is asked once its period has elapsed and not before:
    /// every controller at the first call, none before the earliest period ends, which the
    /// answer names as when the next is due, and then the ones whose period ended.
    #[test]
    fn periodic_calls_ask_each_controller_once_a_period() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host =
            ControllerHost::open(builtins, Some(deployment())).expect("open controller host");
        let options = sample_options(&[]);
        let start = 10_000_000_000;

        // `stepping` and `trial` (1 s each), in key order.
        let first = host.tune(&options, periodic(start), Asked::Due(start));
        assert_eq!(asked(&first), ["stepping", "trial"]);
        assert_eq!(first.next_ns, Some(start + 1_000_000_000));

        let early = host.tune(&options, periodic(start + 1), Asked::Due(start + 1));
        assert!(early.answers.is_empty(), "{early:?}");
        assert_eq!(early.next_ns, Some(start + 1_000_000_000));

        let due = start + 1_000_000_000;
        let next = host.tune(&options, periodic(due), Asked::Due(due));
        assert_eq!(asked(&next), ["stepping", "trial"]);
    }

    /// A call that lends lifecycle events asks every controller, due or not, and each reads the
    /// events it lends: `stepping` asks for one more running request per event.
    #[test]
    fn a_call_lending_events_asks_every_controller_with_them() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host =
            ControllerHost::open(builtins, Some(deployment())).expect("open controller host");
        let options = sample_options(&[]);
        let start = 10_000_000_000;
        let first = periodic(start);
        let first = host.tune(&options, first.clone(), Asked::of(&first, true));
        assert_eq!(asked(&first), ["stepping", "trial"]);

        // No controller is due a millisecond later, yet two events reach every one.
        let mut lending = periodic(start + 1_000_000);
        lending.events = vec![
            engine_event(start, 0, "failed"),
            engine_event(start + 1, 0, "starting"),
        ];
        let tuned = host.tune(&options, lending.clone(), Asked::of(&lending, true));
        assert_eq!(asked(&tuned), ["stepping", "trial"]);
        let mut stepped = options.clone();
        stepped.max_running_requests += 3;
        assert!(
            tuned.answers.contains(&Answer {
                controller: "stepping".to_owned(),
                proposed: Some(stepped),
            }),
            "{tuned:?}"
        );
    }

    /// `ControllerHost` wires `Objects::set_observation` so controllers (such as
    /// `telemetry::OtlpExporter`) read observation stats and events through the `Metrics` service
    /// instead of failing with "this host serves no observation tables".
    #[test]
    fn controller_objects_serve_observation_stats_and_events() {
        const METRICS: &str = <dyn Metrics as hlse::interface::Interface>::NAME;

        let mut ctx = periodic(5_000_000_000);
        ctx.events = vec![
            engine_event(1_000, 0, "starting"),
            engine_event(2_000, 0, "serving"),
        ];
        ctx.series.insert(
            "hlse_requests_total".to_owned(),
            SeriesReadings::from_samples(&[42.0]),
        );
        let shared = SharedState::new(ctx);
        let store = Arc::new(crate::stats::Store::new());
        let mut table = objects(&shared, &store, Arc::new(registry::Unreachable));
        let inst = table.instantiate().expect("controller instance opens");
        table.enter(inst);
        let metrics = table.startup(METRICS).expect("Metrics service lent");

        // Method 10 = `Metrics::stats_snapshot`, method 13 = `Metrics::events_snapshot`.
        let stats_input = hlse::abi::encode(&(Vec::<String>::new(),)).unwrap();
        let stats_reply = table
            .dispatch_object(metrics, METRICS, 10, &stats_input)
            .expect("stats_snapshot dispatch ok")
            .expect("stats_snapshot succeeds");
        let stats_raw: Vec<u8> = hlse::abi::decode::<Result<Vec<u8>, String>>(&stats_reply)
            .unwrap()
            .expect("stats_snapshot returns JSON");
        let stats: Vec<StatRow> = serde_json::from_slice(&stats_raw).unwrap();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].name, "hlse_requests_total");
        assert_eq!(stats[0].value, 42.0);

        let events_input = hlse::abi::encode(&(vec!["serving".to_owned()], 1u64, 10u32)).unwrap();
        let events_reply = table
            .dispatch_object(metrics, METRICS, 13, &events_input)
            .expect("events_snapshot dispatch ok")
            .expect("events_snapshot succeeds");
        let events_raw: Vec<u8> = hlse::abi::decode::<Result<Vec<u8>, String>>(&events_reply)
            .unwrap()
            .expect("events_snapshot returns JSON");
        let events: Vec<EventRow> = serde_json::from_slice(&events_raw).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id, 2);
        assert_eq!(events[0].kind, "serving");
    }

    /// The `tests/deployments/layout` deployment package compiled to wasm32.
    fn layout_deployment() -> &'static Module {
        static MODULE: OnceLock<Module> = OnceLock::new();
        MODULE.get_or_init(|| {
            let directory =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/deployments/layout");
            crate::package::module(&proto::config::Package {
                directory: directory.to_string_lossy().into_owned(),
                digest: String::new(),
                kernels: proto::config::Kernels::new(),
            })
            .expect("the layout test deployment builds")
        })
    }

    /// Real wasm32 `tests/deployments/layout` controller explores unmeasured `(tp, dp)` layouts,
    /// emits `hlse_layout_tokens_per_second` gauges into the engine's `stats::Store`, persists
    /// soft state through `ControllerHost` across a fresh host instance (simulating an epoch
    /// replacement), and reuses stored records without re-exploring on returning to a measured
    /// range.
    #[test]
    fn layout_wasm_controller_persists_state_across_hosts_and_publishes_gauges() {
        const RUNNING: &str = "hlse_scheduler_running_requests";
        const TOKENS: &str = "generation_tokens_total";
        const THROUGHPUT: &str = "hlse_layout_tokens_per_second";

        let builtins = registry::tree_builtins().expect("built-in packages build");
        let store1 = Arc::new(crate::stats::Store::new());
        let mut host1 = ControllerHost::open_with(
            builtins,
            Some(layout_deployment()),
            &store1,
            Arc::new(registry::Unreachable),
        )
        .expect("open layout controller host 1");

        let mut options = sample_options(&[]);
        options.tensor_parallel_size = 2;
        options.data_parallel_size = 1;

        let make_ctx = |now_ns: u64, running: f64, tokens_rate: f64| {
            let mut ctx = periodic(now_ns);
            ctx.series.insert(
                RUNNING.to_owned(),
                SeriesReadings {
                    p50: running,
                    ..SeriesReadings::default()
                },
            );
            ctx.series.insert(
                TOKENS.to_owned(),
                SeriesReadings {
                    rate: tokens_rate,
                    ..SeriesReadings::default()
                },
            );
            ctx
        };

        // Call 1 (t = 5s): serving (2, 1) at high load (running = 8 >= 4, range 1); first window.
        let t1 = host1.tune_with_policies(
            &options,
            make_ctx(5_000_000_000, 8.0, 100.0),
            Asked::Due(5_000_000_000),
            &[],
        );
        assert!(
            t1.answers
                .iter()
                .any(|a| a.controller == "layout" && a.proposed.is_none()),
            "{t1:?}"
        );
        assert!(
            t1.policy_states
                .iter()
                .any(|p| p.interface == "Controller" && p.key == "layout" && !p.state.is_empty()),
            "layout soft state must be saved after first tune: {t1:?}"
        );

        // Call 2 (t = 10s): measures (2, 1) = 100 tok/s at range 1, proposes untried (1, 2), and
        // publishes the gauge into `store1`.
        let t2 = host1.tune_with_policies(
            &options,
            make_ctx(10_000_000_000, 8.0, 100.0),
            Asked::Due(10_000_000_000),
            &t1.policy_states,
        );
        let proposed = t2
            .answers
            .iter()
            .find(|a| a.controller == "layout")
            .and_then(|a| a.proposed.as_ref())
            .expect("layout explores (1, 2)");
        assert_eq!(
            (proposed.tensor_parallel_size, proposed.data_parallel_size),
            (1, 2)
        );
        let samples1 = store1.take();
        assert!(
            samples1.iter().any(|s| {
                s.kind == registry::Kind::Gauge
                    && s.name == THROUGHPUT
                    && (s.value - 100.0).abs() < 1e-6
                    && s.labels
                        .iter()
                        .any(|(k, v)| k == "tensor_parallel_size" && v == "2")
                    && s.labels
                        .iter()
                        .any(|(k, v)| k == "data_parallel_size" && v == "1")
                    && s.labels.iter().any(|(k, v)| k == "range" && v == "1")
            }),
            "expected layout gauge in store1: {samples1:?}"
        );

        // Simulate epoch switch to (1, 2): open a brand-new `ControllerHost` and pass the daemon's
        // persisted `policy_states` from `t2`.
        let store2 = Arc::new(crate::stats::Store::new());
        let mut host2 = ControllerHost::open_with(
            builtins,
            Some(layout_deployment()),
            &store2,
            Arc::new(registry::Unreachable),
        )
        .expect("open layout controller host 2");
        options.tensor_parallel_size = 1;
        options.data_parallel_size = 2;

        // Call 3 (t = 15s): first window on (1, 2) restores prior records and publishes (2, 1).
        let t3 = host2.tune_with_policies(
            &options,
            make_ctx(15_000_000_000, 8.0, 150.0),
            Asked::Due(15_000_000_000),
            &t2.policy_states,
        );
        assert!(
            t3.answers
                .iter()
                .any(|a| a.controller == "layout" && a.proposed.is_none()),
            "{t3:?}"
        );

        // Call 4 (t = 20s): measures (1, 2) = 150 tok/s at range 1 -> faster than (2, 1) (100).
        let t4 = host2.tune_with_policies(
            &options,
            make_ctx(20_000_000_000, 8.0, 150.0),
            Asked::Due(20_000_000_000),
            &t3.policy_states,
        );
        assert!(
            t4.answers
                .iter()
                .any(|a| a.controller == "layout" && a.proposed.is_none()),
            "{t4:?}"
        );
        let samples2 = store2.take();
        assert!(
            samples2.iter().any(|s| {
                s.kind == registry::Kind::Gauge
                    && s.name == THROUGHPUT
                    && (s.value - 150.0).abs() < 1e-6
                    && s.labels
                        .iter()
                        .any(|(k, v)| k == "tensor_parallel_size" && v == "1")
                    && s.labels
                        .iter()
                        .any(|(k, v)| k == "data_parallel_size" && v == "2")
                    && s.labels.iter().any(|(k, v)| k == "range" && v == "1")
            }),
            "expected (1, 2) layout gauge in store2: {samples2:?}"
        );

        // Simulate failover back to `host1` (which still held older state from t2) while serving
        // (2, 1) at range 1: because daemon's `t4.policy_states` differs from `host1.last_saved`,
        // `host1` restores `t4.policy_states` before `tune` and immediately proposes (1, 2)!
        options.tensor_parallel_size = 2;
        options.data_parallel_size = 1;
        let t5 = host1.tune_with_policies(
            &options,
            make_ctx(25_000_000_000, 8.0, 100.0),
            Asked::Due(25_000_000_000),
            &t4.policy_states,
        );
        let switched = t5
            .answers
            .iter()
            .find(|a| a.controller == "layout")
            .and_then(|a| a.proposed.as_ref())
            .expect("host1 must restore daemon state and immediately pick (1, 2)");
        assert_eq!(
            (switched.tensor_parallel_size, switched.data_parallel_size),
            (1, 2)
        );
    }

    /// Regression test (P0-1): a fresh `ControllerHost` lazily opened only for `ReadTargetLost`
    /// (such as an untuned DP sibling or a freshly program-swapped engine) has never run
    /// `tune_with_policies` and stays unsynced: `save_synced_policies()` must return empty rather
    /// than emitting zeroed `Layout` bytes that would overwrite the daemon's persisted history.
    #[test]
    fn unsynced_host_after_target_lost_returns_empty_snapshot_without_overwriting_daemon() {
        const RUNNING: &str = "hlse_scheduler_running_requests";
        const TOKENS: &str = "generation_tokens_total";

        let builtins = registry::tree_builtins().expect("built-in packages build");
        let store1 = Arc::new(crate::stats::Store::new());
        let mut tuned_host = ControllerHost::open_with(
            builtins,
            Some(layout_deployment()),
            &store1,
            Arc::new(registry::Unreachable),
        )
        .expect("open tuned controller host");

        let make_ctx = |now_ns: u64| {
            let mut ctx = periodic(now_ns);
            ctx.series.insert(
                RUNNING.to_owned(),
                SeriesReadings {
                    p50: 8.0,
                    ..SeriesReadings::default()
                },
            );
            ctx.series.insert(
                TOKENS.to_owned(),
                SeriesReadings {
                    rate: 100.0,
                    ..SeriesReadings::default()
                },
            );
            ctx
        };

        let mut options = sample_options(&[]);
        options.tensor_parallel_size = 2;
        options.data_parallel_size = 1;
        let t1 = tuned_host.tune_with_policies(
            &options,
            make_ctx(5_000_000_000),
            Asked::Due(5_000_000_000),
            &[],
        );
        let t2 = tuned_host.tune_with_policies(
            &options,
            make_ctx(10_000_000_000),
            Asked::Due(10_000_000_000),
            &t1.policy_states,
        );
        assert!(
            t2.policy_states
                .iter()
                .any(|p| p.interface == INTERFACE && p.key == "layout" && !p.state.is_empty()),
            "tuned host must persist non-empty layout state"
        );

        // Simulate a sibling replica or freshly program-swapped engine handling `ReadTargetLost`
        // followed immediately by `TuneControllers { snapshot_only: true }`.
        let store2 = Arc::new(crate::stats::Store::new());
        let mut untuned_host = ControllerHost::open_with(
            builtins,
            Some(layout_deployment()),
            &store2,
            Arc::new(registry::Unreachable),
        )
        .expect("open untuned controller host");
        untuned_host.restore_policies(&[]);
        assert_eq!(untuned_host.target_lost(), TargetLost::Rollback);
        assert!(
            untuned_host.save_synced_policies().is_empty(),
            "unsynced host opened only for target_lost must emit no controller state on snapshot_only"
        );

        // Once the host actually synchronizes through `tune_with_policies`, `save_synced_policies`
        // captures its live state normally.
        let _ = untuned_host.tune_with_policies(
            &options,
            make_ctx(15_000_000_000),
            Asked::Due(15_000_000_000),
            &t2.policy_states,
        );
        let synced_snapshot = untuned_host.save_synced_policies();
        assert!(
            synced_snapshot
                .iter()
                .any(|p| p.interface == INTERFACE && p.key == "layout" && !p.state.is_empty()),
            "synced host must emit layout state on snapshot_only"
        );
    }
}
