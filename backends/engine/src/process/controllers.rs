//! Engine-hosted WebAssembly [`Controller`](evoserve::controller::Controller) runtime.
//!
//! Runs `evoserve-builtins` (including the built-in `trial` controller) layered under any
//! deployment-supplied package through the single wasm32 [`registry::Registry`]. The daemon
//! drives controllers over [`proto::request::wire::TuneControllers`], and the engine also
//! invokes `ControllerHost` directly after paired forwards during preparation so both phases of
//! an update are judged by the same `Controller` package interface.

use std::collections::BTreeMap;
use std::sync::Arc;

use arc_swap::ArcSwap;
use evoserve::controller::{Event, Trial};
use evoserve::interface::Interface;
use evoserve::objects::{ClockObject, ControllerHostObject, LogObject, SeriesObject, StatsObject};
use evoserve::options::Options;
use evoserve::time::Duration;
use registry::{
    Access, Budget, Handle, Handles, InterfaceBackend, Module, ObjectEntry, Objects, Registry,
};

/// Interface name of deployment controllers.
const INTERFACE: &str = "Controller";

/// Method indices of `#[interface] pub trait Controller` (`evoserve::controller`).
const PERIOD: u32 = 0;
const TUNE: u32 = 1;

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
    pub(crate) now_ns: u64,
    pub(crate) series: BTreeMap<String, SeriesReadings>,
    /// The lifecycle events the call lends (`controller::events()`), oldest first.
    pub(crate) events: Vec<Event>,
}

#[derive(Clone)]
struct SharedState {
    ctx: Arc<ArcSwap<ControllerContext>>,
}

impl ControllerHostObject for SharedState {
    fn trial(&self) -> Option<Trial> {
        self.ctx.load().trial.clone()
    }

    fn events(&self) -> Vec<Event> {
        self.ctx.load().events.clone()
    }
}

impl ClockObject for SharedState {
    fn now(&self) -> u64 {
        self.ctx.load().now_ns
    }
}

impl LogObject for SharedState {
    fn log(&mut self, level: u32, message: &str) {
        match level {
            0 => tracing::error!(target: "evoserve::controller", "{message}"),
            1 => tracing::warn!(target: "evoserve::controller", "{message}"),
            2 => tracing::info!(target: "evoserve::controller", "{message}"),
            _ => tracing::debug!(target: "evoserve::controller", "{message}"),
        }
    }
}

struct ControllerStats;

impl InterfaceBackend for ControllerStats {
    fn interface(&self) -> &'static str {
        <dyn StatsObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn StatsObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            0 => {
                let (name,): (String,) = evoserve::abi::decode(input)?;
                // The series is the instance's until it ends.
                let handle = handles
                    .lend(
                        <dyn SeriesObject as Interface>::NAME,
                        ObjectEntry::Payload(Box::new(name)),
                        registry::Extent::whole(),
                        Access::Read,
                        registry::Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                registry::ok_reply(&handle)
            }
            1 => {
                let (_kind, _message, _value): (u32, Vec<u8>, f64) = evoserve::abi::decode(input)?;
                registry::ok_reply(&())
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ControllerSeries(SharedState);

impl InterfaceBackend for ControllerSeries {
    fn interface(&self) -> &'static str {
        <dyn SeriesObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn SeriesObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let name = handles
            .check(handle, self.interface(), Access::Read)
            .ok()
            .and_then(ObjectEntry::downcast_ref::<String>)
            .cloned();
        let snap = self.0.ctx.load();
        let entry = name.as_deref().and_then(|n| snap.series.get(n));
        match method {
            0 => {
                let (_window_ns, quantile): (u64, f64) = evoserve::abi::decode(input)?;
                let value = entry.map_or(f64::NAN, |s| if quantile >= 0.9 { s.p99 } else { s.p50 });
                registry::ok_reply(&value)
            }
            1 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let value = entry.map_or(f64::NAN, |s| s.rate);
                registry::ok_reply(&value)
            }
            2 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let value = entry.map_or(0.0, |s| s.sum);
                registry::ok_reply(&value)
            }
            3 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let value = entry.map_or(f64::NAN, |s| s.max);
                registry::ok_reply(&value)
            }
            4 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let value = entry.map_or(0, |s| s.count);
                registry::ok_reply(&value)
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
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

/// Engine-hosted wasm [`Controller`](evoserve::controller::Controller) runtime.
pub(crate) struct ControllerHost {
    registry: Registry,
    shared: SharedState,
    /// When each controller called periodically is due next, by key, in nanoseconds of the
    /// base's clock; a controller not yet called is due at once.
    due: BTreeMap<String, u64>,
}

impl ControllerHost {
    /// Opens a controller runtime layered over `builtins` and an optional deployment `package`.
    pub(crate) fn open(builtins: &Module, package: Option<&Module>) -> Result<Self, String> {
        let shared = SharedState {
            ctx: Arc::new(ArcSwap::from_pointee(ControllerContext::default())),
        };
        let mut objects = Objects::new();
        objects
            .register_service::<dyn ControllerHostObject>(Box::new(shared.clone()), Access::Read);
        objects.register_service::<dyn ClockObject>(Box::new(shared.clone()), Access::Read);
        objects.register_service::<dyn LogObject>(Box::new(shared.clone()), Access::Write);
        objects.register_backend_service(ControllerStats, Access::Write);
        objects.register_backend(ControllerSeries(shared.clone()));

        let registry = Registry::with_builtins(builtins, package, objects, Budget::MODEL)
            .map_err(|error| format!("opening controller host registry: {error}"))?;
        Ok(Self {
            registry,
            shared,
            due: BTreeMap::new(),
        })
    }

    /// Calls `tune` of each controller `asked` names with `options`, lending `context`, and
    /// returns every answer.
    ///
    /// Each controller is asked on its own: one whose call fails (its instance trapped, it ran
    /// out of fuel) answers nothing, is logged, and leaves the others to answer. A deployment's
    /// instance that trapped is loaded again before the next call, so its controllers start anew
    /// at their next period.
    pub(crate) fn tune(
        &mut self,
        options: &Options,
        context: ControllerContext,
        asked: Asked,
    ) -> Tuned {
        self.shared.ctx.store(Arc::new(context));
        if let Some(ended) = self.registry.deployment_ended() {
            match self.registry.reinstantiate_deployment() {
                Ok(()) => {
                    tracing::info!("the deployment's controllers are loaded again after: {ended}")
                }
                Err(error) => {
                    tracing::warn!("the deployment's controllers are not loaded again: {error}")
                }
            }
        }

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

        Tuned {
            answers,
            next_ns: self.due.values().min().copied(),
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

/// Builds the deployment [`Options`] exposed to controllers from an engine config and optional
/// rollback/comparison thresholds.
pub(crate) fn engine_options(
    config: &proto::config::EngineConfig,
    compare_tolerance: Option<f32>,
) -> Options {
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    let mut extra = BTreeMap::new();
    let tol = compare_tolerance.unwrap_or(config.worker.compare_tolerance);
    extra.insert(
        "worker_config.compare_tolerance".to_owned(),
        tol.to_string(),
    );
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
        extra,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::OnceLock;

    use evoserve::controller::{Trial, TrialPhase};
    use evoserve::time::Instant;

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
            events: Vec::new(),
        }
    }

    /// The context of a periodic call at `now_ns`: no update is being judged.
    fn periodic(now_ns: u64) -> ControllerContext {
        ControllerContext {
            trial: None,
            now_ns,
            series: BTreeMap::new(),
            events: Vec::new(),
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

    /// The keys of the controllers that answered, in order.
    fn asked(tuned: &Tuned) -> Vec<&str> {
        tuned
            .answers
            .iter()
            .map(|answer| answer.controller.as_str())
            .collect()
    }

    #[test]
    fn wasm_trial_controller_judges_preparing_and_trial_phases() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host = ControllerHost::open(builtins, None).expect("open controller host");
        let kept = sample_options(&[("trial.side", "kept")]);
        let target = sample_options(&[
            ("worker_config.compare_tolerance", "0.016"),
            ("rollback.failure_rate", "0.2"),
        ]);

        // Preparing phase: within tolerance passes, above tolerance returns kept.
        let diff = "comparison.max_relative_diff";
        let pass = host.tune(
            &target,
            judging(
                &kept,
                TrialPhase::Preparing,
                1_000_000_000,
                &[(diff, 0.004)],
            ),
            Asked::Every,
        );
        assert_eq!(pass.keeping(&kept), None);

        let abandon = host.tune(
            &target,
            judging(&kept, TrialPhase::Preparing, 1_000_000_000, &[(diff, 0.05)]),
            Asked::Every,
        );
        assert_eq!(abandon.keeping(&kept), Some("trial"));

        // Trial phase: failure rate above 0.2 returns kept.
        let failing = [
            ("trial.requests_ended", 10.0),
            ("trial.requests_failed", 3.0),
        ];
        let rollback = host.tune(
            &target,
            judging(&kept, TrialPhase::Trial, 2_000_000_000, &failing),
            Asked::Every,
        );
        assert_eq!(rollback.keeping(&kept), Some("trial"));
    }

    /// A controller whose call traps answers nothing and keeps no other from answering: the
    /// built-in `trial` still rolls the update back after the deployment's `stepping`, asked
    /// before it, trapped; and the deployment's instance is loaded again, so `stepping` answers
    /// the next call.
    #[test]
    fn a_controller_that_traps_leaves_the_others_answering() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host =
            ControllerHost::open(builtins, Some(deployment())).expect("open controller host");
        let kept = sample_options(&[("trial.side", "kept")]);
        let failing = [
            ("trial.requests_ended", 10.0),
            ("trial.requests_failed", 3.0),
        ];

        let trapping = sample_options(&[
            ("rollback.failure_rate", "0.2"),
            ("registry_deployment.traps", "yes"),
        ]);
        let judged = host.tune(
            &trapping,
            judging(&kept, TrialPhase::Trial, 2_000_000_000, &failing),
            Asked::Every,
        );
        assert!(!asked(&judged).contains(&"stepping"), "{judged:?}");
        assert_eq!(judged.keeping(&kept), Some("trial"));

        let target = sample_options(&[("rollback.failure_rate", "0.2")]);
        let judged = host.tune(
            &target,
            judging(&kept, TrialPhase::Trial, 3_000_000_000, &failing),
            Asked::Every,
        );
        let mut stepped = target.clone();
        stepped.max_running_requests += 1;
        assert!(
            judged.answers.contains(&Answer {
                controller: "stepping".to_owned(),
                proposed: Some(stepped),
            }),
            "{judged:?}"
        );
        assert_eq!(judged.keeping(&kept), Some("trial"));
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

        // `dynamo.planner` (5 s), `stepping` and `trial` (1 s each), in key order.
        let first = host.tune(&options, periodic(start), Asked::Due(start));
        assert_eq!(asked(&first), ["dynamo.planner", "stepping", "trial"]);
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
        assert_eq!(asked(&first), ["dynamo.planner", "stepping", "trial"]);

        // No controller is due a millisecond later, yet two events reach every one.
        let mut lending = periodic(start + 1_000_000);
        lending.events = vec![
            engine_event(start, 0, "failed"),
            engine_event(start + 1, 0, "starting"),
        ];
        let tuned = host.tune(&options, lending.clone(), Asked::of(&lending, true));
        assert_eq!(asked(&tuned), ["dynamo.planner", "stepping", "trial"]);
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
}
