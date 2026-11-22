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
use registry::{Access, Budget, Handle, Handles, InterfaceBackend, Module, ObjectEntry, Objects, Registry};
use evoserve::controller::Trial;
use evoserve::interface::Interface;
use evoserve::objects::{ClockObject, ControllerHostObject, LogObject, SeriesObject, StatsObject};
use evoserve::options::Options;
use evoserve::time::Duration;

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
}

#[derive(Clone)]
struct SharedState {
    ctx: Arc<ArcSwap<ControllerContext>>,
}

impl ControllerHostObject for SharedState {
    fn trial(&self) -> Option<Trial> {
        self.ctx.load().trial.clone()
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

/// Engine-hosted wasm [`Controller`](evoserve::controller::Controller) runtime.
pub(crate) struct ControllerHost {
    registry: Registry,
    shared: SharedState,
}

impl ControllerHost {
    /// Opens a controller runtime layered over `builtins` and an optional deployment `package`.
    pub(crate) fn open(builtins: &Module, package: Option<&Module>) -> Result<Self, String> {
        let shared = SharedState {
            ctx: Arc::new(ArcSwap::from_pointee(ControllerContext::default())),
        };
        let mut objects = Objects::new();
        objects.register_service::<dyn ControllerHostObject>(Box::new(shared.clone()), Access::Read);
        objects.register_service::<dyn ClockObject>(Box::new(shared.clone()), Access::Read);
        objects.register_service::<dyn LogObject>(Box::new(shared.clone()), Access::Write);
        objects.register_backend_service(ControllerStats, Access::Write);
        objects.register_backend(ControllerSeries(shared.clone()));

        let registry = Registry::with_builtins(builtins, package, objects, Budget::MODEL)
            .map_err(|error| format!("opening controller host registry: {error}"))?;
        Ok(Self { registry, shared })
    }

    /// Evaluates every registered controller against `options` and `context`, returning the first
    /// proposed option change together with the controller key that produced it.
    pub(crate) fn tune(
        &mut self,
        options: &Options,
        context: ControllerContext,
    ) -> Result<Option<(String, Options)>, String> {
        self.shared.ctx.store(Arc::new(context));
        let keys = self.registry.keys(INTERFACE);
        for key in keys {
            let proposed: Option<Options> = self
                .registry
                .call(INTERFACE, &key, TUNE, &(options,))
                .map_err(|error| format!("controller `{key}` failed: {error}"))?;
            if let Some(next) = proposed {
                return Ok(Some((key, next)));
            }
        }
        Ok(None)
    }

    /// Queries the minimum polling period across registered controllers (defaults to 1 s if none).
    #[allow(dead_code)]
    pub(crate) fn min_period(&mut self) -> std::time::Duration {
        let mut best: Option<u64> = None;
        for key in self.registry.keys(INTERFACE) {
            if let Ok(period) = self.registry.call::<_, Duration>(INTERFACE, &key, PERIOD, &()) {
                let ns = period.as_nanos().max(100_000_000) as u64;
                best = Some(best.map_or(ns, |cur| cur.min(ns)));
            }
        }
        std::time::Duration::from_nanos(best.unwrap_or(1_000_000_000))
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
    extra.insert("worker_config.compare_tolerance".to_owned(), tol.to_string());
    Options {
        model: config.model.model.clone(),
        max_model_len: config.model.max_model_len,
        max_num_batched_tokens: config
            .max_num_batched_tokens
            .map_or(count(config.scheduler.max_num_batched_tokens), |t| count(t.get())),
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

    #[test]
    fn wasm_trial_controller_judges_preparing_and_trial_phases() {
        let builtins = registry::tree_builtins().expect("build builtins wasm");
        let mut host = ControllerHost::open(&builtins, None).expect("open controller host");
        let kept = sample_options(&[("trial.side", "kept")]);
        let target = sample_options(&[
            ("worker_config.compare_tolerance", "0.016"),
            ("rollback.failure_rate", "0.2"),
        ]);

        // Preparing phase: within tolerance passes, above tolerance returns kept.
        let mut series = BTreeMap::new();
        series.insert(
            "comparison.max_relative_diff".to_owned(),
            SeriesReadings::from_samples(&[0.004]),
        );
        let pass = host
            .tune(
                &target,
                ControllerContext {
                    trial: Some(Trial {
                        kept: kept.clone(),
                        since: Instant::from_nanos(0),
                        phase: TrialPhase::Preparing,
                    }),
                    now_ns: 1_000_000_000,
                    series,
                },
            )
            .expect("tune preparing pass");
        assert_eq!(pass, None);

        let mut series = BTreeMap::new();
        series.insert(
            "comparison.max_relative_diff".to_owned(),
            SeriesReadings::from_samples(&[0.05]),
        );
        let abandon = host
            .tune(
                &target,
                ControllerContext {
                    trial: Some(Trial {
                        kept: kept.clone(),
                        since: Instant::from_nanos(0),
                        phase: TrialPhase::Preparing,
                    }),
                    now_ns: 1_000_000_000,
                    series,
                },
            )
            .expect("tune preparing abandon");
        assert_eq!(abandon, Some(("trial".to_owned(), kept.clone())));

        // Trial phase: failure rate above 0.2 returns kept.
        let mut series = BTreeMap::new();
        series.insert(
            "trial.requests_ended".to_owned(),
            SeriesReadings::from_samples(&[10.0]),
        );
        series.insert(
            "trial.requests_failed".to_owned(),
            SeriesReadings::from_samples(&[3.0]),
        );
        let rollback = host
            .tune(
                &target,
                ControllerContext {
                    trial: Some(Trial {
                        kept: kept.clone(),
                        since: Instant::from_nanos(0),
                        phase: TrialPhase::Trial,
                    }),
                    now_ns: 2_000_000_000,
                    series,
                },
            )
            .expect("tune trial rollback");
        assert_eq!(rollback, Some(("trial".to_owned(), kept)));
    }
}
