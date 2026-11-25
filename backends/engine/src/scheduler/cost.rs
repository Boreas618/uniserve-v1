//! The engine's account of what its checks cost: the ledger operations a scheduler performs on
//! the serving machine (its inputs, `serving`), the decisions it lends its schedule and model
//! across the WebAssembly boundary (`package`), and the routing decisions the engine process
//! lends the deployment's schedule for each request it lowers (`process::router`).
//!
//! For every kind of entry the account counts its calls, the units each call consumed (for a
//! ledger operation the inputs the core's machines took, for a decision the fuel, the WebAssembly
//! instructions the module ran) and its host time. `publish_stats` turns what accumulated since
//! the last report into counter samples, which the daemon keeps as the deployment's time series
//! (the routing account, which no scheduler owns, leaves with the first scheduler's report after
//! it, as the probes' metrics do):
//!
//! - `evoserve_ledger_operations_total{operation}`, `evoserve_ledger_inputs_total{operation}` and
//!   `evoserve_ledger_seconds_total{operation}`;
//! - `evoserve_boundary_calls_total{call}`, `evoserve_boundary_fuel_total{call}` and
//!   `evoserve_boundary_seconds_total{call}`.
//!
//! The account only observes: nothing on the serving path reads it back. An entry's time is the
//! wall time between two reads of the monotonic clock on the calling thread around it. The
//! operations it times neither block nor wait for the device, so their wall time is their CPU
//! time unless the thread is descheduled; each includes one clock read.
//!
//! A scheduler's accounts live on its thread and count in [`Cell`]s; the routing account is
//! shared by the process's worker threads and counts in relaxed atomics ([`ROUTES`]), once or
//! twice per request.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use proto::report::Sample;

/// The ledger operations the scheduler performs on the verified core: the inputs of the serving
/// machine (`evoserve_core::serving::Input`) and its decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operation {
    /// A request arrived: registered, admitted and mounted in the three machines.
    Arrive,
    /// A request's client cancelled it.
    Cancel,
    /// The step clock.
    Tick,
    /// The pool asked to reclaim a shared block.
    Reclaim,
    /// The model's answer about a request's next step.
    Answer,
    /// The pool's answer to a step's reservation.
    Grown,
    /// A launched step ended: each row's commit.
    Finish,
    /// The identities of published blocks.
    Learn,
    /// The step's decision, the schedule's `pick` included.
    Decide,
    /// A running request gave up its positions.
    Preempt,
    /// A preempted request was admitted again.
    Resume,
    /// The scheduler began draining, or admits again.
    Drain,
    /// A request moved to another group.
    Move,
    /// The identities of the shared blocks a move copied.
    Migrated,
    /// The context declarations were replaced (a generation's numerics).
    Replace,
    /// A group lost its launched steps.
    Lost,
    /// A shared block's copy to the host tier was asked (a store or a demotion), or completed.
    Store,
    /// Blocks of the host tier were asked into a group ahead of their requests, or loaded.
    Load,
    /// A request's positions were lent to another host, or the lend ended.
    Lend,
    /// A request's positions computed on another host were imported.
    Import,
}

impl Operation {
    const ALL: [Self; 20] = [
        Self::Arrive,
        Self::Cancel,
        Self::Tick,
        Self::Reclaim,
        Self::Answer,
        Self::Grown,
        Self::Finish,
        Self::Learn,
        Self::Decide,
        Self::Preempt,
        Self::Resume,
        Self::Drain,
        Self::Move,
        Self::Migrated,
        Self::Replace,
        Self::Lost,
        Self::Store,
        Self::Load,
        Self::Lend,
        Self::Import,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Arrive => "arrive",
            Self::Cancel => "cancel",
            Self::Tick => "tick",
            Self::Reclaim => "reclaim",
            Self::Answer => "answer",
            Self::Grown => "grown",
            Self::Finish => "finish",
            Self::Learn => "learn",
            Self::Decide => "decide",
            Self::Preempt => "preempt",
            Self::Resume => "resume",
            Self::Drain => "drain",
            Self::Move => "move",
            Self::Migrated => "migrated",
            Self::Replace => "replace",
            Self::Lost => "lost",
            Self::Store => "store",
            Self::Load => "load",
            Self::Lend => "lend",
            Self::Import => "import",
        }
    }
}

/// What the scheduler does at the module boundary to ask a decision: the calls into the module
/// and the host work on either side of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decision {
    /// `Model::next` of one request: encode, call, decode.
    Next,
    /// `Schedule::reject` lent the step's rejectable requests, under a share of the schedule's
    /// mount point: lend, call, read the picks back.
    Reject,
    /// `Schedule::pick` lent the step's requests and groups within its budget, likewise.
    Pick,
    /// `Schedule::preempt` lent the running requests and the shared blocks of a shortage,
    /// likewise.
    Preempt,
    /// The step's candidates made: every request's view and the fields the module's calls read
    /// through the base, the ledger's progress reads among them.
    Views,
    /// The answer of `pick` held to what no type states (`package::checked`); the answers of
    /// `reject` and `preempt` are picks of what was lent and need no check of their own.
    Answers,
}

impl Decision {
    const ALL: [Self; 6] = [
        Self::Next,
        Self::Reject,
        Self::Pick,
        Self::Preempt,
        Self::Views,
        Self::Answers,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Next => "next",
            Self::Reject => "reject",
            Self::Pick => "pick",
            Self::Preempt => "preempt",
            Self::Views => "views",
            Self::Answers => "answers",
        }
    }
}

/// One kind's calls, units and nanoseconds since the last report. Cells let a read-only method of
/// the ledger's driver count its reads.
#[derive(Debug, Default)]
struct Tally {
    calls: Cell<u64>,
    units: Cell<u64>,
    nanos: Cell<u64>,
}

impl Tally {
    fn add(&self, units: u64, nanos: u64) {
        self.calls.set(self.calls.get().saturating_add(1));
        self.units.set(self.units.get().saturating_add(units));
        self.nanos.set(self.nanos.get().saturating_add(nanos));
    }

    /// The tally's three values, leaving it zero.
    fn take(&self) -> (u64, u64, u64) {
        (self.calls.take(), self.units.take(), self.nanos.take())
    }
}

/// The ledger operations' account, held by the scheduler.
#[derive(Debug, Default)]
pub(super) struct Ledger {
    tallies: [Tally; Operation::ALL.len()],
}

impl Ledger {
    /// Adds one call of `operation` that took `inputs` machine inputs and ran since `started`.
    pub(super) fn add(&self, operation: Operation, inputs: u64, started: Instant) {
        self.tallies[operation as usize].add(inputs, nanos(started));
    }

    /// The samples of what accumulated since the last report, leaving the account empty.
    pub(super) fn samples(&self) -> Vec<Sample> {
        let mut samples = Vec::new();
        for operation in Operation::ALL {
            let (calls, inputs, nanos) = self.tallies[operation as usize].take();
            let labels = [("operation", operation.name())];
            samples.extend([
                counter("evoserve_ledger_operations_total", &labels, calls as f64),
                counter("evoserve_ledger_inputs_total", &labels, inputs as f64),
                counter("evoserve_ledger_seconds_total", &labels, seconds(nanos)),
            ]);
        }
        samples
    }
}

/// The boundary's account, held by the schedule a scheduler serves.
#[derive(Debug, Default)]
pub(super) struct Boundary {
    tallies: [Tally; Decision::ALL.len()],
}

impl Boundary {
    /// Adds one `decision` that consumed `fuel` and ran since `started`.
    pub(super) fn add(&self, decision: Decision, fuel: u64, started: Instant) {
        self.tallies[decision as usize].add(fuel, nanos(started));
    }

    /// The samples of what accumulated since the last report, leaving the account empty.
    pub(super) fn samples(&self) -> Vec<Sample> {
        let mut samples = Vec::new();
        for decision in Decision::ALL {
            let (calls, fuel, nanos) = self.tallies[decision as usize].take();
            let labels = [("call", decision.name())];
            samples.extend([
                counter("evoserve_boundary_calls_total", &labels, calls as f64),
                counter("evoserve_boundary_fuel_total", &labels, fuel as f64),
                counter("evoserve_boundary_seconds_total", &labels, seconds(nanos)),
            ]);
        }
        samples
    }
}

/// The routing decisions of the engine process: `Schedule::pick` lent one request and the serving
/// `(replica, scheduler)` slots, once for the replica that computes its prompt and once for the
/// one that generates its tokens. The process's worker threads route concurrently, so the account
/// counts in atomics; an entry is one decision with its lend, call and checks.
#[derive(Debug)]
pub(crate) struct Routes {
    calls: AtomicU64,
    fuel: AtomicU64,
    nanos: AtomicU64,
}

/// The process's routing account, taken by the first scheduler report after it.
pub(crate) static ROUTES: Routes = Routes {
    calls: AtomicU64::new(0),
    fuel: AtomicU64::new(0),
    nanos: AtomicU64::new(0),
};

impl Routes {
    /// Adds one routing decision that consumed `fuel` and ran since `started`.
    pub(crate) fn add(&self, fuel: u64, started: Instant) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.fuel.fetch_add(fuel, Ordering::Relaxed);
        self.nanos.fetch_add(nanos(started), Ordering::Relaxed);
    }

    /// The samples of what accumulated since the last take, leaving the account empty
    /// (`evoserve_boundary_*_total{call="route"}`).
    pub(super) fn samples(&self) -> Vec<Sample> {
        let labels = [("call", "route")];
        let take = |value: &AtomicU64| value.swap(0, Ordering::Relaxed);
        vec![
            counter(
                "evoserve_boundary_calls_total",
                &labels,
                take(&self.calls) as f64,
            ),
            counter(
                "evoserve_boundary_fuel_total",
                &labels,
                take(&self.fuel) as f64,
            ),
            counter(
                "evoserve_boundary_seconds_total",
                &labels,
                seconds(take(&self.nanos)),
            ),
        ]
    }
}

/// Nanoseconds since `started`, saturating.
fn nanos(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn seconds(nanos: u64) -> f64 {
    nanos as f64 * 1e-9
}

/// A counter's increase by `value` (`Sample::kind` 0); the daemon drops a zero increase.
fn counter(name: &str, labels: &[(&str, &str)], value: f64) -> Sample {
    Sample {
        kind: 0,
        name: name.to_owned(),
        labels: labels
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect::<BTreeMap<_, _>>(),
        value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A report states what accumulated since the previous one, and the next starts from zero.
    #[test]
    fn a_report_takes_what_accumulated_since_the_last() {
        let ledger = Ledger::default();
        let started = Instant::now();
        ledger.add(Operation::Arrive, 1, started);
        ledger.add(Operation::Arrive, 2, started);
        ledger.add(Operation::Tick, 0, started);

        let samples = ledger.samples();
        let value = |name: &str, operation: &str| {
            samples
                .iter()
                .find(|sample| sample.name == name && sample.labels["operation"] == operation)
                .map(|sample| sample.value)
        };
        assert_eq!(
            value("evoserve_ledger_operations_total", "arrive"),
            Some(2.0)
        );
        assert_eq!(value("evoserve_ledger_inputs_total", "arrive"), Some(3.0));
        assert_eq!(value("evoserve_ledger_operations_total", "tick"), Some(1.0));
        assert_eq!(value("evoserve_ledger_inputs_total", "tick"), Some(0.0));
        assert!(ledger.samples().iter().all(|sample| sample.value == 0.0));
    }
}
