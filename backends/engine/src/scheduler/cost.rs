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
//! - `hlse_ledger_operations_total{operation}`, `hlse_ledger_inputs_total{operation}` and
//!   `hlse_ledger_seconds_total{operation}`;
//! - `hlse_boundary_calls_total{call}`, `hlse_boundary_fuel_total{call}` and
//!   `hlse_boundary_seconds_total{call}`.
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
use std::sync::Mutex;
use std::time::Instant;

use proto::report::Sample;

/// Defines a dense cost-accounting enum together with its exhaustive `ALL` table and metric
/// label `name()` from a single source of truth so variants, iteration order, and names cannot
/// drift.
macro_rules! cost_enum {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident => $label:literal,
            )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis enum $name {
            $(
                $(#[$vmeta])*
                $variant,
            )+
        }

        impl $name {
            const ALL: &'static [Self] = &[$(Self::$variant),+];

            const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }
        }
    };
}

cost_enum! {
    /// The ledger operations the scheduler performs on the verified core: the inputs of the
    /// serving machine (`hlse_core::serving::Input`) and its decision.
    pub(super) enum Operation {
        /// A request arrived: registered, admitted and mounted in the three machines.
        Arrive => "arrive",
        /// A request's client cancelled it.
        Cancel => "cancel",
        /// The step clock.
        Tick => "tick",
        /// The pool asked to reclaim a shared block.
        Reclaim => "reclaim",
        /// The model's answer about a request's next step.
        Answer => "answer",
        /// The pool's answer to a step's reservation.
        Grown => "grown",
        /// A launched step ended: each row's commit.
        Finish => "finish",
        /// The identities of published blocks.
        Learn => "learn",
        /// The step's decision, the schedule's `pick` included.
        Decide => "decide",
        /// A running request gave up its positions.
        Preempt => "preempt",
        /// A preempted request was admitted again.
        Resume => "resume",
        /// The scheduler began draining, or admits again.
        Drain => "drain",
        /// A request moved to another group.
        Move => "move",
        /// The identities of the shared blocks a move copied.
        Migrated => "migrated",
        /// The context declarations were replaced (a generation's numerics).
        Replace => "replace",
        /// A group lost its launched steps.
        Lost => "lost",
        /// A shared block's copy to the host tier was asked (a store or a demotion), or completed.
        Store => "store",
        /// Blocks of the host tier were asked into a group ahead of their requests, or loaded.
        Load => "load",
        /// A request's positions were lent to another host, or the lend ended.
        Lend => "lend",
        /// A request's positions computed on another host were imported.
        Import => "import",
    }
}

cost_enum! {
    /// What the scheduler does at the module boundary to ask a decision: the calls into the module
    /// and the host work on either side of them.
    pub(super) enum Decision {
        /// `Model::next` of one request: encode, call, decode.
        Next => "next",
        /// `Schedule::reject` lent the step's rejectable requests, under a share of the schedule's
        /// mount point: lend, call, read the picks back.
        Reject => "reject",
        /// `Schedule::pick` lent the step's requests and groups within its budget, likewise.
        Pick => "pick",
        /// `Schedule::preempt` lent the running requests and the shared blocks of a shortage,
        /// likewise.
        Preempt => "preempt",
        /// The step's candidates made: every request's view and the fields the module's calls read
        /// through the base, the ledger's progress reads among them.
        Views => "views",
        /// The answer of `pick` held to what no type states (`package::checked`); the answers of
        /// `reject` and `preempt` are picks of what was lent and need no check of their own.
        Answers => "answers",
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
        for &operation in Operation::ALL {
            let (calls, inputs, nanos) = self.tallies[operation as usize].take();
            let labels = [("operation", operation.name())];
            samples.extend([
                counter("hlse_ledger_operations_total", &labels, calls as f64),
                counter("hlse_ledger_inputs_total", &labels, inputs as f64),
                counter("hlse_ledger_seconds_total", &labels, seconds(nanos)),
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
        for &decision in Decision::ALL {
            let (calls, fuel, nanos) = self.tallies[decision as usize].take();
            let labels = [("call", decision.name())];
            samples.extend([
                counter("hlse_boundary_calls_total", &labels, calls as f64),
                counter("hlse_boundary_fuel_total", &labels, fuel as f64),
                counter("hlse_boundary_seconds_total", &labels, seconds(nanos)),
            ]);
        }
        samples
    }
}

/// Atomic snapshot counters for [`Routes`] so `(calls, fuel, nanos)` are always updated and
/// drained together without cross-thread torn ratios.
#[derive(Debug, Default)]
struct RouteCounters {
    calls: u64,
    fuel: u64,
    nanos: u64,
}

/// The routing decisions of the engine process: `Schedule::pick` lent one request and the serving
/// `(replica, scheduler)` slots, once for the replica that computes its prompt and once for the
/// one that generates its tokens. The process's worker threads route concurrently; a lightweight
/// mutex snapshots `(calls, fuel, nanos)` atomically so ratios never skew across concurrent reads.
#[derive(Debug)]
pub(crate) struct Routes {
    counters: Mutex<RouteCounters>,
}

/// The process's routing account, taken by the first scheduler report after it.
pub(crate) static ROUTES: Routes = Routes {
    counters: Mutex::new(RouteCounters {
        calls: 0,
        fuel: 0,
        nanos: 0,
    }),
};

impl Routes {
    /// Adds one routing decision that consumed `fuel` and ran since `started`.
    pub(crate) fn add(&self, fuel: u64, started: Instant) {
        let elapsed = nanos(started);
        let mut counters = service::lock(&self.counters);
        counters.calls = counters.calls.saturating_add(1);
        counters.fuel = counters.fuel.saturating_add(fuel);
        counters.nanos = counters.nanos.saturating_add(elapsed);
    }

    /// The samples of what accumulated since the last take, leaving the account empty
    /// (`hlse_boundary_*_total{call="route"}`).
    pub(super) fn samples(&self) -> Vec<Sample> {
        let labels = [("call", "route")];
        let taken = std::mem::take(&mut *service::lock(&self.counters));
        vec![
            counter("hlse_boundary_calls_total", &labels, taken.calls as f64),
            counter("hlse_boundary_fuel_total", &labels, taken.fuel as f64),
            counter("hlse_boundary_seconds_total", &labels, seconds(taken.nanos)),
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
        assert_eq!(value("hlse_ledger_operations_total", "arrive"), Some(2.0));
        assert_eq!(value("hlse_ledger_inputs_total", "arrive"), Some(3.0));
        assert_eq!(value("hlse_ledger_operations_total", "tick"), Some(1.0));
        assert_eq!(value("hlse_ledger_inputs_total", "tick"), Some(0.0));
        assert!(ledger.samples().iter().all(|sample| sample.value == 0.0));
    }
}
