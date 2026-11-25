//! The controller interface: proposing the deployment's next options and judging updates on trial.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::base;
use crate::interface;
use crate::options::Options;
use crate::time::{Duration, Instant};

/// Which phase of an active update a controller is judging.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrialPhase {
    /// Paired-forward comparison during preparation: returning `Some(trial.kept)` abandons the
    /// update before it switches.
    Preparing,
    /// Serving trial after switch: returning `Some(trial.kept)` rolls back to the kept side
    /// without starting another update.
    Trial,
}

/// The update currently preparing or on trial, as [`trial`] exposes it to controllers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    /// The kept side's options. Returning `Some(trial.kept)` instructs the base to keep that side
    /// (abandon during [`TrialPhase::Preparing`], roll back during [`TrialPhase::Trial`]).
    pub kept: Options,
    /// Monotonic base instant when this phase began.
    pub since: Instant,
    /// Whether the update is preparing or on trial.
    pub phase: TrialPhase,
}

/// The inference requests that ended while an update stood on trial: a counter the base adds to
/// as they end, from the trial's beginning on. Read over the time since [`Trial::since`], it
/// counts the trial's requests. An inference request is one a handler turned into a computation
/// (a completion, an embedding, a synchronous video, a video job's creation), counted whether it
/// was computed, shed or refused; what a handler answers without computing (the metrics, the
/// model list, a client error, an operation on job records) and the admin API's requests are not
/// counted.
pub const TRIAL_REQUESTS_ENDED: &str = "evoserve_trial_requests_ended_total";

/// The requests of [`TRIAL_REQUESTS_ENDED`] that failed: a counter.
pub const TRIAL_REQUESTS_FAILED: &str = "evoserve_trial_requests_failed_total";

/// The average step of the update's target on trial, in seconds: one observation per statistics
/// report of each of its schedulers, the report's host-observed batch time over its batches.
pub const TRIAL_STEP_SECONDS: &str = "evoserve_trial_step_seconds";

/// The kept side's average step before the switch, in seconds, over the span the deployment's
/// `update_config.baseline` states, of the replica a [`TRIAL_STEP_SECONDS`] observation's report
/// served: observed beside each one, so that every window of the two series holds the steps and
/// the baselines of the same replicas.
pub const TRIAL_KEPT_STEP_SECONDS: &str = "evoserve_trial_kept_step_seconds";

/// The token throughput of the update's target on trial, in tokens per second: one observation
/// per statistics report of each of its schedulers whose interval is known (every report but a
/// scheduler's first), the tokens its forwards computed over that interval.
pub const TRIAL_TOKENS_PER_SECOND: &str = "evoserve_trial_tokens_per_second";

/// The kept side's token throughput before the switch, in tokens per second, over the span of
/// [`TRIAL_KEPT_STEP_SECONDS`], of the replica a [`TRIAL_TOKENS_PER_SECOND`] observation's report
/// served: observed beside each one.
pub const TRIAL_KEPT_TOKENS_PER_SECOND: &str = "evoserve_trial_kept_tokens_per_second";

/// Returns the active update being prepared or judged on trial, if any.
pub fn trial() -> Option<Trial> {
    base::controller_trial()
}

/// One lifecycle event of the deployment, as Kubernetes' `Event` records one of an object: what
/// happened, to what, and when.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    /// When the base recorded it, on the clock of [`Instant::now`].
    pub at: Instant,
    /// What it happened to: `update` (an update entered a phase), `engine` (a replica's engine
    /// changed its serving state), `node` (the deployment came up or down), `process` (an engine
    /// process changed its state) or `revision` (a configuration revision ended).
    pub source: String,
    /// What happened to it: the phase an update entered (`preparing`, `trial`, `committed`,
    /// `rolled_back`, ...), the state an engine or a process entered (`serving`, `failed`, ...),
    /// an update's target process lost (`lost`), or how a revision ended.
    pub kind: String,
    /// What names it and what the base states of it, such as `update`, `replica`, `host`,
    /// `group`, `rank`, `epoch`, `side` (`target` or `kept`) and `reason`.
    pub labels: BTreeMap<String, String>,
}

impl Event {
    /// The value of label `name`, if the event states it.
    pub fn label(&self, name: &str) -> Option<&str> {
        self.labels.get(name).map(String::as_str)
    }
}

/// The lifecycle events the base recorded since the previous call of [`Controller::tune`] that
/// heard them, oldest first: what the controller observes besides the time series. A call made
/// because an event was recorded lends at least that event; the events of one call are not lent
/// again.
pub fn events() -> Vec<Event> {
    base::controller_events()
}

/// What a target engine of an epoch update lost once its switch began (on the way to the trial
/// or on it) makes of the update, as a controller states it ([`Controller::target_lost`]).
///
/// No package code runs between such a loss and what follows it: the target's engine is gone and
/// the previous epoch may be stopped. The base therefore reads the statement of the serving
/// engine's controllers as it applies the update, and acts on it at the loss itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetLost {
    /// The update rolls back at once: the previous epoch serves again without waiting for any
    /// start of the lost engine.
    #[default]
    Rollback,
    /// The base starts the lost engine again in its place and the update goes on; its
    /// controllers read the loss as an `update` event of kind `lost` ([`events`]).
    Relaunch,
}

/// A controller. The base calls it every period, at each lifecycle event ([`events`]) and, while
/// an update is on trial, at each new reading of the trial's series; what it returns is applied
/// as an ordinary update, on trial and with a revision that names the controller as its writer.
/// During an active update trial, returning `Some(trial.kept)` rolls back or abandons the update
/// directly without starting a new update.
#[interface]
pub trait Controller {
    /// How often the base calls [`Self::tune`] at least.
    fn period(&self) -> Duration;

    /// Reads the options that serve, and the deployment's time series through
    /// [`stats`](crate::stats::stats), and returns the next options, or `None` to change
    /// nothing. The options it changed take its values; every other option keeps the value
    /// that serves.
    fn tune(&mut self, options: &Options) -> Option<Options>;

    /// What a target lost once an epoch update's switch began makes of the update, or `None`
    /// for a controller that states nothing of it (the default). The base asks the serving
    /// engine's controllers as it applies an epoch update: it starts a lost target again only
    /// when one states [`TargetLost::Relaunch`] and none states [`TargetLost::Rollback`], and
    /// rolls the update back on the loss otherwise.
    fn target_lost(&self) -> Option<TargetLost> {
        None
    }
}
