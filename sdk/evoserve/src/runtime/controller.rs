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
}
