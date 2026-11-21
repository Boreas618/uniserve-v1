//! The controller interface: proposing the deployment's next options and judging updates on trial.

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

/// A controller. The daemon calls it every period; what it returns is applied as an ordinary
/// update, on trial and with a revision that names the controller's package as its writer. During
/// an active update trial, returning `Some(trial.kept)` rolls back or abandons the update directly
/// without starting a new update.
#[interface]
pub trait Controller {
    /// How often the daemon calls [`Self::tune`].
    fn period(&self) -> Duration;

    /// Reads the options that serve, and the deployment's time series through
    /// [`stats`](crate::stats::stats), and returns the next options, or `None` to change
    /// nothing. The options it changed take its values; every other option keeps the value
    /// that serves.
    fn tune(&mut self, options: &Options) -> Option<Options>;
}
