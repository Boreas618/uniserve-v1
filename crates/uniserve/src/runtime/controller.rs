//! The controller interface: proposing the deployment's next options.

use crate::interface;
use crate::options::Options;
use crate::time::Duration;

/// A controller. The daemon calls it every period; what it returns is applied as an ordinary
/// update, on trial and with a revision that names the controller's package as its writer.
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
