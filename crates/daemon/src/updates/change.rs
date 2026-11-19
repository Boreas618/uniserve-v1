//! What applying a configuration change did (`Leader::apply`), which the node records in the
//! change's revision.

use proto::admin::UpdateReport;

use crate::config::Config;

/// How a change converges, as an apply carried it out.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Convergence {
    /// The target is the current configuration.
    Unchanged,
    /// The replicas took the options that changed in place: at their engines' next step, or
    /// from the daemon's next request on.
    InPlace,
    /// The daemon's own options change: the daemon executes its image again serving `config`,
    /// the current configuration with the target's daemon options, and the next image applies
    /// the change again for the rest: the daemon changes before what it updates.
    Daemon { config: Box<Config> },
    /// An update started, in its generation or its epoch form: the report is
    /// the update as it stood when its `Preparing` began.
    Update(Box<UpdateReport>),
}
