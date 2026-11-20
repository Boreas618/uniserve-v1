//! What applying a configuration change did (`Leader::apply`), which the node records in the
//! change's revision.

use proto::admin::UpdateReport;

use crate::config::Config;
use crate::updates::update::Node;

/// One serving replica as an epoch change finds it: the launch its engines serve with (none for
/// a replica whose engine serves no launch) and those engines, one node each.
pub(crate) struct Serving {
    pub(crate) launch: Option<proto::config::EngineArgs>,
    pub(crate) nodes: Vec<Node>,
}

/// The two sides of an epoch change ([`Sides::of`]).
pub(crate) struct Sides {
    pub(crate) moved: Vec<usize>,
    pub(crate) draining: Vec<Node>,
    pub(crate) bystanders: Vec<Node>,
    pub(crate) targets: Vec<(usize, proto::config::EngineArgs)>,
}

impl Sides {
    /// The sides of an epoch change from `serving` replicas to `targets`.
    pub(crate) fn of(serving: Vec<Serving>, targets: Vec<proto::config::EngineArgs>) -> Self {
        let paired = serving.len() == targets.len();
        let touched: Vec<usize> = if paired {
            serving
                .iter()
                .zip(&targets)
                .enumerate()
                .filter(|(_, (replica, target))| {
                    replica.launch.as_ref().is_none_or(|served| {
                        served.engine_config.build_part() != target.engine_config.build_part()
                    })
                })
                .map(|(index, _)| index)
                .collect()
        } else {
            Vec::new()
        };
        let moved: Vec<usize> = if touched.is_empty() {
            (0..serving.len()).collect()
        } else {
            touched
        };

        let targets = targets
            .into_iter()
            .enumerate()
            .filter(|(index, _)| !paired || moved.contains(index))
            .collect();
        let mut draining = Vec::new();
        let mut bystanders = Vec::new();
        for (index, replica) in serving.into_iter().enumerate() {
            if moved.contains(&index) {
                draining.extend(replica.nodes);
            } else {
                bystanders.extend(replica.nodes);
            }
        }
        Self {
            moved,
            draining,
            bystanders,
            targets,
        }
    }
}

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
