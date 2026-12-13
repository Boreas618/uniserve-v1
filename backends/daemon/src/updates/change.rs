//! What applying a configuration change did (`Leader::apply`), which the node records in the
//! change's revision.

use proto::admin::UpdateReport;

use crate::config::Config;
use hlse_core::updater::Node;

/// One serving replica as an epoch change finds it: the launch its engines serve with (none for
/// a replica whose engine serves no launch) and those engines, one node each.
pub(crate) struct Serving {
    pub(crate) launch: Option<proto::config::EngineArgs>,
    pub(crate) nodes: Vec<Node>,
}

/// The two sides of an epoch change ([`Rollout::of`]).
pub(crate) struct Rollout {
    pub(crate) moved: Vec<usize>,
    pub(crate) draining: Vec<Node>,
    pub(crate) bystanders: Vec<Node>,
    pub(crate) targets: Vec<(usize, proto::config::EngineArgs)>,
}

impl Rollout {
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
                        served.engine_config.requires_epoch(&target.engine_config)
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
pub(crate) enum ApplyKind {
    /// The change converged immediately without starting an update or daemon exec: either the
    /// target matched the current configuration or every changed option took effect in place.
    Unchanged,
    /// The daemon's own options change: the daemon executes its image again serving `config`,
    /// the current configuration with the target's daemon options, and the next image applies
    /// the change again for the rest: the daemon changes before what it updates.
    Daemon { config: Box<Config> },
    /// An update started, in its generation, program or epoch form: the report is the update as
    /// it stood when its `Preparing` began. A program update that commits in its program form
    /// (its report's `change` is [`proto::admin::ChangeForm::Program`]) swapped host-only package
    /// programs at the replicas' next step boundary without touching device graphs
    /// (`UpdateKind::Program`). `weights` states that the change of the modules took effect as an
    /// epoch, not as the generation its options declare: the target's modules read weights the
    /// serving epoch does not hold (another checkpoint mapping, another layout of a weight,
    /// another derived table), which a new epoch loads beside the serving one, or the serving
    /// engine speaks an engine interface too old to tell.
    Update {
        report: Box<UpdateReport>,
        weights: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replica(engine_config: proto::config::EngineConfig) -> Serving {
        Serving {
            launch: Some(proto::config::EngineArgs::new(engine_config)),
            nodes: Vec::new(),
        }
    }

    /// Directional in-place changes (`kv_cache.prefix_caching = false`, `host_tier = false`,
    /// lowered `mem_fraction_static`) do not mark an untouched replica as requiring an epoch
    /// replacement alongside another replica's epoch change.
    #[test]
    fn sides_uses_authoritative_reload_classification_for_kv_cache() {
        let base = crate::config::engine_config(&crate::test_support::default_config()).unwrap();

        let mut replica0_target = base.clone();
        replica0_target.max_running_requests =
            replica0_target.max_running_requests.checked_add(1).unwrap();

        let mut replica1_step_only = base.clone();
        replica1_step_only.kv_cache.prefix_caching = false;
        replica1_step_only.kv_cache.host_tier = false;
        replica1_step_only.mem_fraction_static = 0.5;

        let sides = Rollout::of(
            vec![replica(base.clone()), replica(base)],
            vec![
                proto::config::EngineArgs::new(replica0_target),
                proto::config::EngineArgs::new(replica1_step_only),
            ],
        );
        assert_eq!(sides.moved, vec![0]);
    }
}
