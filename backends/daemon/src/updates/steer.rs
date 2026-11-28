//! Steering an epoch update in flight (`Input::Steer`, `Updater.tla` `SteerUpdate`).
//!
//! An update is in flight from its apply until it ends, and one update is in flight at a time:
//! a change submitted meanwhile is refused as in progress. The update's own step options are the
//! exception. A package submitted while an epoch update is in flight that is the update's package
//! but for its step options ([`STEERED`]) is an input of that update, not a change of its own: the
//! update takes the options from then on — what the previous epoch keeps, how the requests the
//! drain migrates continue, the drain's deadline, and the share of new requests its targets take —
//! and the submission follows the update to its end. It writes no revision: the update's revision
//! states the package that started the update, and the submitted options govern the update in
//! flight alone. The same holds for a controller's answer during a trial that changes only these
//! options.

use crate::config::{Config, UpdateConfig};
use crate::package::Package;

/// The options of `update_config` a submission steers an epoch update in flight by.
pub(crate) const STEERED: [&str; 4] = [
    "update_config.previous_epoch",
    "update_config.in_flight",
    "update_config.drain_s",
    "update_config.share",
];

/// `config` with the steered options of `update` ([`STEERED`]) and every other option its own.
fn with_steered(config: &Config, update: &UpdateConfig) -> Config {
    let mut next = config.clone();
    next.update_config.previous_epoch = update.previous_epoch;
    next.update_config.in_flight = update.in_flight;
    next.update_config.drain_s = update.drain_s;
    next.update_config.share = update.share;
    next
}

/// The step options `submitted` steers the update that `updating` started by: `submitted`'s
/// `update_config` when the two packages differ in steered options alone ([`STEERED`], stated or
/// not), `None` when they are equal or differ in anything else (a change of its own).
pub(crate) fn steering(updating: &Package, submitted: &Package) -> Option<UpdateConfig> {
    let steered = |path: &String| STEERED.contains(&path.as_str());
    let unsteered = |package: &Package| {
        let mut paths = package.stated.paths();
        paths.retain(|path| !steered(path));
        paths
    };
    // The manifest states the options; the source's digest covers the rest of it, so a manifest
    // that differs in its options alone is the update's.
    let manifest = std::path::Path::new(crate::package::MANIFEST);
    let others = |package: &Package| {
        let mut files = package.files.clone();
        files.remove(manifest);
        files
    };
    if others(updating) != others(submitted) {
        return None;
    }
    let mut expected = updating.clone();
    expected.config = with_steered(&updating.config, &submitted.config.update_config);
    expected.stated = submitted.stated.clone();
    expected.files = submitted.files.clone();
    let differs = updating.config.update_config != expected.config.update_config;
    (differs
        && unsteered(updating) == unsteered(submitted)
        && crate::package::same(&expected, submitted))
    .then(|| submitted.config.update_config.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Stated;
    use crate::package::Source;
    use proto::admin::PreviousEpoch;

    /// A package of the default deployment stating `paths`, its options `config`.
    fn package(config: Config, paths: &[&str]) -> Package {
        Package {
            name: "deployment".to_owned(),
            source: Source {
                address: "/srv/deployment".to_owned(),
                directory: "/srv/deployment".into(),
                commit: None,
                digest: "digest".to_owned(),
                kernels: Default::default(),
                module: false,
            },
            config,
            stated: Stated::from_paths(paths.iter().map(|path| (*path).to_owned()).collect()),
            files: Default::default(),
        }
    }

    /// A package that changes the update's share and what its previous epoch keeps steers the
    /// update with those options, whether the update's package stated them or not.
    #[test]
    fn the_update_s_own_options_steer_it() {
        let updating = package(Config::default(), &["model"]);
        let mut config = Config::default();
        config.update_config.share = 0.25;
        config.update_config.previous_epoch = PreviousEpoch::Weights;
        let submitted = package(
            config,
            &[
                "model",
                "update_config.share",
                "update_config.previous_epoch",
            ],
        );

        let steered = steering(&updating, &submitted).expect("the package steers the update");
        assert_eq!(steered.share, 0.25);
        assert_eq!(steered.previous_epoch, PreviousEpoch::Weights);
    }

    /// The update's own package steers nothing, and a package that changes any other option,
    /// beside the steered ones or alone, is a change of its own.
    #[test]
    fn another_option_or_none_is_no_steer() {
        let updating = package(Config::default(), &["model"]);
        assert!(steering(&updating, &updating).is_none());

        let mut config = Config::default();
        config.update_config.share = 0.5;
        config.update_config.trial = std::time::Duration::from_secs(5);
        let submitted = package(
            config,
            &["model", "update_config.share", "update_config.trial"],
        );
        assert!(steering(&updating, &submitted).is_none());

        let mut config = Config::default();
        config.update_config.share = 0.5;
        config.max_model_len = std::num::NonZeroU32::new(1024);
        let submitted = package(config, &["model", "update_config.share", "max_model_len"]);
        assert!(steering(&updating, &submitted).is_none());
    }
}
