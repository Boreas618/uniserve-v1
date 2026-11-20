//! What the engine's tests serve a media deployment with: the family the MiniMax-H3
//! package's module makes of a released checkpoint (`testkit::layouts::package`).

use std::path::{Path, PathBuf};

use nn::family::Family;

/// The family the package's module makes of the checkpoint at `checkpoint`.
///
/// # Panics
///
/// When the module does not build or registers no video model for the checkpoint's
/// architecture.
pub(crate) fn video_family(checkpoint: &Path) -> Family {
    crate::package::pipeline::family(&testkit::layouts::package(), checkpoint)
        .unwrap_or_else(|error| panic!("the package's family of {}: {error}", checkpoint.display()))
        .expect("the package registers a video model for the checkpoint's architecture")
}

/// The checkpoint a launch serves.
pub(crate) fn checkpoint(launch: &proto::config::EngineArgs) -> PathBuf {
    PathBuf::from(&launch.engine_config.model.model)
}
