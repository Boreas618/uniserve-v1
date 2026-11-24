//! The built-in packages a test's engine serves: `packages/builtins` of the source tree the test
//! is built in, as a test's configuration names them ([`package`]). A test that instantiates
//! their module directly reads the tree's build of it (`registry::tree_builtins`).

use std::sync::OnceLock;

/// The built-in packages of the source tree, as a test's `EngineConfig::builtins` names them: read
/// as a deployment's daemon reads them (`compile::package::builtins`), so they are named by the
/// digest of their source, with the copy of that source and every kernel source they hold kept on
/// the host by its digest, where an engine reads them.
///
/// Their module and its device slice are loaded once per process, as an engine's start loads them
/// (`engine::modules::slice`): the host's first load builds both and keeps them under the digest,
/// and every engine a test starts with the package takes them from there and builds nothing, so
/// no build runs within the bounds of a test's waits for an engine (`crate::LONG`).
///
/// # Panics
///
/// When the built-in packages cannot be read, or their module or its device slice does not
/// build.
#[expect(
    clippy::expect_used,
    reason = "a test's built-in packages build from the tree it is built in"
)]
pub fn package() -> proto::config::Package {
    static PACKAGE: OnceLock<proto::config::Package> = OnceLock::new();
    PACKAGE
        .get_or_init(|| {
            let package = compile::package::builtins(std::path::Path::new(proto::WORKSPACE))
                .expect("the built-in packages read");
            engine::modules::slice(Some(&package)).expect("the built-in packages build");
            package
        })
        .clone()
}
