//! Each node's copy of the source a deployment's module is built from (`docs/architecture.md`,
//! "The deployment's module").
//!
//! A deployment of several nodes serves one package, which the command names on the leader's
//! host. The leader keeps a copy of what the package's module is built from (the root package,
//! the path packages it depends on, their workspaces' manifests, the lockfile, and the toolchain
//! and cargo configuration of its directory: `compile::package::source`) under its digest
//! ([`service::source_copy`]), and sends it to every other node before an engine there builds the
//! module: before each engine's launch on a node, and before each generation's preparation or
//! program swap (`proto::process::CopySource`, which the updater asks of every host of the
//! update's engines first). Every process of a node builds the module of a digest from
//! that node's copy ([`service::module_source`]), so a node builds what the leader read whatever
//! its own copy of the package holds, an update that changes the module's code reaches every
//! node, and a rollback or a relaunch builds the source its launch names however the leader's
//! directory changed since.
//!
//! The copy itself, written whole and sealed, is this host's store of module sources
//! (`compile::package::copy`), which the built-in packages' copy is kept in too: the daemon
//! carries it between nodes, and every engine of a node builds from it.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context as _, ensure};
use compile::package::copy::{held, read, write};
use sha2::Digest as _;

use super::Package;

/// Keeps the leader's copy of the source `package`'s module is built from, using `files` already
/// collected by [`super::Package::read_and_keep`] so the package tree and `cargo metadata` are
/// never resolved twice for one submission.
///
/// # Errors
///
/// Fails when the copy cannot be written.
pub(super) fn keep_source(
    package: &Package,
    files: BTreeMap<PathBuf, compile::package::Content>,
) -> anyhow::Result<()> {
    let Some(module) = &package.config.package else {
        return Ok(());
    };
    if held(&module.digest, &package.source.directory)? {
        return Ok(());
    }
    compile::package::copy::keep(&module.digest, files)
}

/// Keeps the leader's copy of the source `package`'s module is built from, when the package
/// has a module and its deployment several nodes, which the leader sends the other nodes: the
/// source read again from its directory, which must still be of the package's digest.
///
/// # Errors
///
/// The package's directory changed since it was read, or the copy cannot be written.
pub fn keep(package: &Package) -> anyhow::Result<()> {
    let Some(module) = &package.config.package else {
        return Ok(());
    };
    if held(&module.digest, &package.source.directory)? {
        return Ok(());
    }
    let compile::package::Read { digest, files, .. } = compile::package::source(
        &package.source.directory,
        compile::sysroot::locate()?.path(),
    )
    .with_context(|| {
        format!(
            "reading the package in {}",
            package.source.directory.display()
        )
    })?;
    ensure!(
        digest == module.digest,
        "the package in {} changed since it was read: its source is of digest {digest}, and the \
         package read is of {}",
        package.source.directory.display(),
        module.digest
    );
    keep_source(package, files)
}

/// The request that has node `host` hold the copy of the source `package`'s module is built
/// from (none for a deployment of no module) and every kernel source of `package` and
/// `builtins`, the packages an epoch's engines build their modules from: the copy by `package`'s
/// digest, each kernel source by its own, both with no bytes, which the leader fills from its
/// own ([`fill`]).
pub(crate) fn request(
    host: &str,
    package: Option<&proto::config::Package>,
    builtins: &proto::config::Package,
) -> proto::process::CopySource {
    let kernels = package
        .into_iter()
        .chain([builtins])
        .flat_map(|package| package.kernels.values())
        .flat_map(|files| files.values())
        .map(|digest| (digest.clone(), Vec::new()))
        .collect();
    proto::process::CopySource {
        host: host.to_owned(),
        digest: package
            .map(|package| package.digest.clone())
            .unwrap_or_default(),
        files: std::collections::HashMap::new(),
        kernels,
        directory: package
            .map(|package| package.directory.clone())
            .unwrap_or_default(),
    }
}

/// `copy`, a request the leader carries to another node, with the bytes the leader keeps: the
/// files of its copy of the source, and each kernel source the request names.
///
/// # Errors
///
/// The leader holds no copy of the source, or no kernel source of a digest the request names.
pub(crate) fn fill(copy: &mut proto::process::CopySource) -> anyhow::Result<()> {
    if !copy.digest.is_empty() {
        // The copy placed at the request's root package: the leader's tree of the digest holds
        // every placement of the source it kept, and the node verifies the files as that one.
        copy.files = read(&copy.digest, std::path::Path::new(&copy.directory))?
            .into_iter()
            .collect();
    }
    for (digest, bytes) in &mut copy.kernels {
        let kept = service::kernel_source(digest).context("naming a kernel source")?;
        *bytes = std::fs::read(&kept).with_context(|| format!("reading {}", kept.display()))?;
    }
    Ok(())
}

/// Keeps what `copy`, a request the leader filled ([`fill`]), carries to this node: the copy of
/// the source, and every kernel source by its digest.
///
/// # Errors
///
/// A copy or a kernel source that cannot be written, or bytes of another digest than they are
/// named by.
pub(crate) fn keep_copy(copy: &proto::process::CopySource) -> anyhow::Result<()> {
    if !copy.files.is_empty() {
        let files = copy.files.clone().into_iter().collect();
        write(&copy.digest, std::path::Path::new(&copy.directory), &files)?;
    }
    for (digest, bytes) in &copy.kernels {
        // The leader's own node, which the request reaches with no bytes, holds every kernel
        // source it read.
        let kept = service::kernel_source(digest).context("naming a kernel source")?;
        if kept.is_file() {
            continue;
        }
        let read = super::hex(&sha2::Sha256::digest(bytes));
        ensure!(
            read == *digest,
            "a kernel source named {digest} holds bytes of digest {read}"
        );
        compile::package::keep_kernel(digest, bytes)?;
    }
    Ok(())
}
