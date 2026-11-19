//! Building a module store ahead of serving: what `uniserve build-server
//! build` does.
//!
//! A store is built from package directories: each is installed into the
//! store's package root and its one module is built for its target.
//!
//! The store is a directory with the two roots a Build Server serves:
//!
//! ```text
//! <store>/packages   the installed package revisions (`--package-root`)
//! <store>/modules    the committed modules (`--store-root`)
//! ```
//!
//! Such a directory is what a release ships: a Build Server given it as a
//! read-only root serves its packages and their modules with no toolchain, so
//! a first start builds nothing.
//!
//! Building into an existing store extends it. A package whose build inputs
//! (its files and the toolchain) are unchanged since its latest installed
//! revision keeps that revision ([`BuildServer::install_if_changed`]), so
//! modules built earlier stay the ones the store serves, and only a package of
//! changed inputs is installed as a new revision, whose module is built again.
//!
//! The builds are real: cargo runs with the host's toolchain. The build runs a
//! Build Server in process, which holds the store's package root for the
//! build's length: a second build of the same store, or a server that installs
//! into it, is refused before it installs anything.

use std::path::{Path, PathBuf};

use crate::manifest::SINGLE_KEY;
use crate::protocol::{PackageRequest, Selector};
use crate::server::{BuildServer, ServerConfig};
use crate::target::Target;
use crate::{Error, Manifest, Result};

/// What a build is told of each package once it is done: its interface, its
/// backend and the number of files its module holds, or `None` when the
/// module did not build.
pub type Report<'a> = dyn FnMut(&str, &str, Option<usize>) + 'a;

/// The directory of a store that holds its installed package revisions.
pub const PACKAGES: &str = "packages";

/// The directory of a store that holds its committed modules.
pub const MODULES: &str = "modules";

/// Builds a store in the roots `config` names: the one module of each package
/// directory of `packages`, each reported to `built` once it is done. Returns
/// one line per failure: a failed prepare or resolve.
///
/// `config` is a Build Server's configuration whose package root and first
/// store root are the store's. Every path must be absolute: a build runs in the
/// installed copy of its package.
///
/// # Errors
///
/// Fails when the server cannot open, or a package cannot be installed. A
/// module that does not build is not an error here: it is reported with no
/// files and among the failures.
pub fn build(
    config: &ServerConfig,
    packages: &[PathBuf],
    built: &mut Report<'_>,
) -> Result<Vec<String>> {
    let server = BuildServer::open(config)?;
    let mut failures = Vec::new();
    for directory in packages {
        let (backend, manifest) = install_package(&server, directory)?;
        let files = build_package(&server, &manifest.op, &backend, &mut failures);
        built(&manifest.op, &backend, files);
    }
    Ok(failures)
}

/// Prepares the latest revision of `op`'s `backend` and resolves its one
/// module: returns the number of files the module holds, or adds a line to
/// `failures` and returns `None` when it did not build.
fn build_package(
    server: &BuildServer,
    op: &str,
    backend: &str,
    failures: &mut Vec<String>,
) -> Option<usize> {
    let request = PackageRequest {
        op: op.to_owned(),
        selector: Selector::Latest {
            backend: backend.to_owned(),
            arguments: toml::Table::new(),
        },
    };
    let revision = match server.prepare(&[request]) {
        Ok(mut prepared) => prepared.remove(0).1,
        Err(error) => {
            failures.push(format!("{op} {backend}: prepare: {error}"));
            return None;
        }
    };
    match server.resolve(op, &revision, &Target::wasm(), SINGLE_KEY, &mut |_| {}) {
        Ok(module) => Some(module.files.len()),
        Err(error) => {
            failures.push(format!("{op} {backend}: resolve: {error}"));
            None
        }
    }
}

/// Makes the package in `directory` installed, at its latest revision when
/// that one was installed from the same build inputs, and returns its backend
/// and manifest.
fn install_package(server: &BuildServer, directory: &Path) -> Result<(String, Manifest)> {
    let installed = server.install_if_changed(directory)?;
    let manifest = Manifest::load(directory).map_err(|source| Error::Manifest {
        package: directory.to_path_buf(),
        source: Box::new(source),
    })?;
    Ok((installed.backend, manifest))
}
