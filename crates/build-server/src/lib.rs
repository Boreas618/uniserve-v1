//! The Build Server (design section 6): it compiles package revisions, keeps
//! them, and hands them out.
//!
//! One process per deployment on each of its nodes, beside the deployment's
//! daemon and Storage Server there: a server of the deployment (`service::host`)
//! on its [`socket`], started as `uniserve build-server serve --deployment NAME`
//! by the deployment's daemon when none serves. It compiles and keeps its
//! modules in the deployment's own directories, so no deployment builds for or
//! reads the store of another; a release's read-only stores are read by every
//! deployment that names them. It does three things: compile a program package
//! into its wasm32 module, keep the modules, and answer `install`, `prepare`,
//! `resolve` and `list` on its Unix socket. It allocates no device memory, and
//! it is not on the serving path: a process asks it for a module when it
//! starts and when a package revision changes. A server takes the serving
//! packages and the program SDK from the source tree it is started with
//! ([`tree`]).
//!
//! The pieces of the design:
//!
//! - [`server`]: the object model of section 6.2, and `install`, `prepare`,
//!   `resolve` and `list` (section 6.3).
//! - [`store`]: the module store of section 5.3, whose paths are made of the
//!   interface's and backend's names, the revision, the digest of its build
//!   inputs, the target and the module's key, and whose every directory ends
//!   in a `.committed` mark.
//! - [`inputs`]: what a module is built from (the package's files and the
//!   toolchain) and the digest that names it.
//! - [`snapshot`]: the files an installation takes of a package, which is its
//!   whole workspace, and the vendored sources of its lockfile.
//! - [`build`]: `uniserve build-server build`, which fills a store with the
//!   modules of package directories.
//! - [`builder`]: the compile queue of section 6.2, with its deduplication by
//!   module path and its host-memory limit.
//! - [`source`] and [`toolchain`]: how a package's workspace becomes its
//!   module through a cargo build, and the toolchain that compiles it.
//! - [`target`]: what a module is compiled for.
//! - [`manifest`]: the `package.toml` of section 5.2.
//! - [`protocol`]: the Protobuf protocol and its client, which the daemon and
//!   the main process use.
//!
//! The package revisions it serves are `proto::module`'s (section 5.1), which
//! the daemon and the main process name them with too.

pub mod build;
pub mod builder;
pub mod command;
pub mod inputs;
pub mod manifest;
pub mod protocol;
pub mod server;
pub mod snapshot;
pub mod source;
pub mod store;
pub mod target;
pub mod toolchain;
pub mod tree;

pub use builder::{BuildState, Limits};
pub use manifest::{Manifest, ManifestError};
pub use protocol::{
    Client, Module, ModuleEntry, ModuleFile, PackageEntry, PackageRequest, Progress, Selector,
};
pub use server::{BuildServer, ServerConfig};
pub use store::{ModulePath, Root, Store};
pub use target::Target;

/// The server name of the Build Server: its command and the name of its socket and the files
/// beside it in its deployment's runtime directory.
pub const SERVICE: &str = "build-server";

/// The socket of the Build Server of `deployment` in the runtime directory `runtime` (the
/// user's, [`service::RuntimeDirectory::of_user`], on every node): `build-server.sock` in the
/// deployment's runtime directory ([`service::RuntimeDirectory::deployment`]), where the running
/// server also publishes its readiness record (`service::host::running`).
///
/// # Errors
///
/// Fails when `deployment` names no deployment's directory, or it cannot be created.
pub fn socket(
    runtime: &service::RuntimeDirectory,
    deployment: &str,
) -> std::io::Result<std::path::PathBuf> {
    Ok(runtime.deployment(deployment)?.socket(SERVICE))
}

/// A Build Server's readiness record: its socket (`build`) and the settings it serves with, which
/// the deployment's daemon compares with the settings its deployment states.
pub type Readiness = service::Readiness<command::Settings>;

/// The readiness record of a Build Server of this process serving on `socket` with `settings`,
/// whose socket the record states as `socket`.
pub fn readiness(socket: &std::path::Path, settings: &command::Settings) -> Readiness {
    service::Readiness::of_process(
        service::State::Serving,
        None,
        service::Endpoints {
            build: Some(service::Endpoint::unix(socket)),
            ..service::Endpoints::default()
        },
        settings.clone(),
    )
}

use std::path::PathBuf;

/// Why an operation of the Build Server failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("build server I/O: {0}")]
    Io(#[from] std::io::Error),
    /// The package's files do not say what [`manifest`] requires.
    #[error("package {package}: {source}")]
    Manifest {
        /// The package's directory.
        package: PathBuf,
        #[source]
        source: Box<ManifestError>,
    },
    /// The request needs the upstream Build Server, and this one is not it.
    #[error("the build server refused: {reason}")]
    Refused {
        reason: String,
        /// Where the upstream Build Server is, when the request needed it.
        upstream: Option<String>,
    },
    /// The peer sent something this build does not expect.
    #[error("the build server responded out of protocol: {0}")]
    Protocol(String),
    /// No such package revision was installed.
    #[error("no {op} package of backend {backend} at revision {revision}")]
    UnknownRevision {
        op: String,
        backend: String,
        revision: u32,
    },
    /// No revision of a backend is installed for an interface.
    #[error("no {op} package of backend {backend} is installed")]
    NotInstalled { op: String, backend: String },
    /// A module could not be built or found.
    #[error("building {op} {backend} revision {revision} for {target} {descriptor}: {message}")]
    Build {
        op: String,
        backend: String,
        revision: u32,
        target: String,
        descriptor: String,
        message: String,
    },
    /// A store build failed somewhere: the packages whose module did not
    /// build, and how many prepares or resolves failed in all.
    #[error(
        "{failures} build failure(s), and {} of {total} modules did not build: [{}]",
        packages.len(),
        packages.join(", ")
    )]
    Unbuilt {
        /// Each package whose module did not build, as its directory.
        packages: Vec<String>,
        /// How many packages the build was given.
        total: usize,
        /// How many failures the build reported.
        failures: usize,
    },
    /// The toolchain is missing, or is not the one a revision was installed
    /// for.
    #[error("toolchain cargo: {message}")]
    Toolchain { message: String },
}

/// What an operation of the Build Server returns.
pub type Result<T> = std::result::Result<T, Error>;
