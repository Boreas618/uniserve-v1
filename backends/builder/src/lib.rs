//! The compile cache: what a kernel package's `module(source, constants)` is compiled through.
//!
//! A kernel's source lies in its package ([`hlse::compute::Source`]), and its `launch` names
//! the constants the source is compiled with for one call ([`hlse::compute::Constant`]). The base
//! computes the call's [`Key`], the
//! digest of the source, what it includes, the constants, the toolchain's identity and the GPU
//! model, and finds the module under that key in the cache's roots ([`Cache`]): shared read-only
//! roots first, then a local writable one. What no root holds is compiled by a compile job
//! ([`Jobs`]), a process of the compile environment ([`Environment`]) bounded in parallelism and
//! in reserved memory, and published into the writable root atomically.
//!
//! Compilation happens while the base prepares, never while it serves: the base learns which
//! modules a deployment needs by running each bucket's forward on the meta backend, where every
//! `module` call is recorded instead of compiled, and compiles that list before the first step
//! or an update's switch.
//!
//! The crate also holds the two mechanisms every native toolchain path of the base shares: the
//! confined, bounded process every piece of package code runs in ([`child`], the toolchain
//! confinement assumption), and the seals that let a base process trust an artifact another one
//! wrote ([`seal`]); and what a package's module is built from ([`package`]): the source every
//! process that serves the package names it by, through one digest, and the copy of that source
//! each host builds from; and the sysroot ([`sysroot`]), the directory of the built-in packages and
//! the compile environment an executable serves with.

mod cache;
pub mod cargo;
pub mod child;
pub mod environment;
mod jobs;
mod key;
pub mod package;
pub mod seal;
mod source;
pub mod sysroot;
mod target;

use std::path::{Path, PathBuf};

pub use cache::{BuildRecord, COMMITTED, Cache, KeyLock, TOOLCHAIN};
pub use environment::{
    Availability, Cuda, Cudnn, Environment, HostCompiler, Kernels, PROJECT, Toolchain,
};
pub use jobs::{Jobs, Request, validate_workspace_path};
pub use key::{Build, Key, Toolchains, digest};
pub use source::{File, Kind};
pub use target::{Target, TargetConfig};

/// The Cargo package manifest filename (`Cargo.toml`), shared by package discovery and sysroot
/// verification.
pub const MANIFEST: &str = "Cargo.toml";

/// The compile cache's errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file of a root, a temporary directory, a lock or a log.
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// A source or output path attempted to escape the compile job's workspace (toolchain
    /// confinement).
    #[error("path `{path}` escapes compile workspace: {reason}")]
    WorkspacePath { path: String, reason: String },

    /// The constants a module was asked with.
    #[error("{0}")]
    Constants(String),

    /// A GPU target the description does not state.
    #[error("{0}")]
    Target(String),

    /// The host has no toolchain of the kind a source needs, or no environment at all.
    #[error("{}: {message}", kind.map_or("the compile environment", Kind::name))]
    Toolchain { kind: Option<Kind>, message: String },

    /// A compile job failed.
    #[error("compiling {name} ({key}) failed: {log}")]
    Job {
        key: String,
        name: String,
        log: String,
    },

    /// Compilation was cancelled by the caller before completion.
    #[error("compile job was cancelled")]
    Cancelled,

    /// A toolchain child could not run: the host cannot confine it, or it cannot start.
    #[error(transparent)]
    Child(#[from] child::Error),

    /// A sealed artifact, or its seal record, is not there.
    #[error("{} is not sealed", .0.display())]
    Unsealed(PathBuf),

    /// A sealed artifact does not match its seal record, holds an unsupported entry, or its record
    /// was not sealed under the expected key.
    #[error("{}: {reason}", path.display())]
    Altered { path: PathBuf, reason: String },
}

impl Error {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_owned(),
            source,
        }
    }

    pub(crate) fn altered(path: &Path, reason: impl Into<String>) -> Self {
        Self::Altered {
            path: path.to_owned(),
            reason: reason.into(),
        }
    }
}

/// The compile cache's result.
pub type Result<T> = std::result::Result<T, Error>;
