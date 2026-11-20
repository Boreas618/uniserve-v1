//! The compile cache: what a kernel package's `module(source, constants)` is compiled through.
//!
//! A kernel's source lies in its package ([`Source`]), and its `launch` names the constants the
//! source is compiled with for one call ([`Constant`]). The base computes the call's [`Key`], the
//! digest of the source, what it includes, the constants, the toolchain's identity and the GPU
//! model, and finds the module under that key in the cache's roots ([`Cache`]): shared read-only
//! roots first, then a local writable one. What no root holds is compiled by a compile job
//! ([`Jobs`]), a process of the compile environment ([`Environment`]) bounded in parallelism and
//! in reserved memory, and published into the writable root atomically.
//!
//! Compilation happens while the base prepares, never while it serves: the base learns which
//! modules a deployment needs by running each bucket's forward on the meta backend, where every
//! `module` call is recorded instead of compiled, and compiles that list before the first step
//! or an update's switch (`specs/design.md` §7).

mod cache;
mod environment;
mod jobs;
mod key;
mod source;
mod target;

use std::path::{Path, PathBuf};

pub use cache::{COMMITTED, Cache, Record, TOOLCHAIN};
pub use environment::{Cuda, Cudnn, Entry, Environment, Kernels, PROJECT, Toolchain};
pub use jobs::{DEFAULT_JOB_TIMEOUT, JobLimits, Jobs, Request, validate_workspace_path};
pub use key::{Build, Key};
pub use source::{Constant, File, Kind, OwnedConstant, OwnedSource, Source, Value};
pub use target::{Facts, Target};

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

    /// A source or output path attempted to escape the compile job's workspace (J1).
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
}

impl Error {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_owned(),
            source,
        }
    }
}

/// The compile cache's result.
pub type Result<T> = std::result::Result<T, Error>;
