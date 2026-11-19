//! A program package's manifest, `package.toml` (design section 5.2).
//!
//! A package of the Build Server is a program: a crate of a Cargo workspace,
//! built for wasm32 from the snapshot an installation takes of the whole
//! workspace (`crate::snapshot`). Its manifest says what is particular to the
//! package: the interface it fills and the implementation's name, and its
//! parameters with their defaults. Everything else is fixed by the kind of
//! package it is: cargo builds it, at the compiler release the
//! `rust-toolchain.toml` of its workspace snapshot selects, into one wasm32
//! module ([`SINGLE_KEY`]), whose own section states the kind of program and
//! the interface version it implements (`scheduling::program::SECTION`).
//!
//! A revision fixes all of these (design section 5.1): any change to the
//! workspace or the toolchain is a new installation and a new revision, and an
//! installed revision is never overwritten. The revision records them as its
//! build inputs ([`crate::inputs`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Why a package manifest is not usable.
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("reading {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("parsing {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("{0}")]
    Invalid(String),
}

/// The key of the one module a package builds: a program fills a whole
/// interface, so its revision has one module, for one target
/// ([`crate::target::Target::wasm`]).
pub const SINGLE_KEY: &str = "default";

/// One package's manifest: `package.toml` at the package root.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The interface the package fills, the first name of its module paths:
    /// [`proto::module::PROGRAM`] for the release's programs and a policy
    /// package's program crates.
    pub op: String,
    /// The implementation's name, which a deployment selects it by.
    pub backend: String,
    /// The package revision's parameters and their default values (design
    /// section 5.2). An argument the configuration gives replaces its default.
    #[serde(default)]
    pub parameters: BTreeMap<String, toml::Value>,
}

impl Manifest {
    /// The manifest's file name at a package's root.
    pub const FILE: &str = "package.toml";

    /// The manifest of the package at `root`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read, does not parse as a manifest, or
    /// names no interface or implementation.
    pub fn load(root: &Path) -> Result<Self, ManifestError> {
        let path = root.join(Self::FILE);
        let text = std::fs::read_to_string(&path).map_err(|source| ManifestError::Read {
            path: path.clone(),
            source,
        })?;
        let manifest: Manifest = toml::from_str(&text).map_err(|source| ManifestError::Parse {
            path: path.clone(),
            source,
        })?;
        if manifest.op.is_empty() || manifest.backend.is_empty() {
            return Err(ManifestError::Invalid(
                "the interface (`op`) and implementation (`backend`) names must not be empty"
                    .into(),
            ));
        }
        Ok(manifest)
    }
}
