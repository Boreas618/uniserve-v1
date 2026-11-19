//! What a module is built from, and the digest that names it in the store.
//!
//! A module's bytes are determined by its package's files, which for a program
//! are its whole workspace snapshot (`crate::snapshot`), and by the toolchain
//! that builds them, cargo at the release the snapshot's `rust-toolchain.toml`
//! selects. An installed revision records both as [`Inputs`]: the digest of
//! the package's files, and the identity of the toolchain that builds them
//! ([`crate::toolchain::identity`]). A module's store path names
//! [`Inputs::digest`], so a module is found only where both are what it was
//! built from: a revision installed in another package root under the same
//! number, or a toolchain upgrade, never reaches a module of other inputs.
//!
//! The record lives in the revision's directory as [`RECORD`], written by
//! `install` before the directory is published, so a revision and its record
//! appear together; a read-only package root mounted on another host carries
//! it to the hosts that serve the upstream's modules without a toolchain.

use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Result};

/// The file of an installed revision that records its build inputs.
pub const RECORD: &str = ".inputs";

/// The file of an installed revision that records where its sources came from
/// ([`Origin`]).
pub const ORIGIN: &str = ".origin";

/// The build inputs of one installed revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inputs {
    /// The SHA-256 of the package's files ([`crate::snapshot::files_digest`]),
    /// in hex.
    pub package: String,
    /// The toolchain that builds the package, as
    /// [`crate::toolchain::identity`] states it: cargo and its release.
    pub toolchain: String,
}

impl Inputs {
    /// The inputs of the package in `directory`, built by `toolchain`: the
    /// digest of what an installation of it holds
    /// ([`crate::snapshot::package_files`]).
    ///
    /// # Errors
    ///
    /// Fails when the package's files cannot be read.
    pub fn of(directory: &Path, toolchain: String) -> Result<Inputs> {
        let files = crate::snapshot::package_files(directory)?;
        Ok(Inputs {
            package: crate::snapshot::files_digest(&files)?,
            toolchain,
        })
    }

    /// The digest a module of these inputs is stored under: the SHA-256 of the
    /// package digest and the toolchain identity, in hex.
    pub fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.package.as_bytes());
        hasher.update([0]);
        hasher.update(self.toolchain.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// The record of the revision in `directory`, which every installed
    /// revision holds.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be read or parsed.
    pub fn read(directory: &Path) -> Result<Inputs> {
        let path = directory.join(RECORD);
        let text = fs::read_to_string(&path).map_err(|error| {
            Error::Io(io::Error::new(
                error.kind(),
                format!("{}: {error}", path.display()),
            ))
        })?;
        toml::from_str(&text).map_err(|error| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {error}", path.display()),
            ))
        })
    }

    /// Writes this record into the revision directory `directory`, fsynced.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be written.
    pub fn write(&self, directory: &Path) -> Result<()> {
        let text = toml::to_string(self).map_err(|error| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                error.to_string(),
            ))
        })?;
        let path = directory.join(RECORD);
        fs::write(&path, text)?;
        fs::File::open(&path)?.sync_all()?;
        Ok(())
    }
}

/// Where an installed revision's sources came from: the git commit of the tree
/// it was installed from, and whether that tree's files were the commit's.
///
/// It is no build input (the digest of the files is): it says whether a
/// revision's modules are built from a commit, and so whether a release that
/// holds the commit holds them (`uniserve_replica_module`). A revision of
/// files outside any repository, such as a policy package's own program crate,
/// has no commit and is not clean.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    /// The commit `HEAD` named, in hex; `None` outside a git repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// Whether the tree held exactly the commit's files: no change, staged or
    /// not, and no untracked file under it. Never true without a commit.
    #[serde(default)]
    pub clean: bool,
}

impl Origin {
    /// The origin of the sources under `root`, as git sees them: the commit
    /// `HEAD` names and whether `git status` reports nothing under `root`. A
    /// directory outside a repository, or a host without git, has no commit.
    pub fn of(root: &Path) -> Origin {
        let git = |arguments: &[&str]| {
            std::process::Command::new("git")
                .arg("-C")
                .arg(root)
                .args(arguments)
                .output()
                .ok()
                .filter(|output| output.status.success())
                .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        };
        let Some(commit) =
            git(&["rev-parse", "--verify", "HEAD"]).filter(|commit| !commit.is_empty())
        else {
            return Origin::default();
        };
        // Untracked files count: cargo packages them, and a snapshot of a
        // directory holds them.
        let clean = git(&["status", "--porcelain", "--untracked-files=all", "--", "."])
            .is_some_and(|status| status.is_empty());
        Origin {
            commit: Some(commit),
            clean,
        }
    }

    /// The origin recorded in the revision directory `directory`; a revision
    /// installed with no record has none ([`Origin::default`]).
    ///
    /// # Errors
    ///
    /// Fails when the record exists and cannot be read or parsed.
    pub fn read(directory: &Path) -> Result<Origin> {
        let path = directory.join(ORIGIN);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Origin::default()),
            Err(error) => {
                return Err(Error::Io(io::Error::new(
                    error.kind(),
                    format!("{}: {error}", path.display()),
                )));
            }
        };
        toml::from_str(&text).map_err(|error| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {error}", path.display()),
            ))
        })
    }

    /// Writes this record into the revision directory `directory`, fsynced:
    /// through a file renamed into place, so a record is whole or the one
    /// before it.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be written.
    pub fn write(&self, directory: &Path) -> Result<()> {
        let text = toml::to_string(self).map_err(|error| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                error.to_string(),
            ))
        })?;
        let staged = directory.join(format!("{ORIGIN}.new"));
        fs::write(&staged, text)?;
        fs::File::open(&staged)?.sync_all()?;
        fs::rename(&staged, directory.join(ORIGIN))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record reads back as written, and a module's digest changes with either input.
    #[test]
    fn a_record_reads_back_and_its_digest_names_both_inputs() {
        let directory = tempfile::tempdir().unwrap();
        let inputs = Inputs {
            package: "ab".repeat(32),
            toolchain: "cargo 1.99.1".to_owned(),
        };
        assert!(Inputs::read(directory.path()).is_err());
        inputs.write(directory.path()).unwrap();
        assert_eq!(Inputs::read(directory.path()).unwrap(), inputs);

        let other_toolchain = Inputs {
            toolchain: "cargo 1.99.2".to_owned(),
            ..inputs.clone()
        };
        let other_package = Inputs {
            package: "ef".repeat(32),
            ..inputs.clone()
        };
        assert_ne!(inputs.digest(), other_toolchain.digest());
        assert_ne!(inputs.digest(), other_package.digest());
        assert_eq!(inputs.digest().len(), 64);
    }
}
