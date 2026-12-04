//! The sysroot: the directory that holds the sources an `hlse` executable serves with.
//!
//! A deployment is served with the built-in packages (`packages/builtins`, [`BUILTINS`]), whose
//! module every engine builds from their source, and a deployment's own package names the
//! interface crate and the packages it is composed of by path. Kernels compile in the compile
//! environment, the locked Python project [`crate::PROJECT`]. All of them are files the
//! executable reads as it serves, laid out as the HLSE repository lays them out: the
//! workspace manifest, its lockfile and pinned toolchain at the root, every package under
//! `packages/`, the interface crate under `sdk/hlse`, and the compile environment's project
//! under `backends/compile/python`. That directory is the executable's sysroot, as rustc's
//! sysroot holds the standard library it links: a checkout of the repository is one, and an
//! installation holds one beside its executable.
//!
//! The executable locates it once ([`locate`]), by the first of:
//!
//! 1. `HLSE_SYSROOT` ([`VARIABLE`]), a directory the operator names explicitly;
//! 2. the live source of a development build: the checkout the executable was compiled in, for a
//!    build with the `live-source` feature (the `hlse` executable's default, which a Cargo
//!    build in a checkout and an editable install have, and an installation is built without);
//! 3. the installation's: `share/hlse` ([`DATADIR`]) of the prefix whose `bin` holds the
//!    executable (`<prefix>/bin/hlse`), as Go finds its root beside its executable.
//!
//! An installation therefore serves the sources it was installed with wherever its prefix is
//! moved, and the checkout that built it can be edited or removed. Every process of an
//! executable locates the same sysroot: the daemon reads the built-in packages there, and each
//! engine the daemon starts from the same image (with the daemon's environment) finds the
//! compile environment there.
//!
//! A command that updates a deployment states the sysroot its executable serves with by what its
//! environment names ([`Named`]): the daemon executes the command's executable, or its own image
//! when that is the command's, with [`VARIABLE`] as the command's environment states it, so the
//! deployment moves to the sysroot the command locates. The engines' build is the executable's
//! build and the compile environment's lock in its sysroot ([`engine_build`]), so engines a
//! daemon of another sysroot starts are of another build than the serving ones only when that
//! sysroot locks another compile environment; another path to the same sources is the same build.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context as _, ensure};
use serde::{Deserialize, Serialize};

/// The variable that names the sysroot explicitly, over the executable's own.
pub const VARIABLE: &str = "HLSE_SYSROOT";

/// The sysroot of an installation, relative to its prefix: the prefix's data directory of
/// HLSE, as the GNU coding standards' `$(datadir)/<package>` places a program's
/// architecture-independent data.
pub const DATADIR: &str = "share/hlse";

/// The built-in packages' root package, relative to the sysroot.
pub const BUILTINS: &str = "packages/builtins";

/// How the sysroot was found: what names it, which a process reports with the path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// [`VARIABLE`] names it.
    Variable,
    /// The checkout a development build was compiled in.
    LiveSource,
    /// The prefix the executable is installed in.
    Prefix,
}

impl std::fmt::Display for Origin {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Variable => VARIABLE,
            Self::LiveSource => "the live source of a development build",
            Self::Prefix => "the installation prefix",
        })
    }
}

/// A located sysroot: its directory, which holds the built-in packages, and what named it.
#[derive(Clone, Debug)]
pub struct Sysroot {
    path: PathBuf,
    origin: Origin,
}

impl Sysroot {
    /// The sysroot at `path`, named by `origin`.
    ///
    /// # Errors
    ///
    /// `path` holds no built-in packages (`packages/builtins/Cargo.toml`), the one file every
    /// deployment's preparation reads there.
    pub fn at(path: &Path, origin: Origin) -> anyhow::Result<Self> {
        let manifest = path.join(BUILTINS).join(crate::MANIFEST);
        ensure!(
            manifest.is_file(),
            "{} (named by {origin}) is no HLSE sysroot: it holds no {}",
            path.display(),
            manifest.display()
        );
        Ok(Self {
            path: path.to_path_buf(),
            origin,
        })
    }

    /// The sysroot's directory.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What named the sysroot.
    pub fn origin(&self) -> Origin {
        self.origin
    }
}

/// The checkout a development build was compiled in, which it serves as its live source.
#[cfg(feature = "live-source")]
const LIVE_SOURCE: Option<&str> = Some(proto::WORKSPACE);

/// A build without the `live-source` feature (an installation) names no checkout.
#[cfg(not(feature = "live-source"))]
const LIVE_SOURCE: Option<&str> = None;

/// The sysroot of this process, located once (the module documentation).
///
/// # Errors
///
/// The sysroot named first is no sysroot, or no sysroot is named: a build without the live
/// source whose executable lies in no installation prefix that holds one, and no
/// [`VARIABLE`]. The message states the remedies.
pub fn locate() -> anyhow::Result<&'static Sysroot> {
    static LOCATED: OnceLock<Result<Sysroot, String>> = OnceLock::new();
    LOCATED
        .get_or_init(|| find().map_err(|error| format!("{error:#}")))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

/// What a process's environment states of the sysroot: the directory [`VARIABLE`] names, as an
/// absolute path, or nothing (the variable unset or empty), in which case the executable's own
/// sysroot serves. A command states it with the package it submits, and the daemon executes the
/// next image with it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Named {
    /// The environment names no sysroot.
    Unset,
    /// The environment names this directory.
    Path(PathBuf),
}

impl Named {
    /// What this process's environment states.
    ///
    /// # Errors
    ///
    /// The named path cannot be made absolute.
    pub fn of_process() -> anyhow::Result<Self> {
        Self::stated(std::env::var_os(VARIABLE).as_deref(), Path::new("."))
    }

    /// What an environment whose [`VARIABLE`] holds `value` states, a relative path resolved
    /// against `directory` (the working directory of the process whose environment it is).
    ///
    /// # Errors
    ///
    /// The named path cannot be made absolute.
    pub fn stated(value: Option<&std::ffi::OsStr>, directory: &Path) -> anyhow::Result<Self> {
        let Some(value) = value.filter(|value| !value.is_empty()) else {
            return Ok(Self::Unset);
        };
        let path = std::path::absolute(directory.join(value))
            .with_context(|| format!("resolving {VARIABLE}={}", Path::new(value).display()))?;
        Ok(Self::Path(path))
    }

    /// The sysroot this executable locates in an environment that states `self`.
    ///
    /// # Errors
    ///
    /// The sysroot named first is no sysroot, or none is named ([`locate`]).
    pub fn locate(&self) -> anyhow::Result<Sysroot> {
        match self {
            Self::Path(path) => Sysroot::at(path, Origin::Variable),
            Self::Unset => own(),
        }
    }
}

/// The build of the engines this executable starts, as an engine states it at its hello and an
/// epoch records it (`proto::config::EngineConfig::executable`), computed once per process.
///
/// It is what an engine runs: the executable's engine build ([`proto::ENGINE_BUILD`]) and the
/// compile environment its kernels compile in, identified by its lock ([`build_in`]). Where the
/// sysroot lies is no part of it: two sysroots of one compile lock compile every kernel alike,
/// and the built-in packages an engine builds its module from are the epoch's own record
/// (`EngineConfig::builtins`), whose change a generation takes. An executable that locates no
/// sysroot states its engine build alone.
pub fn engine_build() -> String {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD
        .get_or_init(|| match locate() {
            Ok(sysroot) => build_in(sysroot.path()),
            Err(_) => proto::ENGINE_BUILD.to_owned(),
        })
        .clone()
}

/// The engine build of this executable serving with the sysroot at `sysroot`: its engine build
/// and the SHA-256 of the compile environment's lock (`<sysroot>/backends/compile/python/uv.lock`,
/// [`crate::PROJECT`]), in hexadecimal. `uv sync --locked` brings the environment to exactly that
/// lock ([`crate::Environment::sync`]), so the lock's bytes stand for every package a kernel
/// compiles with. A sysroot whose lock cannot be read states the engine build alone; no engine of
/// it compiles, since its environment cannot be synced.
pub fn build_in(sysroot: &Path) -> String {
    use sha2::{Digest as _, Sha256};

    match std::fs::read(sysroot.join(crate::PROJECT).join("uv.lock")) {
        Ok(lock) => format!(
            "{} {}",
            proto::ENGINE_BUILD,
            crate::key::hex(&Sha256::digest(&lock))
        ),
        Err(_) => proto::ENGINE_BUILD.to_owned(),
    }
}

/// Finds the sysroot by the order of the module documentation.
fn find() -> anyhow::Result<Sysroot> {
    Named::of_process()?.locate()
}

/// The executable's own sysroot, which serves when no [`VARIABLE`] names one: its live source or
/// its installation's.
fn own() -> anyhow::Result<Sysroot> {
    if let Some(checkout) = LIVE_SOURCE {
        return Sysroot::at(Path::new(checkout), Origin::LiveSource);
    }

    // The executable as it was installed (also when it runs from a resident copy of that file),
    // with every symbolic link resolved: an installation that links its executable onto `PATH`
    // from elsewhere is found by the file itself.
    let executable = service::image::installed_path()
        .and_then(std::fs::canonicalize)
        .context("finding this process's executable")?;
    let prefix = executable
        .parent()
        .and_then(Path::parent)
        .with_context(|| format!("{} lies in no prefix", executable.display()))?;
    let installed = prefix.join(DATADIR);
    Sysroot::at(&installed, Origin::Prefix).with_context(|| {
        format!(
            "{} is no installation that holds its sources: install HLSE into a prefix \
             (`pip install` of the repository, which places the executable in `<prefix>/bin` \
             and its sysroot in `<prefix>/{DATADIR}`), or name a checkout or an installed \
             sysroot in {VARIABLE}",
            executable.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sysroot whose compile environment is locked by `lock`.
    fn sysroot(lock: &str) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join(crate::PROJECT);
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(project.join("uv.lock"), lock).unwrap();
        root
    }

    /// Engines compile alike in two sysroots of one compile lock, wherever each lies, so their
    /// builds are one; a sysroot that locks another compile environment is another build.
    #[test]
    fn the_engine_build_is_the_executable_and_the_compile_lock_not_the_sysroots_path() {
        let serving = sysroot("version = 1\n");
        let moved = sysroot("version = 1\n");
        let relocked = sysroot("version = 2\n");

        let build = build_in(serving.path());
        assert!(build.starts_with(&format!("{} ", proto::ENGINE_BUILD)));
        assert!(!build.contains(&serving.path().display().to_string()));
        assert_eq!(build, build_in(moved.path()));
        assert_ne!(build, build_in(relocked.path()));
    }
}
