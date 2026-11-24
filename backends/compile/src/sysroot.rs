//! The sysroot: the directory that holds the sources an `evoserve` executable serves with.
//!
//! A deployment is served with the built-in packages (`packages/builtins`, [`BUILTINS`]), whose
//! module every engine builds from their source, and a deployment's own package names the
//! interface crate and the packages it is composed of by path. Kernels compile in the compile
//! environment, the locked Python project [`crate::PROJECT`]. All of them are files the
//! executable reads as it serves, laid out as the EvoServe repository lays them out: the
//! workspace manifest, its lockfile and pinned toolchain at the root, every package under
//! `packages/`, the interface crate under `sdk/evoserve`, and the compile environment's project
//! under `backends/compile/python`. That directory is the executable's sysroot, as rustc's
//! sysroot holds the standard library it links: a checkout of the repository is one, and an
//! installation holds one beside its executable.
//!
//! The executable locates it once ([`locate`]), by the first of:
//!
//! 1. `EVOSERVE_SYSROOT` ([`VARIABLE`]), a directory the operator names explicitly;
//! 2. the live source of a development build: the checkout the executable was compiled in, for a
//!    build with the `live-source` feature (the `evoserve` executable's default, which a Cargo
//!    build in a checkout and an editable install have, and an installation is built without);
//! 3. the installation's: `share/evoserve` ([`DATADIR`]) of the prefix whose `bin` holds the
//!    executable (`<prefix>/bin/evoserve`), as Go finds its root beside its executable.
//!
//! An installation therefore serves the sources it was installed with wherever its prefix is
//! moved, and the checkout that built it can be edited or removed. Every process of an
//! executable locates the same sysroot: the daemon reads the built-in packages there, and each
//! engine the daemon starts from the same image (with the daemon's environment) finds the
//! compile environment there.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context as _, ensure};

/// The variable that names the sysroot explicitly, over the executable's own.
pub const VARIABLE: &str = "EVOSERVE_SYSROOT";

/// The sysroot of an installation, relative to its prefix: the prefix's data directory of
/// EvoServe, as the GNU coding standards' `$(datadir)/<package>` places a program's
/// architecture-independent data.
pub const DATADIR: &str = "share/evoserve";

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
        let manifest = path.join(BUILTINS).join(crate::package::MANIFEST);
        ensure!(
            manifest.is_file(),
            "{} (named by {origin}) is no EvoServe sysroot: it holds no {}",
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

/// Finds the sysroot by the order of the module documentation.
fn find() -> anyhow::Result<Sysroot> {
    if let Some(named) = std::env::var_os(VARIABLE).filter(|named| !named.is_empty()) {
        let path = std::path::absolute(&named)
            .with_context(|| format!("resolving {VARIABLE}={}", Path::new(&named).display()))?;
        return Sysroot::at(&path, Origin::Variable);
    }
    if let Some(checkout) = LIVE_SOURCE {
        return Sysroot::at(Path::new(checkout), Origin::LiveSource);
    }

    // The executable as the kernel names it, with every symbolic link resolved: an installation
    // that links its executable onto `PATH` from elsewhere is found by the file itself.
    let executable = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .context("finding this process's executable")?;
    let prefix = executable
        .parent()
        .and_then(Path::parent)
        .with_context(|| format!("{} lies in no prefix", executable.display()))?;
    let installed = prefix.join(DATADIR);
    Sysroot::at(&installed, Origin::Prefix).with_context(|| {
        format!(
            "{} is no installation that holds its sources: install EvoServe into a prefix \
             (`pip install` of the repository, which places the executable in `<prefix>/bin` \
             and its sysroot in `<prefix>/{DATADIR}`), or name a checkout or an installed \
             sysroot in {VARIABLE}",
            executable.display()
        )
    })
}
