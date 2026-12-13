//! The deployment's package: a Rust crate, the root package of the deployment
//! (`docs/architecture.md`, "The deployment's module"; `docs/configuration.md`).
//!
//! `hlse serve <address>` names one package, a local directory or a git address. Its
//! `Cargo.toml` states the package's name, which is the deployment's, the packages the
//! deployment is composed of as ordinary `[dependencies]`, and the option values in
//! `[package.metadata.hlse]`, the table Cargo leaves to external tools: the options of
//! vLLM's and SGLang's command lines under the same names. Only the root package's options are
//! read; an option the table does not state takes its default. Its `main` composes the packages
//! by calling each one's `register`.
//!
//! [`Package::read`] resolves an address to a directory (a git address is cloned into the
//! base's cache and checked out at the commit it names), reads the manifest's options and keeps
//! the root package's own files, which a revision stores ([`revision`]). What the deployment's
//! module is built from is identified by a digest ([`Source::digest`]): the files of every path
//! package the root package depends on, transitively, and the `Cargo.lock` that pins every
//! other dependency, read by `builder::package::source`, as the built-in packages the deployment
//! is served with are (`builder::package::builtins`). A package whose dependencies reach the
//! interface crate `hlse`, directly or through another package (a probe package whose `main`
//! calls a reference probe's `register`), has a module: the engines build it from the package's
//! directory and serve what its `main` registers (`proto::config::Package`).

pub mod copy;
pub mod revision;
pub(crate) mod trace;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context as _, ensure};
pub(crate) use builder::package::MANIFEST;
use builder::package::{Content, INTERFACE, METADATA, Read};
use serde::{Deserialize, Serialize};
use sha2::Digest as _;

use crate::config::{Config, ExplicitKeys};

/// Where a package was read from and what its module is built from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    /// The address the package was named by: an absolute directory, or a git address with the
    /// reference it was checked out at (`<url>#<reference>`).
    pub address: String,
    /// The directory the package lies in: the address's directory, or the base's checkout of a
    /// git address.
    pub directory: PathBuf,
    /// The commit a git address resolved to, or the commit of the repository a local directory
    /// lies in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// The lowercase hexadecimal SHA-256 digest of what the deployment's module is built from:
    /// the lockfile, then every file of every path package the root package depends on but the
    /// files of their `kernels` directories.
    pub digest: String,
    /// The kernel sources of those path packages: each file of a package's `kernels`
    /// directory by its digest ([`proto::config::Package::kernels`]).
    #[serde(default, skip_serializing_if = "proto::config::Kernels::is_empty")]
    pub kernels: proto::config::Kernels,
    /// Whether the root package has a module: its dependencies reach the interface crate,
    /// directly or through another package (`builder::package::Read::module`). A record written
    /// before the source stated it leaves it false, and its manifest's direct dependency, which
    /// decided it when that record was read, decides it ([`Package::from_files`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub module: bool,
}

/// A deployment's package: its name, its options and the root package's files.
#[derive(Debug, Clone, PartialEq)]
pub struct Package {
    /// The package's name: the deployment's, which names its persistent state on every node.
    pub name: String,
    /// Where it was read from.
    pub source: Source,
    /// The configuration its `[package.metadata.hlse]` states, every unstated option at its
    /// default, with the module the engines build (`Config::package`) set by the base.
    pub config: Config,
    /// The option paths the table states.
    pub stated: ExplicitKeys,
    /// The root package's own files by their path relative to its directory, build products
    /// and nested repositories left out: what a revision stores of the source.
    pub files: BTreeMap<PathBuf, Vec<u8>>,
}

impl Package {
    /// Reads the package at `address`: a local directory, or a git address
    /// (`https://`, `ssh://`, `git@host:path`, `file://`, or a path ending in `.git`), with
    /// `#<reference>` naming a branch, tag or commit; the default branch when it names none.
    ///
    /// # Errors
    ///
    /// Fails when the address names neither a directory nor a repository that clones, the
    /// manifest is missing or names no package, its options are invalid, or the package's
    /// dependencies do not resolve offline (`cargo metadata --offline`).
    pub fn read(address: &str) -> anyhow::Result<Self> {
        let cache = service::cache_directory()
            .context("finding the user's cache directory")?
            .join("hlse/sources");
        Self::read_in(&cache, address)
    }

    /// Reads the package at `address` and stores the leader's source copy in one pass when the
    /// package has a module on a multi-node deployment, avoiding a redundant source scan.
    ///
    /// # Errors
    ///
    /// Fails under the same conditions as [`Self::read`] or when writing the source copy fails.
    pub fn read_and_keep(address: &str) -> anyhow::Result<Self> {
        let cache = service::cache_directory()
            .context("finding the user's cache directory")?
            .join("hlse/sources");
        let (package, source_files) = Self::read_in_with_source(&cache, address)?;
        if let Some(module) = &package.config.engine.package {
            service::logging::timed("keep", || {
                copy::keep_source(&module.digest, &package.source.directory, source_files)
            })
            .context("keeping the source of the package's module")?;
        }
        Ok(package)
    }

    /// Reads only `[package].name` from a local package directory's `Cargo.toml` without running
    /// `cargo metadata` or hashing source trees.
    ///
    /// Used by the CLI to locate a running daemon's socket before delegating package reading to
    /// that daemon; returns `None` for git addresses or unreadable manifests so the caller falls
    /// back to [`Self::read`].
    pub fn peek_local_name(address: &str) -> Option<(String, PathBuf)> {
        if is_git(address) {
            return None;
        }
        let directory = std::path::absolute(address).ok()?;
        let text = std::fs::read_to_string(directory.join(MANIFEST)).ok()?;
        let table: toml::Table = toml::from_str(&text).ok()?;
        let name = table
            .get("package")
            .and_then(toml::Value::as_table)
            .and_then(|package| package.get("name"))
            .and_then(toml::Value::as_str)?
            .to_owned();
        Some((name, directory))
    }

    /// [`Self::read`], with git addresses checked out under `cache`.
    fn read_in(cache: &Path, address: &str) -> anyhow::Result<Self> {
        Self::read_in_with_source(cache, address).map(|(package, _)| package)
    }

    /// [`Self::read_in`], also returning the files of the module's source so callers that keep a
    /// source copy do not resolve the dependency graph a second time.
    fn read_in_with_source(
        cache: &Path,
        address: &str,
    ) -> anyhow::Result<(Self, BTreeMap<PathBuf, Content>)> {
        let (address, directory, commit) = checkout(cache, address)?;
        // The executable's sysroot holds the built-in packages the package is served with, and
        // the lockfile whose registry versions a package outside it resolves to.
        let sysroot = builder::sysroot::locate()?.path();
        // The built-in packages and the commit of the repository the directory lies in (a run of
        // git) are read on threads of their own while the package is: none reads what another
        // writes.
        let (read, files, commit, builtins) = std::thread::scope(|scope| {
            let builtins = scope.spawn(|| {
                service::logging::timed("builtins", || builder::package::builtins(sysroot))
            });
            let commit = match commit {
                Some(commit) => scope.spawn(move || Some(commit)),
                None => scope.spawn(|| head_commit(&directory)),
            };
            // Deployment resolution updates a missing or confirmed-stale `Cargo.lock` while
            // read-only paths (`builtins`, `source`) never mutate lockfiles.
            let builder_cfg = proto::config::BuilderConfig::default();
            let read = service::logging::timed("source", || {
                builder::package::resolve_source(&directory, sysroot, &builder_cfg)
            })
            .with_context(|| format!("resolving the package in {}", directory.display()));
            let files = read.as_ref().ok().map(|_| {
                service::logging::timed("files", || builder::package::package_files(&directory))
            });
            (read, files, joined(commit), joined(builtins))
        });
        let Read {
            digest,
            files: source_files,
            kernels,
            module,
        } = read?;
        let files = files.context("the package's files were not read")??;
        let source = Source {
            address,
            directory,
            commit,
            digest,
            kernels,
            module,
        };
        let mut package = Self::from_files(files, source)?;
        // A package read from its directory is served with the built-in packages of this
        // executable's sysroot as they are now; a revision restores the ones it recorded.
        package.config.engine.builtins = Some(builtins?);
        Ok((package, source_files))
    }

    /// The package `files` hold, read from `source`.
    ///
    /// # Errors
    ///
    /// Fails when the files hold no manifest, the manifest names no package or states the
    /// option the base sets, or its options are invalid.
    pub fn from_files(files: BTreeMap<PathBuf, Vec<u8>>, source: Source) -> anyhow::Result<Self> {
        let manifest = files
            .get(Path::new(MANIFEST))
            .with_context(|| format!("the package holds no {MANIFEST}"))?;
        let manifest = std::str::from_utf8(manifest)
            .with_context(|| format!("the package's {MANIFEST} is not UTF-8"))?
            .parse::<toml::Table>()
            .with_context(|| format!("parsing the package's {MANIFEST}"))?;
        let package = manifest
            .get("package")
            .and_then(toml::Value::as_table)
            .with_context(|| {
                format!("the {MANIFEST} has no `[package]`: a deployment is one package")
            })?;
        let name = package
            .get("name")
            .and_then(toml::Value::as_str)
            .context("the package states no name")?
            .to_owned();
        let options = package
            .get("metadata")
            .and_then(|metadata| metadata.get(METADATA))
            .map(|options| {
                options.as_table().cloned().with_context(|| {
                    format!("`package.metadata.{METADATA}` is not a table of options")
                })
            })
            .transpose()?
            .unwrap_or_default();
        ensure!(
            !options.contains_key("package"),
            "`package.metadata.{METADATA}.package` is no option: the package is the one served"
        );
        ensure!(
            !options.contains_key("builtins"),
            "`package.metadata.{METADATA}.builtins` is no option: the built-in packages are the \
             ones of the executable's source tree"
        );
        let (mut config, stated) = crate::config::parse_table(options)
            .with_context(|| format!("in `package.metadata.{METADATA}` of {name}"))?;
        // A package whose dependencies reach the interface crate registers implementations: the
        // engines build its module from its directory, as the digest identifies it. The source's
        // reading states whether they reach it through any package; a manifest that names the
        // interface crate itself reaches it, which decides it for a recorded source that does not
        // state it (one read when only that dependency gave a package a module).
        let direct = manifest
            .get("dependencies")
            .and_then(toml::Value::as_table)
            .is_some_and(|dependencies| dependencies.contains_key(INTERFACE));
        config.engine.package = (source.module || direct).then(|| proto::config::Package {
            directory: source.directory.to_string_lossy().into_owned(),
            digest: source.digest.clone(),
            kernels: source.kernels.clone(),
        });
        Ok(Self {
            name,
            source,
            config,
            stated,
            files,
        })
    }

    /// A package named `name` of `config`'s options and no source but its manifest: what a
    /// deployment without a revision stands at, and the package of a test.
    ///
    /// # Errors
    ///
    /// Fails when the configuration has no TOML form.
    pub fn of(name: &str, config: Config) -> anyhow::Result<Self> {
        let manifest = manifest(name, &config)?;
        let files = BTreeMap::from([(PathBuf::from(MANIFEST), manifest.into_bytes())]);
        let source = Source {
            address: String::new(),
            directory: PathBuf::new(),
            commit: None,
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
            module: false,
        };
        let mut package = Self::from_files(files, source)?;
        package.config.engine.package = config.engine.package;
        package.config.engine.builtins = match config.engine.builtins {
            Some(builtins) => Some(builtins),
            None => Some(builder::package::builtins(
                builder::sysroot::locate()?.path(),
            )?),
        };
        Ok(package)
    }
}

/// `package` with `config`'s options in place of its own: the same source and the same built-in
/// packages, its manifest stating `config`'s non-default options. What a controller's returned
/// options submit, so a controller's change is of its options alone.
///
/// # Errors
///
/// Fails when the manifest does not parse, or the configuration has no TOML form.
pub fn with_config(package: &Package, config: Config) -> anyhow::Result<Package> {
    let text = package
        .files
        .get(Path::new(MANIFEST))
        .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
        .unwrap_or_default();
    let mut manifest = text
        .parse::<toml::Table>()
        .with_context(|| format!("parsing the package's {MANIFEST}"))?;
    let options = options_table(&config)?;
    let entry = manifest
        .entry("package")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let entry = entry
        .as_table_mut()
        .context("the manifest's `package` is not a table")?;
    let metadata = entry
        .entry("metadata")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()))
        .as_table_mut()
        .context("the manifest's `package.metadata` is not a table")?;
    metadata.insert(METADATA.to_owned(), toml::Value::Table(options));
    let mut files = package.files.clone();
    files.insert(
        PathBuf::from(MANIFEST),
        toml::to_string_pretty(&manifest)
            .context("printing the manifest")?
            .into_bytes(),
    );
    let mut updated = Package::from_files(files, package.source.clone())?;
    updated
        .config
        .engine
        .package
        .clone_from(&package.config.engine.package);
    // The built-in packages are no option of the manifest: the revision's own are kept, or the
    // change would replace them with none.
    updated
        .config
        .engine
        .builtins
        .clone_from(&package.config.engine.builtins);
    Ok(updated)
}

/// Whether `left` and `right` are the same package as a deployment serves it: the same name,
/// options, files, address and digest of its module's source. The commit of the repository a
/// local directory lies in is a record and no part of it: another commit of that repository
/// that leaves the package's files alone is the same package.
pub fn same(left: &Package, right: &Package) -> bool {
    let Package {
        name,
        source,
        config,
        stated,
        files,
    } = left;
    *name == right.name
        && source.address == right.source.address
        && source.directory == right.source.directory
        && source.digest == right.source.digest
        && source.kernels == right.source.kernels
        && *config == right.config
        && *stated == right.stated
        && *files == right.files
}

/// `package`'s options as TOML: its configuration's non-default options, the table its
/// manifest's `[package.metadata.hlse]` holds.
///
/// # Errors
///
/// Fails when the configuration has no TOML form.
pub fn text(package: &Package) -> anyhow::Result<String> {
    let mut config = package.config.clone();
    config.engine.package = None;
    config.engine.builtins = None;
    crate::config::printed(&config)
}

/// Writes `package`'s files into the empty or missing directory `directory`, every file and
/// directory synced to its storage before this returns ([`revision::write_tree`]).
///
/// # Errors
///
/// Fails when a file or directory cannot be written or synced.
pub fn write(package: &Package, directory: &Path) -> anyhow::Result<()> {
    let files: Vec<(PathBuf, &[u8])> = package
        .files
        .iter()
        .map(|(path, contents)| (directory.join(path), contents.as_slice()))
        .collect();
    revision::write_tree(&files)
}

/// The manifest of a package named `name` that states `config`'s options and nothing else.
fn manifest(name: &str, config: &Config) -> anyhow::Result<String> {
    let mut package = toml::Table::new();
    package.insert("name".to_owned(), toml::Value::String(name.to_owned()));
    package.insert(
        "version".to_owned(),
        toml::Value::String("0.1.0".to_owned()),
    );
    package.insert("edition".to_owned(), toml::Value::String("2024".to_owned()));
    let metadata = toml::Table::from_iter([(
        METADATA.to_owned(),
        toml::Value::Table(options_table(config)?),
    )]);
    package.insert("metadata".to_owned(), toml::Value::Table(metadata));
    let manifest = toml::Table::from_iter([("package".to_owned(), toml::Value::Table(package))]);
    toml::to_string_pretty(&manifest).context("printing the manifest")
}

/// `config`'s non-default options as a TOML table, without the modules the base sets.
fn options_table(config: &Config) -> anyhow::Result<toml::Table> {
    let mut config = config.clone();
    config.engine.package = None;
    config.engine.builtins = None;
    crate::config::printed(&config)?
        .parse::<toml::Table>()
        .context("reading the printed options")
}

/// Whether `address` names a git repository rather than a local directory.
fn is_git(address: &str) -> bool {
    let url = address.split('#').next().unwrap_or(address);
    ["https://", "http://", "ssh://", "git://", "file://", "git@"]
        .iter()
        .any(|scheme| url.starts_with(scheme))
        || (url.ends_with(".git") && !Path::new(url).join(MANIFEST).is_file())
}

/// The address as a revision records it, the directory the package lies in, and the commit a
/// git address resolved to.
fn checkout(cache: &Path, address: &str) -> anyhow::Result<(String, PathBuf, Option<String>)> {
    if !is_git(address) {
        // The package is named by its canonical directory, as the copy of its module's source
        // names every file (`builder::package::source`): a directory reached through a symbolic
        // link names the same files as the one it links to.
        let directory =
            std::fs::canonicalize(address).with_context(|| format!("resolving {address}"))?;
        ensure!(
            directory.join(MANIFEST).is_file(),
            "{} holds no {MANIFEST}: a deployment is a package",
            directory.display()
        );
        return Ok((directory.to_string_lossy().into_owned(), directory, None));
    }

    let (url, reference) = match address.split_once('#') {
        Some((url, reference)) => (url, Some(reference)),
        None => (address, None),
    };
    // One checkout per repository in the base's cache, fetched again at every read, so a later
    // run of the command sees the repository's later commits.
    let key = hex(&sha2::Sha256::digest(url.as_bytes()));
    let directory = cache.join(&key[..16]);
    if directory.join(".git").is_dir() {
        git(&directory, &["fetch", "--quiet", "--tags", "origin"])?;
    } else {
        if let Some(parent) = directory.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let parent = directory.parent().unwrap_or(Path::new("."));
        git(
            parent,
            &["clone", "--quiet", url, &directory.to_string_lossy()],
        )?;
    }
    let target = match reference {
        Some(reference) => {
            // A branch is read at the remote's head, a tag or a commit as it is.
            let remote = format!("origin/{reference}");
            if git(&directory, &["rev-parse", "--verify", "--quiet", &remote]).is_ok() {
                remote
            } else {
                reference.to_owned()
            }
        }
        None => "origin/HEAD".to_owned(),
    };
    git(&directory, &["checkout", "--quiet", "--detach", &target])?;
    let commit = git(&directory, &["rev-parse", "HEAD"])?;
    let recorded = match reference {
        Some(reference) => format!("{url}#{reference}"),
        None => url.to_owned(),
    };
    // Named by its canonical directory, as a local package is: the cache directory may lie
    // behind a symbolic link.
    let directory = std::fs::canonicalize(&directory)
        .with_context(|| format!("resolving {}", directory.display()))?;
    Ok((recorded, directory, Some(commit)))
}

/// Runs git with `arguments` in `directory` and returns what it printed, trimmed.
fn git(directory: &Path, arguments: &[&str]) -> anyhow::Result<String> {
    let output = Command::new("git")
        .current_dir(directory)
        .args(arguments)
        .output()
        .with_context(|| format!("running git {}", arguments.join(" ")))?;
    ensure!(
        output.status.success(),
        "git {} in {}: {}",
        arguments.join(" "),
        directory.display(),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// What the scoped thread `handle` returned, its panic resumed on this thread.
fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// The commit checked out in the repository `directory` lies in, when it lies in one.
fn head_commit(directory: &Path) -> Option<String> {
    git(directory, &["rev-parse", "HEAD"]).ok()
}

/// The lowercase hexadecimal form of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The identity of the executable at `path`: its GNU build ID (the `NT_GNU_BUILD_ID` note the
/// linker writes, a digest of the linked image), or, for an executable without one, the SHA-256
/// of its bytes; lowercase hexadecimal.
///
/// # Errors
///
/// Fails when the file cannot be read.
pub fn image_digest(path: &Path) -> anyhow::Result<String> {
    use std::io::Read as _;

    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // The note lies among the first pages of an ELF image, before the code.
    let mut head = Vec::with_capacity(1 << 20);
    (&mut file)
        .take(1 << 20)
        .read_to_end(&mut head)
        .with_context(|| format!("reading {}", path.display()))?;
    if let Some(id) = build_id(&head) {
        return Ok(hex(id));
    }

    let mut hasher = sha2::Sha256::new();
    hasher.update(&head);
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("reading {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

/// The descriptor of the GNU build ID note in `image`'s bytes: a note whose name is `GNU` and
/// whose type is `NT_GNU_BUILD_ID` (3), in the little-endian layout of the hosts HLSE runs on.
fn build_id(image: &[u8]) -> Option<&[u8]> {
    const NAME: &[u8; 4] = b"GNU\0";
    const TYPE: u32 = 3;

    image.windows(16).enumerate().find_map(|(at, window)| {
        let word = |offset: usize| {
            u32::from_le_bytes([
                window[offset],
                window[offset + 1],
                window[offset + 2],
                window[offset + 3],
            ])
        };
        let named = word(0) == 4 && word(8) == TYPE && &window[12..16] == NAME;
        let length = usize::try_from(word(4)).ok()?;
        (named && (8..=64).contains(&length))
            .then(|| image.get(at + 16..at + 16 + length))
            .flatten()
    })
}

/// The digest of this process's own executable, cached once read successfully.
///
/// Transient failures reading `/proc/self/exe` are logged and return an empty string without
/// poisoning the cache, so subsequent calls can retry.
pub fn own_image() -> &'static str {
    static OWN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(digest) = OWN.get() {
        return digest.as_str();
    }
    match image_digest(Path::new("/proc/self/exe")) {
        Ok(digest) => OWN.get_or_init(|| digest).as_str(),
        Err(error) => {
            tracing::warn!("reading this process's executable failed: {error:#}");
            ""
        }
    }
}

/// The version of `hlse` a revision records: the release and the digest of the executable.
pub(crate) fn hlse_version() -> String {
    let digest = own_image();
    format!(
        "{} ({})",
        env!("CARGO_PKG_VERSION"),
        digest.get(..12).unwrap_or(digest)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a package named `name` into `directory`: its manifest with `options` as its
    /// metadata, an empty `main`, and the given extra files.
    fn write_package(directory: &Path, name: &str, options: &str, extra: &[(&str, &str)]) {
        let share = if options.contains("model") && !options.contains("mem_fraction_static") {
            "mem_fraction_static = 0.7\n"
        } else {
            ""
        };
        std::fs::create_dir_all(directory.join("src")).unwrap();
        std::fs::write(
            directory.join(MANIFEST),
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
                 [package.metadata.hlse]\n{share}{options}\n\n[workspace]\n"
            ),
        )
        .unwrap();
        std::fs::write(directory.join("src/main.rs"), "fn main() {}\n").unwrap();
        for (path, contents) in extra {
            let path = directory.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, contents).unwrap();
        }
    }

    /// The smallest deployment is `cargo new` and `model`: its name is the package's, its
    /// options its metadata's, every other option at its default, and it has no module.
    #[test]
    fn the_smallest_deployment_is_a_crate_and_a_model() {
        let directory = tempfile::tempdir().unwrap();
        write_package(directory.path(), "qwen3", "model = \"Qwen/Qwen3-8B\"", &[]);

        let package = Package::read(&directory.path().to_string_lossy()).unwrap();
        assert_eq!(package.name, "qwen3");
        assert_eq!(
            package.config.checkpoint.model.as_deref(),
            Some("Qwen/Qwen3-8B")
        );
        assert!(package.stated.contains("model"));
        assert!(!package.stated.contains("max_running_requests"));
        assert_eq!(package.config.engine.package, None);
        assert_eq!(package.source.digest.len(), 64);
        assert!(package.files.contains_key(Path::new("src/main.rs")));
    }

    /// The digest follows the source: an edit of `main` changes it, an edit of a build product
    /// does not, and the same tree read again gives the same package.
    #[test]
    fn the_digest_follows_the_source() {
        let directory = tempfile::tempdir().unwrap();
        write_package(directory.path(), "d", "model = \"m\"", &[("target/x", "1")]);
        let address = directory.path().to_string_lossy().into_owned();
        let first = Package::read(&address).unwrap();
        assert_eq!(Package::read(&address).unwrap(), first);
        // A record of another commit of the enclosing repository is the same package.
        let mut recorded = first.clone();
        recorded.source.commit = Some("0123abc".to_owned());
        assert!(same(&recorded, &first));

        std::fs::write(directory.path().join("target/x"), "2").unwrap();
        assert_eq!(
            Package::read(&address).unwrap().source.digest,
            first.source.digest
        );

        std::fs::write(directory.path().join("src/main.rs"), "fn main() { () }\n").unwrap();
        assert_ne!(
            Package::read(&address).unwrap().source.digest,
            first.source.digest
        );
    }

    /// A file read again is digested anew whenever it may hold other bytes than the ones its
    /// digest was taken of: an edit in place that keeps the file's size and gives it back its
    /// modification time, as a tool restoring time stamps does, changes the digest at once, and
    /// restoring the bytes gives the digest back.
    #[test]
    fn an_edit_that_keeps_size_and_time_changes_the_digest() {
        let directory = tempfile::tempdir().unwrap();
        write_package(
            directory.path(),
            "d",
            "model = \"m\"",
            &[("src/lib.rs", "pub const A: u8 = 1;\n")],
        );
        let address = directory.path().to_string_lossy().into_owned();
        let file = directory.path().join("src/lib.rs");
        let first = Package::read(&address).unwrap().source.digest;

        let modified = std::fs::metadata(&file).unwrap().modified().unwrap();
        std::fs::write(&file, "pub const A: u8 = 2;\n").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let edited = Package::read(&address).unwrap().source.digest;
        assert_ne!(edited, first);

        std::fs::write(&file, "pub const A: u8 = 1;\n").unwrap();
        assert_eq!(Package::read(&address).unwrap().source.digest, first);
    }

    /// A package's source is what cargo packages of it: an environment its repository's ignore
    /// files leave out, a package nested in its directory and build products are no part of the
    /// module's source, and its digest does not change with them; a file beside them is source.
    #[test]
    fn ignored_environments_nested_packages_and_build_products_are_no_source() {
        let repository = tempfile::tempdir().unwrap();
        std::fs::create_dir(repository.path().join(".git")).unwrap();
        std::fs::write(repository.path().join(".gitignore"), ".venv*\n").unwrap();
        let directory = repository.path().join("deployment");
        write_package(
            &directory,
            "d",
            "model = \"m\"",
            &[("python/build.py", "import torch\n")],
        );
        let address = directory.to_string_lossy().into_owned();
        let first = Package::read(&address).unwrap();
        let first_source =
            builder::package::source(&directory, std::path::Path::new(proto::WORKSPACE)).unwrap();
        assert!(
            first_source
                .files
                .contains_key(&directory.join("python/build.py"))
        );

        for (path, contents) in [
            ("python/.venv/bin/python", "#!/bin/sh\n"),
            (
                "python/.venv/lib/python3.12/site-packages/torch/__init__.py",
                "import torch\n",
            ),
            ("python/__pycache__/build.cpython-312.pyc", "\0"),
            (
                "tool/Cargo.toml",
                "[package]\nname = \"tool\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
            ),
            ("tool/src/main.rs", "fn main() {}\n"),
            ("target/debug/d", "\0"),
        ] {
            let path = directory.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, contents).unwrap();
        }
        let read = Package::read(&address).unwrap();
        let read_source =
            builder::package::source(&directory, std::path::Path::new(proto::WORKSPACE)).unwrap();
        assert_eq!(read.source.digest, first.source.digest);
        assert_eq!(read_source.digest, first_source.digest);
        assert_eq!(
            read_source.files.keys().collect::<Vec<_>>(),
            first_source.files.keys().collect::<Vec<_>>()
        );
        assert_eq!(
            read.files.keys().collect::<Vec<_>>(),
            first.files.keys().collect::<Vec<_>>()
        );

        std::fs::write(directory.join("python/build.py"), "import triton\n").unwrap();
        assert_ne!(
            builder::package::source(&directory, std::path::Path::new(proto::WORKSPACE))
                .unwrap()
                .digest,
            first_source.digest
        );
    }

    /// A manifest's `package.include` names its package's source, its manifest always among it,
    /// and `package.exclude` leaves files out of it, as cargo packages them.
    #[test]
    fn a_manifests_include_and_exclude_name_its_source() {
        let manifest = |field: &str| {
            format!(
                "[package]\nname = \"d\"\nversion = \"0.1.0\"\nedition = \"2024\"\n{field}\n\n\
                 [package.metadata.hlse]\nmodel = \"m\"\nmem_fraction_static = 0.7\n\n[workspace]\n"
            )
        };
        for (field, source) in [
            ("include = [\"src/**\"]", ["Cargo.toml", "src/main.rs"]),
            ("exclude = [\"notes/\"]", ["Cargo.toml", "src/main.rs"]),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_package(directory.path(), "d", "", &[("notes/plan.md", "plan\n")]);
            std::fs::write(directory.path().join(MANIFEST), manifest(field)).unwrap();

            let package = Package::read(&directory.path().to_string_lossy()).unwrap();
            assert_eq!(
                package.files.keys().collect::<Vec<_>>(),
                source.map(Path::new).iter().collect::<Vec<_>>(),
                "{field}"
            );
        }
    }

    /// A file of a package's `kernels` directory is a kernel source: digested apart, under the
    /// package's name and its path there, and no part of what the module is built from, so an
    /// edit of it changes the kernel source's digest and leaves the module's.
    #[test]
    fn a_kernel_source_is_digested_apart_from_the_module() {
        let directory = tempfile::tempdir().unwrap();
        write_package(
            directory.path(),
            "k",
            "model = \"m\"",
            &[("kernels/recurrent/rule.cu", "one")],
        );
        let address = directory.path().to_string_lossy().into_owned();
        let first = Package::read(&address).unwrap();
        let digest = &first.source.kernels["k"]["recurrent/rule.cu"];
        assert_eq!(digest, &hex(&sha2::Sha256::digest(b"one")));
        assert_eq!(
            std::fs::read(service::kernel_source(digest).unwrap()).unwrap(),
            b"one"
        );

        std::fs::write(directory.path().join("kernels/recurrent/rule.cu"), "two").unwrap();
        let edited = Package::read(&address).unwrap();
        assert_eq!(edited.source.digest, first.source.digest);
        assert_ne!(edited.source.kernels, first.source.kernels);
        assert!(!same(&edited, &first));
    }

    /// Copies of one source at two places, as the nodes of one deployment serve it, have one
    /// digest: the root package's files are named by their place in it.
    #[test]
    fn copies_of_a_package_have_one_digest() {
        let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        for directory in [&first, &second] {
            write_package(
                directory.path(),
                "d",
                "model = \"m\"",
                &[("src/lib.rs", "")],
            );
        }
        let digest = |directory: &tempfile::TempDir| {
            Package::read(&directory.path().to_string_lossy())
                .unwrap()
                .source
                .digest
        };
        assert_eq!(digest(&first), digest(&second));
    }

    /// The daemon runs no program a package names while it reads the package: neither the
    /// `build.rustc-wrapper` its `.cargo/config.toml` names, which cargo runs
    /// from a working directory under the package, nor the cargo of a toolchain its
    /// `rust-toolchain.toml` names by `path`, which rustup runs; a toolchain named by a path is
    /// refused.
    #[test]
    fn reading_a_package_runs_no_program_the_package_names() {
        use std::os::unix::fs::PermissionsExt as _;

        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/hlse");
        let package = |extra: &[(&str, &str)]| {
            let directory = tempfile::tempdir().unwrap();
            let ran = directory.path().join("ran");
            let program = format!(
                "#!/bin/sh\necho \"$0 $*\" >> {}\nexec \"$@\"\n",
                ran.display()
            );
            let toolchain = format!(
                "[toolchain]\npath = \"{}\"\n",
                directory.path().join("toolchain").display()
            );
            let mut files = vec![
                ("wrapper.sh", program.as_str()),
                ("toolchain/bin/cargo", program.as_str()),
                ("toolchain/bin/rustc", program.as_str()),
            ];
            files.extend(extra.iter().map(|&(name, text)| match text {
                "<toolchain path>" => (name, toolchain.as_str()),
                text => (name, text),
            }));
            write_package(
                directory.path(),
                "d",
                &format!(
                    "model = \"m\"\n[dependencies]\nhlse = {{ path = \"{}\" }}\n",
                    interface.display()
                ),
                &files,
            );
            for name in ["wrapper.sh", "toolchain/bin/cargo", "toolchain/bin/rustc"] {
                let path = directory.path().join(name);
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            (directory, ran)
        };

        let (wrapped, ran) = package(&[(
            ".cargo/config.toml",
            "[build]\nrustc-wrapper = \"./wrapper.sh\"\n",
        )]);
        let read = Package::read(&wrapped.path().to_string_lossy());
        assert!(read.is_ok(), "{read:?}");
        assert!(
            !ran.exists(),
            "the package's wrapper ran during the read: {}",
            std::fs::read_to_string(&ran).unwrap_or_default()
        );

        let (pinned, ran) = package(&[("rust-toolchain.toml", "<toolchain path>")]);
        let refused = Package::read(&pinned.path().to_string_lossy())
            .expect_err("a toolchain named by a path is refused");
        assert!(
            format!("{refused:#}").contains("never a path"),
            "{refused:#}"
        );
        assert!(
            !ran.exists(),
            "the package's cargo ran during the read: {}",
            std::fs::read_to_string(&ran).unwrap_or_default()
        );
    }

    /// The deployment's options are not its module's source: a package that depends on the
    /// interface crate keeps its module's digest when its options alone change, so a change of
    /// the prefill chunk reaches the serving engines at their next step and builds no kernel
    /// generation; a change of the manifest's own dependencies is a change of the module.
    #[test]
    fn a_change_of_options_alone_keeps_the_module() {
        let directory = tempfile::tempdir().unwrap();
        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/hlse");
        let write = |chunk: u32, extra: &str| {
            write_package(
                directory.path(),
                "d",
                &format!(
                    "model = \"m\"\n\
                     [package.metadata.hlse.scheduler_config]\nchunked_prefill_size = {chunk}\n\
                     [dependencies]\nhlse = {{ path = \"{}\" }}\n{extra}",
                    interface.display()
                ),
                &[],
            );
        };
        let address = directory.path().to_string_lossy().into_owned();
        write(512, "");
        let served = Package::read(&address).unwrap();
        assert!(
            served.config.engine.package.is_some(),
            "the package has a module"
        );

        write(1024, "");
        let switched = Package::read(&address).unwrap();
        assert_eq!(switched.source.digest, served.source.digest);
        assert!(!same(&switched, &served));
        let changes = proto::reload::changes(Some(&served.config), &switched.config);
        assert_eq!(
            changes
                .iter()
                .map(|change| (change.path.as_str(), change.effect))
                .collect::<Vec<_>>(),
            [(
                "scheduler_config.chunked_prefill_size",
                proto::reload::UpdateKind::Step
            )]
        );

        write(1024, "serde = \"1\"\n");
        assert_ne!(
            Package::read(&address).unwrap().source.digest,
            served.source.digest
        );
    }

    /// A package whose `main` registers another package that depends on the interface crate, as a
    /// probe package registers a reference probe, has a module built from both: applying it over
    /// the same deployment without one is a generation, and an edit of the package it registers
    /// changes its module's digest.
    #[test]
    fn a_package_that_reaches_the_interface_through_another_has_a_module() {
        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/hlse");
        let probe = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(probe.path().join("src")).unwrap();
        std::fs::write(
            probe.path().join(MANIFEST),
            format!(
                "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
                 [dependencies]\nhlse = {{ path = \"{}\" }}\n",
                interface.display()
            ),
        )
        .unwrap();
        std::fs::write(probe.path().join("src/lib.rs"), "pub fn register() {}\n").unwrap();

        let directory = tempfile::tempdir().unwrap();
        let address = directory.path().to_string_lossy().into_owned();
        write_package(directory.path(), "d", "model = \"m\"", &[]);
        let bare = Package::read(&address).unwrap();
        assert_eq!(bare.config.engine.package, None);

        write_package(
            directory.path(),
            "d",
            &format!(
                "model = \"m\"\n[dependencies]\nprobe = {{ path = \"{}\" }}\n",
                probe.path().display()
            ),
            &[("src/main.rs", "fn main() {\n    probe::register();\n}\n")],
        );
        let probed = Package::read(&address).unwrap();
        let module = probed
            .config
            .engine
            .package
            .as_ref()
            .expect("a package registering a package of the interface crate has a module");
        assert_eq!(module.digest, probed.source.digest);
        let changes = proto::reload::changes(Some(&bare.config), &probed.config);
        assert!(
            changes.iter().any(|change| change.path == "package"
                && change.effect == proto::reload::UpdateKind::Generation),
            "{changes:?}"
        );

        std::fs::write(
            probe.path().join("src/lib.rs"),
            "pub fn register() {\n    let _ = 1;\n}\n",
        )
        .unwrap();
        assert_ne!(
            Package::read(&address).unwrap().source.digest,
            probed.source.digest
        );
    }

    /// A source recorded before readings stated whether the package has a module reads as it was
    /// served: a manifest that names the interface crate has one, any other none.
    #[test]
    fn a_recorded_source_without_its_module_fact_reads_as_served() {
        let record = "address = \"/d\"\ndirectory = \"/d\"\ndigest = \"00\"\n";
        let source: Source = toml::from_str(record).unwrap();
        assert!(!source.module);
        let manifest = |dependencies: &str| {
            BTreeMap::from([(
                PathBuf::from(MANIFEST),
                format!(
                    "[package]\nname = \"d\"\nversion = \"0.1.0\"\n\n\
                     [package.metadata.hlse]\nmodel = \"m\"\nmem_fraction_static = 0.7\n\n[dependencies]\n{dependencies}"
                )
                .into_bytes(),
            )])
        };
        let direct =
            Package::from_files(manifest("hlse = { path = \"/e\" }\n"), source.clone()).unwrap();
        assert_eq!(direct.config.engine.package.unwrap().digest, "00");
        let other = Package::from_files(manifest("probe = { path = \"/p\" }\n"), source).unwrap();
        assert_eq!(other.config.engine.package, None);
    }

    /// `peek_local_name` reads `[package].name` for local directories while deferring git
    /// addresses.
    #[test]
    fn peek_reads_local_name() {
        let directory = tempfile::tempdir().unwrap();
        write_package(directory.path(), "qwen36-live", "model = \"m\"", &[]);
        let address = directory.path().to_string_lossy().into_owned();
        let (name, resolved) = Package::peek_local_name(&address).unwrap();
        assert_eq!(name, "qwen36-live");
        assert_eq!(resolved, std::path::absolute(&address).unwrap());
        assert!(Package::peek_local_name("https://example.com/repo.git#main").is_none());
    }

    /// A controller's options replace the manifest's metadata and keep the source and the
    /// built-in packages; the manifest reads back as the result.
    #[test]
    fn options_replace_the_metadata_alone() {
        let directory = tempfile::tempdir().unwrap();
        write_package(directory.path(), "d", "model = \"m\"", &[]);
        let package = Package::read(&directory.path().to_string_lossy()).unwrap();

        let mut config = package.config.clone();
        config.engine.max_running_requests = std::num::NonZeroUsize::new(7).unwrap();
        let changed = with_config(&package, config).unwrap();
        assert_eq!(changed.config.engine.max_running_requests.get(), 7);
        assert_eq!(changed.source, package.source);
        assert!(package.config.engine.builtins.is_some());
        assert_eq!(
            changed.config.engine.builtins,
            package.config.engine.builtins
        );
        assert_eq!(
            changed.files.get(Path::new("src/main.rs")),
            package.files.get(Path::new("src/main.rs"))
        );
        let mut read_back =
            Package::from_files(changed.files.clone(), changed.source.clone()).unwrap();
        read_back
            .config
            .engine
            .builtins
            .clone_from(&changed.config.engine.builtins);
        assert_eq!(read_back, changed);
    }

    /// A manifest that states the module option, names no package, or states an unknown option
    /// is refused, naming what is wrong.
    #[test]
    fn a_wrong_manifest_is_refused() {
        for (options, named) in [
            ("package = \"/x\"", "is no option"),
            ("max_batch = 1", "max_batch"),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_package(directory.path(), "d", options, &[]);
            let error = Package::read(&directory.path().to_string_lossy()).unwrap_err();
            assert!(format!("{error:#}").contains(named), "{options}: {error:#}");
        }
        let empty = tempfile::tempdir().unwrap();
        let error = Package::read(&empty.path().to_string_lossy()).unwrap_err();
        assert!(
            format!("{error:#}").contains("holds no Cargo.toml"),
            "{error:#}"
        );
    }

    /// An executable is identified by the build ID its linker wrote: this test's own has one,
    /// read as twenty bytes, the same at every read.
    #[test]
    fn an_executable_is_its_build_id() {
        let own = image_digest(Path::new("/proc/self/exe")).unwrap();
        assert_eq!(own.len(), 40, "{own}");
        assert_eq!(image_digest(Path::new("/proc/self/exe")).unwrap(), own);
        let script = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(script.path(), "#!/bin/sh\n").unwrap();
        assert_eq!(image_digest(script.path()).unwrap().len(), 64);
    }

    /// Deployment packages read and validate cleanly, and invalid configurations are refused.
    #[test]
    fn packages_read_and_validate() {
        let dir = tempfile::tempdir().unwrap();
        let valid_dir = dir.path().join("valid-dep");
        write_package(
            &valid_dir,
            "valid-dep",
            "model = \"org/model\"\n[server_config]\nmax_concurrent_requests = 16\n",
            &[],
        );
        let package = Package::read(&valid_dir.to_string_lossy()).unwrap();
        assert_eq!(package.name, "valid-dep");
        crate::config::validate(&package.config, &package.stated).unwrap();

        let invalid_dir = dir.path().join("invalid-dep");
        write_package(&invalid_dir, "invalid-dep", "", &[]);
        let invalid = Package::read(&invalid_dir.to_string_lossy()).unwrap();
        assert!(crate::config::validate(&invalid.config, &invalid.stated).is_err());
    }

    /// A git address is cloned into the cache and read at the commit its reference names.
    #[test]
    fn a_git_address_reads_at_its_reference() {
        let repository = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        write_package(repository.path(), "remote", "model = \"m\"", &[]);
        let run = |arguments: &[&str]| git(repository.path(), arguments).unwrap();
        run(&["init", "--quiet", "--initial-branch", "main"]);
        run(&["add", "."]);
        run(&[
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "--quiet",
            "-m",
            "one",
        ]);
        run(&["tag", "one"]);
        let first = run(&["rev-parse", "HEAD"]);
        std::fs::write(repository.path().join("src/main.rs"), "fn main() { () }\n").unwrap();
        run(&[
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "--quiet",
            "-am",
            "two",
        ]);

        let url = format!("file://{}", repository.path().display());
        let tagged = Package::read_in(cache.path(), &format!("{url}#one")).unwrap();
        assert_eq!(tagged.name, "remote");
        assert_eq!(tagged.source.commit.as_deref(), Some(first.as_str()));
        assert_eq!(tagged.source.address, format!("{url}#one"));
        let head = Package::read_in(cache.path(), &url).unwrap();
        assert_ne!(head.source.commit, tagged.source.commit);
        assert_ne!(head.source.digest, tagged.source.digest);
    }
}
