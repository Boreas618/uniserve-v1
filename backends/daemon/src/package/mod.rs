//! The deployment's package: a Rust crate, the root package of the deployment (the architecture documentation
//! §3.1, §3.2).
//!
//! `evoserve serve <address>` names one package, a local directory or a git address. Its
//! `Cargo.toml` states the package's name, which is the deployment's, the packages the
//! deployment is composed of as ordinary `[dependencies]`, and the option values in
//! `[package.metadata.evoserve]`, the table Cargo leaves to external tools: the options of
//! vLLM's and SGLang's command lines under the same names. Only the root package's options are
//! read; an option the table does not state takes its default. Its `main` composes the packages
//! by calling each one's `register`.
//!
//! [`Package::read`] resolves an address to a directory (a git address is cloned into the
//! base's cache and checked out at the commit it names), reads the manifest's options and keeps
//! the root package's own files, which a revision stores ([`revision`]). What the deployment's
//! module is built from is identified by a digest ([`Source::digest`]): the files of every path
//! package the root package depends on, transitively, and the `Cargo.lock` that pins every
//! other dependency. A package that depends on the interface crate `evoserve` has a module: the
//! engines build it from the package's directory and serve what its `main` registers
//! (`proto::config::Package`).

pub mod copy;
mod files;
mod index;
pub mod revision;
pub(crate) mod trace;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::Digest as _;

use crate::config::{Config, Stated};

/// The package's manifest.
pub const MANIFEST: &str = "Cargo.toml";

/// The lockfile beside the manifest, or at the root of the workspace the package belongs to.
pub const LOCKFILE: &str = "Cargo.lock";

/// The key of the manifest's `[package.metadata]` that holds the deployment's options.
pub const METADATA: &str = "evoserve";

/// The interface crate: a package that depends on it registers implementations of interfaces,
/// so it has a module the engines build and load.
const INTERFACE: &str = "evoserve";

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
}

/// A deployment's package: its name, its options and the root package's files.
#[derive(Debug, Clone, PartialEq)]
pub struct Package {
    /// The package's name: the deployment's, which names its persistent state on every node.
    pub name: String,
    /// Where it was read from.
    pub source: Source,
    /// The configuration its `[package.metadata.evoserve]` states, every unstated option at its
    /// default, with the module the engines build (`Config::package`) set by the base.
    pub config: Config,
    /// The option paths the table states.
    pub stated: Stated,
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
            .join("evoserve/sources");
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
            .join("evoserve/sources");
        let (package, source_files) = Self::read_in_with_source(&cache, address)?;
        service::logging::timed("keep", || copy::keep_source(&package, source_files))
            .context("keeping the source of the package's module")?;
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
        // Resolving writes the lockfile of a package that has none, which the files then hold.
        let Read {
            digest,
            files: source_files,
            kernels,
        } = service::logging::timed("source", || source(&directory))
            .with_context(|| format!("resolving the package in {}", directory.display()))?;
        let files = service::logging::timed("files", || files::package_files(&directory))?;
        let commit = commit.or_else(|| head_commit(&directory));
        let source = Source {
            address,
            directory,
            commit,
            digest,
            kernels,
        };
        let mut package = Self::from_files(files, source)?;
        // A package read from its directory is served with the built-in packages of this
        // executable's source tree as they are now; a revision restores the ones it recorded.
        package.config.builtins = Some(service::logging::timed("builtins", builtins)?);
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
        // A package that depends on the interface crate registers implementations: the engines
        // build its module from its directory, as the digest identifies it.
        let interface = manifest
            .get("dependencies")
            .and_then(toml::Value::as_table)
            .is_some_and(|dependencies| dependencies.contains_key(INTERFACE));
        config.package = interface.then(|| proto::config::Package {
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
        };
        let mut package = Self::from_files(files, source)?;
        package.config.package = config.package;
        package.config.builtins = match config.builtins {
            Some(builtins) => Some(builtins),
            None => Some(builtins()?),
        };
        Ok(package)
    }
}

/// `package` with `config`'s options in place of its own: the same source, its manifest
/// stating `config`'s non-default options. What a controller's returned options submit.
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
    updated.config.package.clone_from(&package.config.package);
    Ok(updated)
}

/// The built-in packages the engines serve (`evoserve-builtins`): `packages/builtins` of the
/// EvoServe source tree this executable was built from, and the digest of what its module is
/// built from, every path package it depends on, as a deployment's root package's digest covers
/// its own.
///
/// # Errors
///
/// Fails when the tree holds no built-in packages or a file of them cannot be read.
pub fn builtins() -> anyhow::Result<proto::config::Package> {
    let directory = Path::new(proto::WORKSPACE).join("packages/builtins");
    let Read {
        digest,
        files,
        kernels,
    } = source(&directory)
        .with_context(|| format!("reading the built-in packages at {}", directory.display()))?;
    // Every engine builds the built-in packages' module from the copy of what was digested here,
    // as it builds a deployment's.
    if !copy::held(&digest, &directory)? {
        copy::write(&digest, &contents(files)?)
            .context("keeping the source of the built-in packages")?;
    }
    Ok(proto::config::Package {
        directory: directory.to_string_lossy().into_owned(),
        digest,
        kernels,
    })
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
/// manifest's `[package.metadata.evoserve]` holds.
///
/// # Errors
///
/// Fails when the configuration has no TOML form.
pub fn text(package: &Package) -> anyhow::Result<String> {
    let mut config = package.config.clone();
    config.package = None;
    config.builtins = None;
    crate::config::printed(&config)
}

/// Writes `package`'s files into the empty or missing directory `directory`, every file
/// synced to its storage before this returns.
///
/// # Errors
///
/// Fails when a file or directory cannot be written or synced.
pub fn write(package: &Package, directory: &Path) -> anyhow::Result<()> {
    for (path, contents) in &package.files {
        revision::write_synced(&directory.join(path), contents)?;
    }
    Ok(())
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
    config.package = None;
    config.builtins = None;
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
        let directory =
            std::path::absolute(address).with_context(|| format!("resolving {address}"))?;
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

/// The commit checked out in the repository `directory` lies in, when it lies in one.
fn head_commit(directory: &Path) -> Option<String> {
    git(directory, &["rev-parse", "HEAD"]).ok()
}

/// The lowercase hexadecimal form of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The revision of the checkpoint `model` names, as a revision records it: the commit of the
/// Hugging Face snapshot a repository name resolves to in the hub's cache (`refs/main`), or that
/// a snapshot directory is; `None` for another directory, or a repository not yet downloaded.
pub(crate) fn checkpoint_revision(model: &str) -> Option<String> {
    let path = Path::new(model);
    if path.is_absolute() || path.exists() {
        let parent = path.parent()?.file_name()?;
        return (parent == "snapshots")
            .then(|| path.file_name()?.to_str().map(str::to_owned))
            .flatten();
    }
    // The hub library's own cache convention: `HF_HUB_CACHE`, else `HF_HOME/hub`, else
    // `~/.cache/huggingface/hub`.
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|home| PathBuf::from(home).join("hub")))
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface/hub"))
        })?;
    let repository = format!("models--{}", model.replace('/', "--"));
    let commit = std::fs::read_to_string(hub.join(repository).join("refs/main")).ok()?;
    Some(commit.trim().to_owned())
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
/// whose type is `NT_GNU_BUILD_ID` (3), in the little-endian layout of the hosts EvoServe runs on.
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

/// The digest of this process's own executable, read once.
pub fn own_image() -> &'static str {
    static OWN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    OWN.get_or_init(|| {
        image_digest(Path::new("/proc/self/exe")).unwrap_or_else(|error| {
            tracing::warn!("reading this process's executable failed: {error:#}");
            String::new()
        })
    })
}

/// The version of `evoserve` a revision records: the release and the digest of the executable.
pub(crate) fn evoserve_version() -> String {
    let digest = own_image();
    format!(
        "{} ({})",
        env!("CARGO_PKG_VERSION"),
        digest.get(..12).unwrap_or(digest)
    )
}

/// The wall-clock limit of resolving a package's path packages (`cargo metadata`), which reads
/// manifests and the local registry index alone.
const METADATA_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The memory limit of resolving a package's path packages.
const METADATA_MEMORY: u64 = 4 << 30;

/// `cargo metadata --offline` of the package in `directory`, whose workspace's lockfile is
/// `lockfile`: cargo's response.
///
/// The daemon runs no program a package names (it is the root of trust that checks what every
/// engine sends, so no package code runs in it), and cargo and rustup read
/// programs from a package's files: `build.rustc-wrapper` and the like from the cargo
/// configuration of the working directory and its parents, and a toolchain `path` from its
/// `rust-toolchain.toml`. cargo therefore runs in a scratch directory of its own, whose parents
/// hold no package, with the toolchain channel the package pins read by the base
/// ([`compile::cargo`]); and it runs as a toolchain child ([`compile::child`]), within time and
/// memory limits, writing nothing but the lockfile.
fn metadata(directory: &Path, lockfile: &Path) -> anyhow::Result<Vec<u8>> {
    let manifest = directory.join(MANIFEST);
    // cargo writes the lockfile in place, so a workspace that has none gets an empty one first,
    // which cargo reads as recording nothing.
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(lockfile)
        .with_context(|| format!("creating {}", lockfile.display()))?;
    let resolved = compile::cargo::child(directory, METADATA_TIMEOUT, METADATA_MEMORY)
        .map_err(|error| anyhow::anyhow!(error))
        .with_context(|| format!("resolving {}", manifest.display()))?
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--manifest-path",
        ])
        .arg(&manifest)
        .stdout(compile::child::Sink::Capture)
        .stderr(compile::child::Sink::Capture)
        .writable_file(lockfile)
        .run()
        .context("running cargo metadata")?;
    match resolved.outcome {
        compile::child::Outcome::Exited(status) if status.success() => Ok(resolved.stdout),
        compile::child::Outcome::Exited(_) => bail!(
            "cargo metadata: {}",
            String::from_utf8_lossy(&resolved.stderr).trim()
        ),
        compile::child::Outcome::TimedOut { limit, .. } => bail!(
            "cargo metadata ran past its {} s limit, and every process of it was killed",
            limit.as_secs()
        ),
        compile::child::Outcome::MemoryExceeded { observed, limit } => bail!(
            "cargo metadata held {observed} bytes against its limit of {limit}, and every \
             process of it was killed"
        ),
    }
}

/// Computes the SHA-256 hash of `bytes`.
fn sha256(bytes: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(bytes).into()
}

/// Computes the SHA-256 hash of a file, or of empty bytes when the file does not exist.
fn file_hash_or_empty(path: &Path) -> [u8; 32] {
    std::fs::read(path)
        .map(|bytes| sha256(&bytes))
        .unwrap_or_else(|_| sha256(&[]))
}

/// Resolves the workspace root and sorted transitive path-package directories for `directory`,
/// returning `(workspace_root, directories)`.
///
/// Packages that do not depend on the `evoserve` interface crate build no wasm module and skip
/// `cargo metadata` completely. Packages that depend on `evoserve` validate and reuse the cached
/// path-dependency graph when `Cargo.lock` and every resolved `Cargo.toml` (ignoring
/// `[package.metadata.evoserve]` on the root) are unchanged, and are resolved offline otherwise,
/// their lockfile seeded with the versions the EvoServe tree's build holds ([`seed_lock`]).
fn resolve_path_graph(directory: &Path, base: &Path) -> anyhow::Result<(PathBuf, Vec<PathBuf>)> {
    #[derive(Deserialize)]
    struct Metadata {
        packages: Vec<MetadataPackage>,
        resolve: Option<Resolve>,
        workspace_root: PathBuf,
    }
    #[derive(Deserialize)]
    struct MetadataPackage {
        id: String,
        source: Option<String>,
        manifest_path: PathBuf,
    }
    #[derive(Deserialize)]
    struct Resolve {
        root: Option<String>,
        nodes: Vec<Node>,
    }
    #[derive(Deserialize)]
    struct Node {
        id: String,
        dependencies: Vec<String>,
    }

    let root_manifest_path = base.join(MANIFEST);
    let root_manifest_bytes = std::fs::read(&root_manifest_path)
        .with_context(|| format!("reading {}", root_manifest_path.display()))?;
    let root_table: toml::Table = std::str::from_utf8(&root_manifest_bytes)
        .context("the manifest is not UTF-8")?
        .parse()
        .context("the manifest is not TOML")?;
    ensure!(
        root_table.get("package").is_some_and(toml::Value::is_table),
        "the manifest is a virtual workspace, not a package"
    );
    let depends_on_interface = root_table
        .get("dependencies")
        .and_then(toml::Value::as_table)
        .is_some_and(|dependencies| dependencies.contains_key(INTERFACE));
    if !depends_on_interface {
        return Ok((workspace_root(base), vec![base.to_path_buf()]));
    }

    // The graph resolved before stands while the lockfile and every manifest it read hold what
    // they held then ([`index::Graph`]): an edit of options or of sources leaves it.
    let root_hash = sha256(&without_options(&root_manifest_bytes)?);
    if let Some(hit) = index::graph(base).and_then(|entry| {
        let lock_ok =
            file_hash_or_empty(&entry.workspace_root.join(LOCKFILE)) == entry.lockfile_hash;
        if !lock_ok {
            return None;
        }
        let manifests_ok = entry.manifests.iter().all(|(path, expected)| {
            if *path == root_manifest_path {
                root_hash == *expected
            } else {
                std::fs::read(path)
                    .ok()
                    .and_then(|bytes| without_options(&bytes).ok())
                    .is_some_and(|stripped| sha256(&stripped) == *expected)
            }
        });
        manifests_ok.then_some((entry.workspace_root, entry.directories))
    }) {
        return Ok(hit);
    }

    let root = workspace_root(base);
    seed_lock(&root)?;
    let response = metadata(directory, &root.join(LOCKFILE))?;
    let metadata: Metadata =
        serde_json::from_slice(&response).context("reading cargo metadata's response")?;
    let resolve = metadata
        .resolve
        .context("cargo metadata resolved no dependencies")?;
    let root = resolve
        .root
        .context("the manifest is a virtual workspace, not a package")?;

    // The root package and every package it reaches through its dependencies.
    let edges: BTreeMap<&str, &[String]> = resolve
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node.dependencies.as_slice()))
        .collect();
    let mut reached = BTreeSet::from([root.as_str()]);
    let mut queue = VecDeque::from([root.as_str()]);
    while let Some(id) = queue.pop_front() {
        for dependency in edges.get(id).copied().unwrap_or_default() {
            if reached.insert(dependency.as_str()) {
                queue.push_back(dependency.as_str());
            }
        }
    }

    let mut directories: Vec<PathBuf> = metadata
        .packages
        .iter()
        .filter(|package| package.source.is_none() && reached.contains(package.id.as_str()))
        .filter_map(|package| package.manifest_path.parent().map(Path::to_path_buf))
        .collect();
    directories.sort_unstable();
    directories.dedup();

    let mut manifests = Vec::with_capacity(directories.len());
    for dir in &directories {
        let path = dir.join(MANIFEST);
        let hash = if path == root_manifest_path {
            root_hash
        } else {
            let bytes =
                std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            sha256(&without_options(&bytes)?)
        };
        manifests.push((path, hash));
    }
    let lockfile_hash = file_hash_or_empty(&metadata.workspace_root.join(LOCKFILE));
    index::keep_graph(
        base,
        index::Graph {
            workspace_root: metadata.workspace_root.clone(),
            lockfile_hash,
            manifests,
            directories: directories.clone(),
        },
    );
    Ok((metadata.workspace_root, directories))
}

/// The root of the workspace the package in `base` belongs to: the directory of the nearest
/// manifest at or above it that declares a workspace, else the package's own directory.
fn workspace_root(base: &Path) -> PathBuf {
    workspace_manifest(base)
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| base.to_path_buf())
}

/// Seeds the lockfile of the workspace rooted at `root` with the registry packages the EvoServe
/// tree's own lockfile holds (`proto::WORKSPACE`), before cargo resolves the package offline.
///
/// A dependency a base crate gains (the interface crate's, say) is new to the lockfile of every
/// deployment package that depends on that crate. Cargo keeps a version a lockfile lists when it
/// meets the requirement and resolves only the rest; offline, it restricts each crate apart to
/// the versions downloaded locally, so it can choose a crate some other build downloaded without
/// the optional dependencies this one enables, whose download then fails. The tree's lockfile
/// names a whole graph its own build downloaded: listing its versions locks every dependency the
/// package's lockfile does not yet hold to that graph, so no package needs a network fetch for
/// what the base already builds with. The package's own entries come first and win where both
/// lockfiles hold a name and version; cargo writes the lockfile back with only the packages the
/// resolution uses, so a resolution that needs nothing new leaves it as it was.
///
/// Every dependency is written by name, version and source, which keeps two versions of one name
/// from the two lockfiles apart. A package of the tree's own workspace has the tree's lockfile and
/// is left as it is.
fn seed_lock(root: &Path) -> anyhow::Result<()> {
    let tree = Path::new(proto::WORKSPACE);
    if root.canonicalize().ok() == tree.canonicalize().ok() {
        return Ok(());
    }

    let held_path = tree.join(LOCKFILE);
    let Some(held) = read_lock(&held_path)? else {
        return Ok(());
    };
    let lock_path = root.join(LOCKFILE);
    let mut lock = read_lock(&lock_path)?.unwrap_or_default();

    // The package's entries, then each registry entry of the tree's it lacks. Path entries of
    // the tree name its own crates, which the package's resolution reads from their manifests.
    let mut packages =
        qualified_packages(&lock).with_context(|| format!("reading {}", lock_path.display()))?;
    let mut listed: BTreeSet<(String, String, String)> =
        packages.iter().map(lock_identity).collect();
    let mut added = 0usize;
    for package in
        qualified_packages(&held).with_context(|| format!("reading {}", held_path.display()))?
    {
        if package.contains_key("source") && listed.insert(lock_identity(&package)) {
            packages.push(package);
            added += 1;
        }
    }
    if added == 0 && lock_path.exists() {
        return Ok(());
    }

    if !lock.contains_key("version") {
        if let Some(version) = held.get("version") {
            lock.insert("version".to_owned(), version.clone());
        }
    }
    lock.insert(
        "package".to_owned(),
        toml::Value::Array(packages.into_iter().map(toml::Value::Table).collect()),
    );
    let text = toml::to_string(&lock).context("writing the seeded lockfile")?;
    std::fs::write(&lock_path, text).with_context(|| format!("writing {}", lock_path.display()))
}

/// The lockfile at `path` as a TOML table, `None` when there is none.
fn read_lock(path: &Path) -> anyhow::Result<Option<toml::Table>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
    };
    let table = toml::from_str(&text).with_context(|| format!("{} is not TOML", path.display()))?;
    Ok(Some(table))
}

/// A lockfile entry's name, version and source (empty for a path package), which identify it.
fn lock_identity(package: &toml::Table) -> (String, String, String) {
    let field = |key: &str| {
        package
            .get(key)
            .and_then(toml::Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    (field("name"), field("version"), field("source"))
}

/// The `[[package]]` entries of the lockfile `lock`, each dependency written in cargo's full form,
/// `name version (source)` (`name version` for a path package). Cargo writes a dependency by its
/// name alone when the lockfile holds one package of that name, and adds the version and then the
/// source as more packages share it: each written form names exactly one entry of `lock`.
fn qualified_packages(lock: &toml::Table) -> anyhow::Result<Vec<toml::Table>> {
    let mut packages: Vec<toml::Table> = match lock.get("package") {
        None => Vec::new(),
        Some(value) => value
            .as_array()
            .context("`package` is no array")?
            .iter()
            .map(|entry| {
                entry
                    .as_table()
                    .cloned()
                    .context("a `package` entry is no table")
            })
            .collect::<anyhow::Result<_>>()?,
    };
    let identities: Vec<(String, String, String)> = packages.iter().map(lock_identity).collect();

    for package in &mut packages {
        let Some(dependencies) = package.get_mut("dependencies") else {
            continue;
        };
        let dependencies = dependencies
            .as_array_mut()
            .context("`dependencies` is no array")?;
        for dependency in dependencies {
            let written = dependency.as_str().context("a dependency is no string")?;
            let mut parts = written.split_whitespace();
            let name = parts.next().context("a dependency is empty")?;
            let version = parts.next();
            let source = parts
                .next()
                .map(|source| source.trim_start_matches('(').trim_end_matches(')'));
            let mut named =
                identities
                    .iter()
                    .filter(|(entry_name, entry_version, entry_source)| {
                        entry_name == name
                            && version.is_none_or(|version| entry_version == version)
                            && source.is_none_or(|source| entry_source == source)
                    });
            let (Some((name, version, source)), None) = (named.next(), named.next()) else {
                bail!("the lockfile names no single package by `{written}`");
            };
            *dependency = toml::Value::String(if source.is_empty() {
                format!("{name} {version}")
            } else {
                format!("{name} {version} ({source})")
            });
        }
    }
    Ok(packages)
}

/// The directory of a package that holds its kernel sources: data of the package that the base
/// reads and compiles, which its module names by path and never reads as it is built.
pub const KERNELS: &str = "kernels";

/// What [`source`] read of a package: what its module is built from, its digest, and the kernel
/// sources of the path packages it depends on.
pub(crate) struct Read {
    /// The lowercase hexadecimal SHA-256 digest of what the module is built from.
    pub(crate) digest: String,
    /// The files the module is built from, by their absolute paths.
    pub(crate) files: BTreeMap<PathBuf, Content>,
    /// Each path package's kernel sources by its name, each file of its `kernels` directory by
    /// its path there to its digest.
    pub(crate) kernels: proto::config::Kernels,
}

/// A file of a module's source as a copy of the source holds it ([`copy`]).
pub(crate) enum Content {
    /// Bytes read as the source was digested: a manifest, which the digest covers without the
    /// deployment's options, and a workspace's manifest as the copy states it.
    Read(Vec<u8>),
    /// A file of a path package that the digest covers by the SHA-256 of its bytes, read only
    /// when a copy is written ([`Content::bytes`]).
    File { path: PathBuf, digest: [u8; 32] },
}

impl Content {
    /// The file's bytes: those read, or the file's, read now.
    ///
    /// # Errors
    ///
    /// The file cannot be read, or no longer holds the bytes the source's digest covers: the
    /// package changed since it was read.
    pub(crate) fn bytes(self) -> anyhow::Result<Vec<u8>> {
        match self {
            Self::Read(bytes) => Ok(bytes),
            Self::File { path, digest } => {
                let bytes =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                ensure!(
                    sha256(&bytes) == digest,
                    "{} changed since the package was read: read the package again",
                    path.display()
                );
                Ok(bytes)
            }
        }
    }
}

/// The bytes of every file of `files`, a module's source ([`Read::files`]), by its absolute path
/// as a copy names it ([`copy::write`]).
///
/// # Errors
///
/// As [`Content::bytes`].
pub(crate) fn contents(files: BTreeMap<PathBuf, Content>) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    files
        .into_iter()
        .map(|(path, content)| Ok((path.to_string_lossy().into_owned(), content.bytes()?)))
        .collect()
}

/// What the module of the package in `directory` is built from, its digest and the kernel sources
/// of its path packages: the lowercase hexadecimal SHA-256 over the SHA-256 of its workspace's
/// lockfile, then, for every path package the root package depends on transitively (itself
/// included), each file of its source by its path, its length and the SHA-256 of its bytes, in
/// order, but the files of its `kernels` directory, then the manifest of each workspace those
/// packages belong to that is no package of them, and the toolchain and cargo configuration files
/// cargo and rustup read in the root package's directory and its parents, each the same way. A
/// manifest is covered without the deployment's options ([`without_options`]). The files are
/// returned by their absolute paths, the root package's under `directory`: a node of the
/// deployment writes them at those paths under its copy of the source (`service::source_copy`)
/// and builds the module there.
///
/// A file's SHA-256 is the index's when its `stat` is the one the index recorded ([`index`]), so
/// reading a package again reads only the files that changed and the manifests; the bytes of
/// the rest are read only when a copy of the source is written ([`Content::bytes`]).
///
/// A package's source is what cargo packages of it ([`files::package_paths`]): no build product,
/// no package nested in its directory and nothing its repository ignores (a Python environment
/// beside its sources) is part of the module's source or digest. The packages are those cargo
/// loads to build the module, each development dependency of a package among them: cargo
/// resolves those of every member of the module's workspace.
///
/// A file of a package's `kernels` directory is a kernel source: it is digested apart, recorded
/// under the package's name and its path there, and kept by its digest on this host
/// (`service::kernel_source`), so an edit of a kernel source leaves the module's digest as it is
/// and every engine compiles the bytes read here. The base refuses a module whose build reads a
/// kernel source (`registry::Module::build`), so the module's digest covers everything it is built
/// from.
fn source(directory: &Path) -> anyhow::Result<Read> {
    // Cargo states canonical manifest paths. The root package's files are named by their place
    // in it, so copies of one source at two places have one digest, and returned under
    // `directory` as the deployment names it; a file outside it by its own path.
    let base = directory
        .canonicalize()
        .unwrap_or_else(|_| directory.to_path_buf());
    let (workspace_root, directories) =
        service::logging::timed("resolve", || resolve_path_graph(directory, &base))?;
    let placed = |file: &Path| match file.strip_prefix(&base) {
        Ok(inside) => directory.join(inside),
        Err(_) => file.to_path_buf(),
    };
    let mut hasher = sha2::Sha256::new();
    let mut source = BTreeMap::new();
    let mut kernels = proto::config::Kernels::new();
    let lockfile = workspace_root.join(LOCKFILE);
    if let Ok(lock) = std::fs::read(&lockfile) {
        hasher.update(sha256(&lock));
        source.insert(placed(&lockfile), Content::Read(lock));
    }
    let mut add = |name: &Path, length: u64, digest: &[u8; 32]| {
        hasher.update(name.to_string_lossy().as_bytes());
        hasher.update(length.to_le_bytes());
        hasher.update(digest);
    };
    for root in &directories {
        let named = root.strip_prefix(&base).unwrap_or(root);
        let mut held = BTreeMap::new();
        for path in files::package_paths(root)? {
            let file = root.join(&path);
            if let Ok(kernel) = path.strip_prefix(KERNELS) {
                let (_, digest) = index::digest(&file)?;
                let digest = hex(&digest);
                keep_kernel_file(&digest, &file)?;
                held.insert(kernel.to_string_lossy().into_owned(), digest);
                continue;
            }
            if path == Path::new(MANIFEST) {
                let contents =
                    std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
                let hashed = without_options(&contents)
                    .with_context(|| format!("reading {}", file.display()))?;
                add(&named.join(&path), hashed.len() as u64, &sha256(&hashed));
                source.insert(placed(&file), Content::Read(contents));
                continue;
            }
            let (length, digest) = index::digest(&file)?;
            add(&named.join(&path), length, &digest);
            source.insert(placed(&file), Content::File { path: file, digest });
        }
        if !held.is_empty() {
            let name = package_name(root)?;
            ensure!(
                kernels.insert(name.clone(), held).is_none(),
                "two path packages named {name} hold kernel sources"
            );
        }
    }

    // What cargo and rustup read beside the packages: the manifest of each workspace a package
    // inherits its fields from, and the toolchain and configuration of the root package's
    // directory and its parents.
    let mut beside: BTreeSet<PathBuf> = directories
        .iter()
        .filter_map(|root| workspace_manifest(root))
        .filter(|manifest| !source.contains_key(&placed(manifest)))
        .collect();
    for ancestor in base.ancestors() {
        for name in [
            "rust-toolchain.toml",
            "rust-toolchain",
            ".cargo/config.toml",
            ".cargo/config",
        ] {
            let file = ancestor.join(name);
            if file.is_file() {
                beside.insert(file);
            }
        }
    }
    for file in beside {
        let contents =
            std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
        let mut hashed = contents.clone();
        let mut copied = contents;
        if file.file_name() == Some(MANIFEST.as_ref()) {
            hashed = without_options(&copied)
                .with_context(|| format!("reading {}", file.display()))?;
            copied = workspace_of(&copied, &file, &directories)
                .with_context(|| format!("reading {}", file.display()))?;
        }
        let named = file.strip_prefix(&base).unwrap_or(&file);
        add(named, hashed.len() as u64, &sha256(&hashed));
        source.insert(placed(&file), Content::Read(copied));
    }
    index::save();
    Ok(Read {
        digest: hex(&hasher.finalize()),
        files: source,
        kernels,
    })
}

/// The workspace manifest `manifest`, of the file `file`, as the copy of a module's source holds
/// it: a workspace of the path packages `directories` that lie in it alone, every other manifest
/// field as it is. The copy holds the packages a module is built from and no other member of
/// their workspace, whose manifests cargo would load; which packages a workspace holds is no
/// input of any member's build, so the copy builds what the workspace builds. A manifest that
/// states no workspace is copied as it is.
fn workspace_of(manifest: &[u8], file: &Path, directories: &[PathBuf]) -> anyhow::Result<Vec<u8>> {
    let text = std::str::from_utf8(manifest).context("the manifest is not UTF-8")?;
    let mut table: toml::Table = toml::from_str(text).context("the manifest is not TOML")?;
    let Some(workspace) = table
        .get_mut("workspace")
        .and_then(toml::Value::as_table_mut)
    else {
        return Ok(manifest.to_vec());
    };
    let root = file.parent().context("a manifest lies in a directory")?;
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let members: Vec<toml::Value> = directories
        .iter()
        .filter_map(|directory| directory.strip_prefix(&root).ok())
        .filter(|member| !member.as_os_str().is_empty())
        .map(|member| toml::Value::String(member.to_string_lossy().into_owned()))
        .collect();
    workspace.insert("members".to_owned(), toml::Value::Array(members));
    workspace.remove("default-members");
    workspace.remove("exclude");
    Ok(toml::to_string(&table)
        .context("writing the manifest as TOML")?
        .into_bytes())
}

/// The name the manifest of the package in `directory` states (`[package].name`).
fn package_name(directory: &Path) -> anyhow::Result<String> {
    let manifest = directory.join(MANIFEST);
    let text = std::fs::read_to_string(&manifest)
        .with_context(|| format!("reading {}", manifest.display()))?;
    let table: toml::Table =
        toml::from_str(&text).with_context(|| format!("parsing {}", manifest.display()))?;
    table
        .get("package")
        .and_then(toml::Value::as_table)
        .and_then(|package| package.get("name"))
        .and_then(toml::Value::as_str)
        .map(str::to_owned)
        .with_context(|| format!("{} states no package name", manifest.display()))
}

/// Keeps the kernel source `contents`, of digest `digest`, on this host
/// (`service::keep_kernel_source`), where every engine of the host reads it by its digest.
///
/// # Errors
///
/// Fails when the cache directory is not stated or the file cannot be written.
pub(crate) fn keep_kernel(digest: &str, contents: &[u8]) -> anyhow::Result<()> {
    service::keep_kernel_source(digest, contents)
        .with_context(|| format!("keeping the kernel source {digest}"))
}

/// Keeps the kernel source `file`, of digest `digest`, on this host unless the host keeps that
/// digest already: the file is read only then, and kept only when it still holds those bytes.
///
/// # Errors
///
/// As [`keep_kernel`], or a file that cannot be read or changed since it was digested.
fn keep_kernel_file(digest: &str, file: &Path) -> anyhow::Result<()> {
    let kept = service::kernel_source(digest).context("naming a kernel source")?;
    if kept.is_file() {
        return Ok(());
    }
    let contents = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    ensure!(
        hex(&sha256(&contents)) == digest,
        "{} changed since the package was read: read the package again",
        file.display()
    );
    keep_kernel(digest, &contents)
}

/// The manifest of the workspace the package in `directory` belongs to, as cargo finds it for a
/// package that inherits its fields: its own manifest when it states `[workspace]`, else the
/// first manifest of a parent directory that does; `None` for a package of no workspace.
fn workspace_manifest(directory: &Path) -> Option<PathBuf> {
    directory.ancestors().find_map(|ancestor| {
        let manifest = ancestor.join(MANIFEST);
        let text = std::fs::read_to_string(&manifest).ok()?;
        let table: toml::Table = toml::from_str(&text).ok()?;
        table.contains_key("workspace").then_some(manifest)
    })
}

/// A package's manifest `manifest` as its module is built from it: without the deployment's
/// options (`[package.metadata.evoserve]`), which cargo neither reads nor hands to a build, so a
/// change of options alone is no change of the module and takes the effect its options state.
/// The rest is the manifest's table as TOML, in its keys' order.
fn without_options(manifest: &[u8]) -> anyhow::Result<Vec<u8>> {
    let text = std::str::from_utf8(manifest).context("the manifest is not UTF-8")?;
    let mut table: toml::Table = toml::from_str(text).context("the manifest is not TOML")?;
    if let Some(package) = table.get_mut("package").and_then(toml::Value::as_table_mut) {
        let empty_metadata = package
            .get_mut("metadata")
            .and_then(toml::Value::as_table_mut)
            .is_some_and(|metadata| {
                metadata.remove(METADATA);
                metadata.is_empty()
            });
        if empty_metadata {
            package.remove("metadata");
        }
    }
    Ok(toml::to_string(&table)
        .context("writing the manifest as TOML")?
        .into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a package named `name` into `directory`: its manifest with `options` as its
    /// metadata, an empty `main`, and the given extra files.
    fn write_package(directory: &Path, name: &str, options: &str, extra: &[(&str, &str)]) {
        std::fs::create_dir_all(directory.join("src")).unwrap();
        std::fs::write(
            directory.join(MANIFEST),
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
                 [package.metadata.evoserve]\n{options}\n\n[workspace]\n"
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
        assert_eq!(package.config.model.as_deref(), Some("Qwen/Qwen3-8B"));
        assert!(package.stated.contains("model"));
        assert!(!package.stated.contains("max_running_requests"));
        assert_eq!(package.config.package, None);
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
        write_package(directory.path(), "d", "model = \"m\"", &[("src/lib.rs", "pub const A: u8 = 1;\n")]);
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
        let first_source = source(&directory).unwrap();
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
        let read_source = source(&directory).unwrap();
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
        assert_ne!(source(&directory).unwrap().digest, first_source.digest);
    }

    /// A manifest's `package.include` names its package's source, its manifest always among it,
    /// and `package.exclude` leaves files out of it, as cargo packages them.
    #[test]
    fn a_manifests_include_and_exclude_name_its_source() {
        let manifest = |field: &str| {
            format!(
                "[package]\nname = \"d\"\nversion = \"0.1.0\"\nedition = \"2024\"\n{field}\n\n\
                 [package.metadata.evoserve]\nmodel = \"m\"\n\n[workspace]\n"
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

    /// The copy of the built-in packages' source, which every engine builds their module from,
    /// is a workspace cargo loads on its own: its workspace manifest names the packages the copy
    /// holds, and every one of them resolves offline.
    #[test]
    fn the_copy_of_the_built_in_packages_loads_as_a_workspace() {
        let builtins = builtins().unwrap();
        let copy =
            service::module_source(&builtins.digest, Path::new(&builtins.directory)).unwrap();
        assert_ne!(copy, Path::new(&builtins.directory));
        let lockfile = workspace_root(&copy).join(LOCKFILE);
        metadata(&copy, &lockfile).unwrap();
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

        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/evoserve");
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
                    "model = \"m\"\n[dependencies]\nevoserve = {{ path = \"{}\" }}\n",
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
        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/evoserve");
        let write = |chunk: u32, extra: &str| {
            write_package(
                directory.path(),
                "d",
                &format!(
                    "model = \"m\"\n\
                     [package.metadata.evoserve.scheduler_config]\nchunked_prefill_size = {chunk}\n\
                     [dependencies]\nevoserve = {{ path = \"{}\" }}\n{extra}",
                    interface.display()
                ),
                &[],
            );
        };
        let address = directory.path().to_string_lossy().into_owned();
        write(512, "");
        let served = Package::read(&address).unwrap();
        assert!(served.config.package.is_some(), "the package has a module");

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
                proto::reload::Effect::Step
            )]
        );

        write(1024, "serde = \"1\"\n");
        assert_ne!(
            Package::read(&address).unwrap().source.digest,
            served.source.digest
        );
    }

    /// A package outside the tree resolves offline to the registry versions the tree's own build
    /// holds: its lockfile, written by the resolution, lists only packages of the tree's
    /// lockfile, at the tree's versions, however newer the versions the local index names.
    #[test]
    fn a_package_resolves_to_the_versions_the_tree_holds() {
        let directory = tempfile::tempdir().unwrap();
        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/evoserve");
        write_package(
            directory.path(),
            "d",
            &format!(
                "model = \"m\"\n[dependencies]\nevoserve = {{ path = \"{}\" }}\nhalf = \"2\"\n",
                interface.display()
            ),
            &[],
        );
        Package::read(&directory.path().to_string_lossy()).unwrap();

        let registry = |lock: &toml::Table| -> BTreeSet<(String, String, String)> {
            qualified_packages(lock)
                .unwrap()
                .iter()
                .map(lock_identity)
                .filter(|(_, _, source)| !source.is_empty())
                .collect()
        };
        let tree = registry(
            &read_lock(&Path::new(proto::WORKSPACE).join(LOCKFILE))
                .unwrap()
                .unwrap(),
        );
        let resolved = registry(
            &read_lock(&directory.path().join(LOCKFILE))
                .unwrap()
                .unwrap(),
        );
        assert!(resolved.iter().any(|(name, _, _)| name == "half"));
        assert!(
            resolved.is_subset(&tree),
            "{:?}",
            resolved.difference(&tree).collect::<Vec<_>>()
        );
    }

    /// Removing `[package.metadata.evoserve]` also removes an empty `[package.metadata]` table so
    /// manifests with and without metadata canonicalize identically, and `peek_local_name` reads
    /// `[package].name` for local directories while deferring git addresses.
    #[test]
    fn without_options_prunes_empty_metadata_and_peek_reads_local_name() {
        let with_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n\
                          [package.metadata.evoserve]\nmodel = \"m\"\n";
        let without_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n";
        assert_eq!(
            without_options(with_meta).unwrap(),
            without_options(without_meta).unwrap()
        );

        let directory = tempfile::tempdir().unwrap();
        write_package(directory.path(), "qwen36-live", "model = \"m\"", &[]);
        let address = directory.path().to_string_lossy().into_owned();
        let (name, resolved) = Package::peek_local_name(&address).unwrap();
        assert_eq!(name, "qwen36-live");
        assert_eq!(resolved, std::path::absolute(&address).unwrap());
        assert!(Package::peek_local_name("https://example.com/repo.git#main").is_none());
    }

    /// A controller's options replace the manifest's metadata and keep the source; the result
    /// reads back as itself.
    #[test]
    fn options_replace_the_metadata_alone() {
        let directory = tempfile::tempdir().unwrap();
        write_package(directory.path(), "d", "model = \"m\"", &[]);
        let package = Package::read(&directory.path().to_string_lossy()).unwrap();

        let mut config = package.config.clone();
        config.max_running_requests = std::num::NonZeroUsize::new(7).unwrap();
        let changed = with_config(&package, config).unwrap();
        assert_eq!(changed.config.max_running_requests.get(), 7);
        assert_eq!(changed.source, package.source);
        assert_eq!(
            changed.files.get(Path::new("src/main.rs")),
            package.files.get(Path::new("src/main.rs"))
        );
        assert_eq!(
            Package::from_files(changed.files.clone(), changed.source.clone()).unwrap(),
            changed
        );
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

    /// Every package the repository publishes (`configs/<model>/<deployment>`) reads: its
    /// options are the configuration's and valid.
    #[test]
    fn published_packages_read() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let mut read = 0;
        for model in std::fs::read_dir(&root).unwrap() {
            let model_path = model.unwrap().path();
            if !model_path.is_dir() {
                continue;
            }
            for deployment in std::fs::read_dir(&model_path).unwrap() {
                let directory = deployment.unwrap().path();
                if !directory.is_dir() {
                    continue;
                }
                let package = Package::read(&directory.to_string_lossy())
                    .unwrap_or_else(|error| panic!("{}: {error:#}", directory.display()));
                if let Err(error) = crate::config::validate(&package.config, &package.stated) {
                    panic!("{}: {error:#}", directory.display());
                }
                read += 1;
            }
        }
        assert!(read > 0, "configs/ publishes packages");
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
