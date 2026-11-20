//! The deployment's package: a Rust crate, the root package of the deployment (the architecture documentation
//! §3.1, §3.2).
//!
//! `uniserve serve <address>` names one package, a local directory or a git address. Its
//! `Cargo.toml` states the package's name, which is the deployment's, the packages the
//! deployment is composed of as ordinary `[dependencies]`, and the option values in
//! `[package.metadata.uniserve]`, the table Cargo leaves to external tools: the options of
//! vLLM's and SGLang's command lines under the same names. Only the root package's options are
//! read; an option the table does not state takes its default. Its `main` composes the packages
//! by calling each one's `register`.
//!
//! [`Package::read`] resolves an address to a directory (a git address is cloned into the
//! base's cache and checked out at the commit it names), reads the manifest's options and keeps
//! the root package's own files, which a revision stores ([`revision`]). What the deployment's
//! module is built from is identified by a digest ([`Source::digest`]): the files of every path
//! package the root package depends on, transitively, and the `Cargo.lock` that pins every
//! other dependency. A package that depends on the interface crate `uniserve` has a module: the
//! engines build it from the package's directory and serve what its `main` registers
//! (`proto::config::Package`).

pub mod copy;
pub mod revision;
pub(crate) mod trace;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::Digest as _;

use crate::config::{Config, Stated};

/// The package's manifest.
pub const MANIFEST: &str = "Cargo.toml";

/// The lockfile beside the manifest, or at the root of the workspace the package belongs to.
pub const LOCKFILE: &str = "Cargo.lock";

/// The key of the manifest's `[package.metadata]` that holds the deployment's options.
pub const METADATA: &str = "uniserve";

/// The interface crate: a package that depends on it registers implementations of interfaces,
/// so it has a module the engines build and load.
const INTERFACE: &str = "uniserve";

/// Directories of a package's tree that hold no source: build products and the repository's
/// own database.
const SKIPPED: [&str; 2] = ["target", ".git"];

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
    /// the lockfile, then every file of every path package the root package depends on.
    pub digest: String,
}

/// A deployment's package: its name, its options and the root package's files.
#[derive(Debug, Clone, PartialEq)]
pub struct Package {
    /// The package's name: the deployment's, which names its persistent state on every node.
    pub name: String,
    /// Where it was read from.
    pub source: Source,
    /// The configuration its `[package.metadata.uniserve]` states, every unstated option at its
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
            .join("uniserve/sources");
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
            .join("uniserve/sources");
        let (package, source_files) = Self::read_in_with_source(&cache, address)?;
        copy::keep_source(&package, source_files)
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

    /// [`Self::read_in`], also returning the collected module source tree so callers that keep a
    /// source copy do not resolve the dependency graph a second time.
    fn read_in_with_source(
        cache: &Path,
        address: &str,
    ) -> anyhow::Result<(Self, BTreeMap<PathBuf, Vec<u8>>)> {
        let (address, directory, commit) = checkout(cache, address)?;
        // Resolving writes the lockfile of a package that has none, which the files then hold.
        let (digest, source_files) = source(&directory)
            .with_context(|| format!("resolving the package in {}", directory.display()))?;
        let mut files = BTreeMap::new();
        collect(&directory, &directory, &mut files)?;
        let commit = commit.or_else(|| head_commit(&directory));
        let source = Source {
            address,
            directory,
            commit,
            digest,
        };
        let package = Self::from_files(files, source)?;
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
        };
        let mut package = Self::from_files(files, source)?;
        package.config.package = config.package;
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
        && *config == right.config
        && *stated == right.stated
        && *files == right.files
}

/// `package`'s options as TOML: its configuration's non-default options, the table its
/// manifest's `[package.metadata.uniserve]` holds.
///
/// # Errors
///
/// Fails when the configuration has no TOML form.
pub fn text(package: &Package) -> anyhow::Result<String> {
    let mut config = package.config.clone();
    config.package = None;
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

/// `config`'s non-default options as a TOML table, without the module the base sets.
fn options_table(config: &Config) -> anyhow::Result<toml::Table> {
    let mut config = config.clone();
    config.package = None;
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
fn hex(bytes: &[u8]) -> String {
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
/// whose type is `NT_GNU_BUILD_ID` (3), in the little-endian layout of the hosts UniServe runs on.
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

/// The version of `uniserve` a revision records: the release and the digest of the executable.
pub(crate) fn uniserve_version() -> String {
    let digest = own_image();
    format!(
        "{} ({})",
        env!("CARGO_PKG_VERSION"),
        digest.get(..12).unwrap_or(digest)
    )
}

/// cargo: the one the process's environment names (`CARGO`), else rustup's in the user's home,
/// else the one on the `PATH`.
pub(crate) fn cargo() -> PathBuf {
    std::env::var_os("CARGO")
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("HOME")?;
            Some(PathBuf::from(home).join(".cargo/bin/cargo"))
        })
        .filter(|cargo| cargo.exists())
        .unwrap_or_else(|| PathBuf::from("cargo"))
}

/// Cached result of `cargo metadata --offline` for a root package directory: its workspace root,
/// sorted transitive path-package directories, and the content hashes of `Cargo.lock` and every
/// resolved path package's `Cargo.toml` (root manifest hashed without `[package.metadata.uniserve]`).
///
/// While every recorded manifest and `Cargo.lock` keep the same hashes — which holds across all
/// option edits under `[package.metadata.uniserve]` and all `src/*.rs` edits — the resolved path
/// dependency graph is unchanged and `cargo metadata --offline` does not need to spawn again.
struct CachedMetadataGraph {
    workspace_root: PathBuf,
    lockfile_hash: [u8; 32],
    manifests: Vec<(PathBuf, [u8; 32])>,
    directories: Vec<PathBuf>,
}

static METADATA_CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedMetadataGraph>>> = OnceLock::new();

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
/// Packages that do not depend on the `uniserve` interface crate build no wasm module and skip
/// `cargo metadata` completely. Packages that depend on `uniserve` validate and reuse the cached
/// path-dependency graph when `Cargo.lock` and every resolved `Cargo.toml` (ignoring
/// `[package.metadata.uniserve]` on the root) are unchanged.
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
        let workspace_root = workspace_manifest(base)
            .and_then(|path| path.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| base.to_path_buf());
        return Ok((workspace_root, vec![base.to_path_buf()]));
    }

    let root_hash = sha256(&without_options(&root_manifest_bytes)?);
    if let Some(hit) = {
        let cache = service::lock(METADATA_CACHE.get_or_init(Mutex::default));
        cache.get(base).and_then(|entry| {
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
            manifests_ok.then(|| (entry.workspace_root.clone(), entry.directories.clone()))
        })
    } {
        return Ok(hit);
    }

    let output = Command::new(cargo())
        .current_dir(directory)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--manifest-path",
        ])
        .arg(directory.join(MANIFEST))
        .output()
        .context("running cargo metadata")?;
    if !output.status.success() {
        bail!(
            "cargo metadata: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let metadata: Metadata =
        serde_json::from_slice(&output.stdout).context("reading cargo metadata's response")?;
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
    {
        let mut cache = service::lock(METADATA_CACHE.get_or_init(Mutex::default));
        cache.insert(
            base.to_path_buf(),
            CachedMetadataGraph {
                workspace_root: metadata.workspace_root.clone(),
                lockfile_hash,
                manifests,
                directories: directories.clone(),
            },
        );
    }
    Ok((metadata.workspace_root, directories))
}

/// What the module of the package in `directory` is built from, and its digest: the lowercase
/// hexadecimal SHA-256 over its workspace's lockfile, then, for every path package the root
/// package depends on transitively (itself included), each file of its directory by its path,
/// in order, then the manifest of each workspace those packages belong to that is no package of
/// them, and the toolchain and cargo configuration files cargo and rustup read in the root
/// package's directory and its parents. The files are returned by their absolute paths, the root
/// package's under `directory`: a node of the deployment writes them at those paths under its
/// copy of the source (`service::source_copy`) and builds the module there.
fn source(directory: &Path) -> anyhow::Result<(String, BTreeMap<PathBuf, Vec<u8>>)> {
    // Cargo states canonical manifest paths. The root package's files are named by their place
    // in it, so copies of one source at two places have one digest, and returned under
    // `directory` as the deployment names it; a file outside it by its own path.
    let base = directory
        .canonicalize()
        .unwrap_or_else(|_| directory.to_path_buf());
    let (workspace_root, directories) = resolve_path_graph(directory, &base)?;
    let placed = |file: &Path| match file.strip_prefix(&base) {
        Ok(inside) => directory.join(inside),
        Err(_) => file.to_path_buf(),
    };
    let mut hasher = sha2::Sha256::new();
    let mut source = BTreeMap::new();
    let lockfile = workspace_root.join(LOCKFILE);
    if let Ok(lock) = std::fs::read(&lockfile) {
        hasher.update(&lock);
        source.insert(placed(&lockfile), lock);
    }
    for root in &directories {
        let mut files = BTreeMap::new();
        collect(root, root, &mut files)?;
        let named = root.strip_prefix(&base).unwrap_or(root);
        for (path, contents) in files {
            let mut hashed = contents.clone();
            if path == Path::new(MANIFEST) {
                hashed = without_options(&contents)
                    .with_context(|| format!("reading {}", root.join(&path).display()))?;
            }
            hasher.update(named.join(&path).to_string_lossy().as_bytes());
            hasher.update((hashed.len() as u64).to_le_bytes());
            hasher.update(&hashed);
            source.insert(placed(&root.join(&path)), contents);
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
        if file.file_name() == Some(MANIFEST.as_ref()) {
            hashed = without_options(&contents)
                .with_context(|| format!("reading {}", file.display()))?;
        }
        let named = file.strip_prefix(&base).unwrap_or(&file);
        hasher.update(named.to_string_lossy().as_bytes());
        hasher.update((hashed.len() as u64).to_le_bytes());
        hasher.update(&hashed);
        source.insert(placed(&file), contents);
    }
    Ok((hex(&hasher.finalize()), source))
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
/// options (`[package.metadata.uniserve]`), which cargo neither reads nor hands to a build, so a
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

/// Collects every file under `directory` into `files`, by its path relative to `root`, build
/// products and repositories' databases left out.
fn collect(
    root: &Path,
    directory: &Path,
    files: &mut BTreeMap<PathBuf, Vec<u8>>,
) -> anyhow::Result<()> {
    let entries = std::fs::read_dir(directory)
        .with_context(|| format!("reading the package's {}", directory.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("reading {}", directory.display()))?;
        let path = entry.path();
        let kind = entry
            .file_type()
            .with_context(|| format!("reading {}", path.display()))?;
        if kind.is_dir() {
            let skipped = entry
                .file_name()
                .to_str()
                .is_some_and(|name| SKIPPED.contains(&name));
            if !skipped {
                collect(root, &path, files)?;
            }
        } else if kind.is_file() {
            let contents =
                std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            let relative = path
                .strip_prefix(root)
                .with_context(|| format!("{} lies outside the package", path.display()))?;
            files.insert(relative.to_owned(), contents);
        }
    }
    Ok(())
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
                 [package.metadata.uniserve]\n{options}\n\n[workspace]\n"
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

    /// The deployment's options are not its module's source: a package that depends on the
    /// interface crate keeps its module's digest when its options alone change, so a change of
    /// the prefill chunk reaches the serving engines at their next step and builds no kernel
    /// generation; a change of the manifest's own dependencies is a change of the module.
    #[test]
    fn a_change_of_options_alone_keeps_the_module() {
        let directory = tempfile::tempdir().unwrap();
        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/uniserve");
        let write = |chunk: u32, extra: &str| {
            write_package(
                directory.path(),
                "d",
                &format!(
                    "model = \"m\"\n\
                     [package.metadata.uniserve.scheduler_config]\nchunked_prefill_size = {chunk}\n\
                     [dependencies]\nuniserve = {{ path = \"{}\" }}\n{extra}",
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

    /// Removing `[package.metadata.uniserve]` also removes an empty `[package.metadata]` table so
    /// manifests with and without metadata canonicalize identically, and `peek_local_name` reads
    /// `[package].name` for local directories while deferring git addresses.
    #[test]
    fn without_options_prunes_empty_metadata_and_peek_reads_local_name() {
        let with_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n\
                          [package.metadata.uniserve]\nmodel = \"m\"\n";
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
