//! Hugging Face Hub checkpoint resolution and snapshot fetching.
//!
//! Snapshots live in the standard Hugging Face cache layout every Hub client shares:
//! `<cache>/models--<owner>--<name>/` holds `refs/<revision>` (the commit a branch or tag names),
//! `blobs/<blob>` (file contents, named by their LFS SHA-256 or git blob id) and
//! `snapshots/<commit>/<path>` (relative symbolic links into `blobs/`).
//!
//! A snapshot is complete only when every file the Hub lists for it is present with the size the
//! listing states, and, when the Hub states one, with the LFS SHA-256 it states. Completeness is
//! recorded per scope (a commit, or one folder of it) in `listings/<commit>[/<folder>].json`
//! beside the layout above: the record holds the scope's listing and is rewritten, atomically
//! and last, with `complete` set once every file was fetched and checked. A download that ends
//! early leaves its record incomplete, and the next online resolution lists the commit again and
//! fetches only the files still missing, resuming a partial blob where it stopped.
//!
//! A snapshot without any record was placed by another Hub client; it counts as complete only
//! once an online resolution checks it against the Hub's listing. Without the network
//! (`HF_HUB_OFFLINE`, or a cache-only lookup) the operator's cache is what can be read: a
//! recorded snapshot is read when its record is complete and its files are present, an unrecorded
//! one as the operator placed it.
//!
//! Every name the Hub supplies becomes a path only once checked: the commit must be a commit id,
//! each listed file name a relative path of plain segments (no `..`, `.`, empty segment, absolute
//! path or NUL), and each blob name the hexadecimal digest it is. Every request is bounded by the
//! connect and idle timeout `HF_HUB_DOWNLOAD_TIMEOUT` and the listing also by
//! `HF_HUB_ETAG_TIMEOUT`, as the Hugging Face clients read them.

use std::fmt;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hf_hub::{Cache, Repo, RepoType};
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, RANGE};
use reqwest::{StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use thiserror_ext::AsReport as _;

use crate::error::{Error, Result};

/// The Hub's endpoint when `HF_ENDPOINT` names none.
const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// The connect and idle timeout of every Hub request when `HF_HUB_DOWNLOAD_TIMEOUT` states none:
/// the Hugging Face clients' default.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

/// The whole-request timeout of the Hub's listing when `HF_HUB_ETAG_TIMEOUT` states none: the
/// Hugging Face clients' default for a repository's metadata.
const DEFAULT_LISTING_TIMEOUT: Duration = Duration::from_secs(10);

/// How long another process may hold a blob's download without its partial file changing before
/// this one stops waiting for it: a downloader that writes nothing for this long is stuck.
const LOCK_SILENCE: Duration = Duration::from_secs(120);

/// How often a wait for another process's download looks at it again.
const LOCK_POLL: Duration = Duration::from_millis(200);

/// A checkpoint in a Hugging Face model repository at one revision (`<owner>/<name>@<rev>[/<dir>]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubAsset {
    repository: String,
    revision: String,
    subfolder: Option<String>,
}

impl HubAsset {
    /// Parses `<owner>/<name>[@<revision>][/<folder>]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for malformed repository names, empty or `.`/`..` revisions, or
    /// unsafe subfolder components (`.`, `..`, empty).
    pub fn parse(text: &str) -> Result<Self> {
        Self::parsed(text, false)
    }

    /// Parses either `hf://<owner>/<name>[@<revision>][/<folder>]` or a bare
    /// `<owner>/<name>[@<revision>][/<folder>]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `text` does not name a valid Hugging Face checkpoint.
    pub fn parse_locator(text: &str) -> Result<Self> {
        let stripped = text.strip_prefix("hf://").unwrap_or(text);
        Self::parsed(stripped, false)
    }

    /// Parses `hf://<owner>/<name>@<revision>[/<folder>]` requiring an explicit revision.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `text` does not match the pinned format.
    pub fn parse_pin(text: &str) -> Result<Self> {
        let pinned = text.strip_prefix("hf://").ok_or_else(|| {
            Error::invalid(format!("{text:?} is not hf://<owner>/<name>@<revision>"))
        })?;
        Self::parsed(pinned, true)
    }

    /// The `<owner>/<name>` repository identifier.
    pub fn repository(&self) -> &str {
        &self.repository
    }

    /// The git reference or commit SHA to resolve.
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Optional subdirectory inside the repository snapshot.
    pub fn subfolder(&self) -> Option<&str> {
        self.subfolder.as_deref()
    }

    /// The asset locked at `commit`, the commit its revision resolved to:
    /// `hf://<owner>/<name>@<commit>[/<folder>]`, which [`HubAsset::parse_pin`] reads back and
    /// which names the same snapshot whatever its revision names later.
    pub fn locked(&self, commit: &str) -> String {
        format!("hf://{}", self.at_commit(commit))
    }

    fn parsed(text: &str, pinned: bool) -> Result<Self> {
        let refused = || {
            Error::invalid(format!(
                "{text:?} names no Hugging Face checkpoint: state <owner>/<name>, with @<revision> \
                 and optional /<folder>"
            ))
        };
        let named = |part: &str| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
        };
        let (owner, rest) = text.split_once('/').ok_or_else(refused)?;
        let (name, subfolder) = match rest.split_once('/') {
            Some((name, subfolder)) => (name, Some(subfolder)),
            None => (rest, None),
        };
        let (name, revision) = match name.split_once('@') {
            Some((name, revision)) => (name, Some(revision)),
            None => (name, None),
        };
        // A revision names `refs/<revision>` in the cache, so it is one plain path segment.
        let plain = |segment: &str| {
            !segment.is_empty() && segment != "." && segment != ".." && !segment.contains('\0')
        };
        let folder = |folder: &str| folder.split('/').all(plain);
        if !named(owner)
            || !named(name)
            || revision.is_some_and(|revision| !plain(revision))
            || (pinned && revision.is_none())
            || subfolder.is_some_and(|subfolder| !folder(subfolder))
        {
            return Err(refused());
        }
        let repository = format!("{owner}/{name}");
        Ok(Self {
            revision: match revision {
                Some(revision) => revision.to_owned(),
                None => Repo::model(repository.clone()).revision().to_owned(),
            },
            repository,
            subfolder: subfolder.map(str::to_owned),
        })
    }

    fn repo(&self) -> Repo {
        self.at(&self.revision)
    }

    fn at(&self, revision: &str) -> Repo {
        Repo::with_revision(
            self.repository.clone(),
            RepoType::Model,
            revision.to_owned(),
        )
    }

    fn at_commit(&self, commit: &str) -> String {
        Self {
            revision: commit.to_owned(),
            ..self.clone()
        }
        .to_string()
    }

    fn within(&self, snapshot: PathBuf) -> PathBuf {
        match &self.subfolder {
            Some(subfolder) => snapshot.join(subfolder),
            None => snapshot,
        }
    }

    /// The repository's folder in `cache` (`models--<owner>--<name>`).
    fn folder(&self, cache: &Cache) -> PathBuf {
        cache.path().join(self.repo().folder_name())
    }

    /// Where the completeness record of this asset's scope at `commit` lives in `cache`.
    fn record_path(&self, cache: &Cache, commit: &str) -> PathBuf {
        let listings = self.folder(cache).join("listings");
        match &self.subfolder {
            Some(subfolder) => listings.join(commit).join(format!("{subfolder}.json")),
            None => listings.join(format!("{commit}.json")),
        }
    }
}

impl fmt::Display for HubAsset {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.repository, self.revision)?;
        if let Some(subfolder) = &self.subfolder {
            write!(formatter, "/{subfolder}")?;
        }
        Ok(())
    }
}

fn default_timeout() -> Duration {
    DEFAULT_TIMEOUT
}

fn default_listing_timeout() -> Duration {
    DEFAULT_LISTING_TIMEOUT
}

/// Standard Hugging Face environment settings (`HF_HUB_CACHE`, `HF_HOME`, `HF_ENDPOINT`,
/// `HF_TOKEN`, `HF_HUB_OFFLINE`, `HF_HUB_DOWNLOAD_TIMEOUT`, `HF_HUB_ETAG_TIMEOUT`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubSettings {
    /// Primary Hugging Face Hub cache directory (`HF_HUB_CACHE`, else `HF_HOME/hub`, else
    /// `XDG_CACHE_HOME/huggingface/hub`, else `$HOME/.cache/huggingface/hub`).
    pub cache: PathBuf,
    /// Additional read-only fallback cache directories consulted when looking up cached snapshots
    /// (for example `$HOME/.cache/huggingface/hub` when `XDG_CACHE_HOME` is redirected per-worker).
    #[serde(default)]
    pub fallback_caches: Vec<PathBuf>,
    pub endpoint: Option<String>,
    pub token: Option<String>,
    pub offline: bool,
    /// The connect timeout of every Hub request and the longest a response may go without
    /// delivering a byte (`HF_HUB_DOWNLOAD_TIMEOUT`, in seconds; 10 by default).
    #[serde(default = "default_timeout")]
    pub timeout: Duration,
    /// The longest the Hub's listing of a revision may take as a whole (`HF_HUB_ETAG_TIMEOUT`, in
    /// seconds; 10 by default).
    #[serde(default = "default_listing_timeout")]
    pub listing_timeout: Duration,
}

impl HubSettings {
    /// Reads settings from the current process environment.
    ///
    /// # Errors
    ///
    /// As [`HubSettings::from_variables`].
    pub fn from_env() -> Result<Self> {
        Self::from_variables(|name| std::env::var(name).ok())
    }

    /// Reads settings from the variable lookup function `variable`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `HF_HUB_OFFLINE` is neither boolean true nor false, or a
    /// timeout is not a positive number of seconds.
    pub fn from_variables(variable: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let variable = |name: &str| variable(name).filter(|value| !value.is_empty());
        let offline = match variable("HF_HUB_OFFLINE")
            .map(|value| value.to_ascii_uppercase())
            .as_deref()
        {
            None | Some("0" | "OFF" | "NO" | "FALSE") => false,
            Some("1" | "ON" | "YES" | "TRUE") => true,
            Some(other) => {
                return Err(Error::invalid(format!(
                    "HF_HUB_OFFLINE is {other:?}: state 1 to read only the cache, or 0"
                )));
            }
        };
        let seconds = |name: &str, default: Duration| -> Result<Duration> {
            let Some(value) = variable(name) else {
                return Ok(default);
            };
            value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "{name} is {value:?}: state a positive number of seconds"
                    ))
                })
        };
        let home = variable("HF_HOME").map(PathBuf::from).unwrap_or_else(|| {
            variable("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| variable("HOME").map(|home| Path::new(&home).join(".cache")))
                .unwrap_or_else(|| PathBuf::from(".cache"))
                .join("huggingface")
        });
        let cache = variable("HF_HUB_CACHE").map_or_else(|| home.join("hub"), PathBuf::from);
        let mut fallback_caches = Vec::new();
        if let Some(user_home) = variable("HOME") {
            let default_hub = Path::new(&user_home)
                .join(".cache")
                .join("huggingface")
                .join("hub");
            if default_hub != cache {
                fallback_caches.push(default_hub);
            }
        }
        Ok(Self {
            cache,
            fallback_caches,
            endpoint: variable("HF_ENDPOINT"),
            token: variable("HF_TOKEN"),
            offline,
            timeout: seconds("HF_HUB_DOWNLOAD_TIMEOUT", DEFAULT_TIMEOUT)?,
            listing_timeout: seconds("HF_HUB_ETAG_TIMEOUT", DEFAULT_LISTING_TIMEOUT)?,
        })
    }

    /// Candidate cache directories in lookup order: primary [`Self::cache`] first, then each entry
    /// in [`Self::fallback_caches`].
    pub fn cache_dirs(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(self.cache.as_path())
            .chain(self.fallback_caches.iter().map(PathBuf::as_path))
    }
}

/// Hugging Face Hub client paired with its local cache directories.
pub struct Hub {
    client: reqwest::Client,
    endpoint: Url,
    token: Option<String>,
    cache: Cache,
    fallback_caches: Vec<Cache>,
    offline: bool,
    listing_timeout: Duration,
}

/// A snapshot directory with the commit it is of and the files of it that were resolved.
pub struct Snapshot {
    directory: PathBuf,
    commit: String,
    files: Vec<String>,
}

impl Snapshot {
    /// The commit the snapshot is of: the one the asset's revision resolved to.
    pub fn commit(&self) -> &str {
        &self.commit
    }

    /// Directory holding the checkpoint snapshot.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Checkpoint-relative files the snapshot was checked to hold (empty for a local directory or
    /// a snapshot another Hub client placed, which was read without a listing).
    pub fn files(&self) -> &[String] {
        &self.files
    }
}

/// One file of a commit, as the Hub's listing states it and the completeness record keeps it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Listed {
    /// The file's path in the repository: plain relative segments, checked.
    path: String,
    /// Its size in bytes.
    size: u64,
    /// The SHA-256 of an LFS file's content, lowercase hexadecimal.
    sha256: Option<String>,
    /// The blob its content is stored as in `blobs/`: the LFS SHA-256, else the git blob id.
    blob: String,
}

/// What this crate recorded of one scope (a commit, or one folder of it): its files as the Hub
/// listed them, and whether every one of them was fetched and checked.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Record {
    complete: bool,
    files: Vec<Listed>,
}

/// What a cache holds of an asset at the commit its revision names.
enum Cached {
    /// A snapshot whose complete record's files are all present at their listed sizes.
    Complete(Snapshot),
    /// A snapshot no record describes: another Hub client placed it.
    Unrecorded(Snapshot),
    /// A recorded snapshot whose fetch did not finish, or whose files are no longer all present.
    Incomplete,
    /// Nothing.
    Absent,
}

/// The Hub's listing of a revision (`/api/models/<repo>/revision/<rev>?blobs=true`).
#[derive(Deserialize)]
struct Listing {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    sha256: String,
    size: u64,
}

impl Hub {
    /// Constructs a Hub client from `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when the endpoint is not a URL or the HTTP client cannot be
    /// built.
    pub fn new(settings: HubSettings) -> Result<Self> {
        let cache = Cache::new(settings.cache);
        let fallback_caches = settings
            .fallback_caches
            .into_iter()
            .map(Cache::new)
            .collect();
        let endpoint = settings.endpoint.as_deref().unwrap_or(DEFAULT_ENDPOINT);
        let endpoint = Url::parse(endpoint).map_err(|error| {
            Error::invalid(format!("HF_ENDPOINT {endpoint:?} is not a URL: {error}"))
        })?;
        if endpoint.cannot_be_a_base() {
            return Err(Error::invalid(format!(
                "HF_ENDPOINT {endpoint} cannot hold a path"
            )));
        }
        // Both timeouts apply to every request: no connection attempt and no response read waits
        // longer than `timeout` for the peer. A redirect to another host drops the token.
        let client = reqwest::Client::builder()
            .connect_timeout(settings.timeout)
            .read_timeout(settings.timeout)
            .user_agent(concat!("hlse-download/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| {
                Error::invalid(format!(
                    "the Hugging Face Hub client cannot be built: {}",
                    error.as_report()
                ))
            })?;
        let token = settings.token.or_else(|| cache.token());
        Ok(Self {
            client,
            endpoint,
            token,
            cache,
            fallback_caches,
            offline: settings.offline,
            listing_timeout: settings.listing_timeout,
        })
    }

    /// Constructs a Hub client from the process environment.
    ///
    /// # Errors
    ///
    /// As [`HubSettings::from_env`] and [`Hub::new`].
    pub fn from_env() -> Result<Self> {
        Self::new(HubSettings::from_env()?)
    }

    /// Whether `HF_HUB_OFFLINE` forbids remote Hub network requests.
    pub fn is_offline(&self) -> bool {
        self.offline
    }

    fn caches(&self) -> impl Iterator<Item = &Cache> {
        std::iter::once(&self.cache).chain(self.fallback_caches.iter())
    }

    /// Looks up a cached snapshot of `asset` across the primary and fallback cache directories
    /// without performing any network I/O: a snapshot recorded complete whose files are present,
    /// or one another Hub client placed. A snapshot whose recorded fetch did not finish is not
    /// returned.
    ///
    /// Returns `Ok(None)` when no such snapshot is present.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading a cache reference or record fails with an error other than
    /// `NotFound`.
    pub fn try_cached_snapshot(&self, asset: &HubAsset) -> Result<Option<Snapshot>> {
        for cache in self.caches() {
            match lookup(cache, asset)? {
                Cached::Complete(snapshot) | Cached::Unrecorded(snapshot) => {
                    return Ok(Some(snapshot));
                }
                Cached::Incomplete | Cached::Absent => {}
            }
        }
        Ok(None)
    }

    /// Resolves `asset` from the local cache or fails with [`Error::NotCached`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCached`] when no cached snapshot exists, or [`Error::Io`] on read error.
    pub fn cached_snapshot(&self, asset: &HubAsset) -> Result<Snapshot> {
        if let Some(snapshot) = self.try_cached_snapshot(asset)? {
            return Ok(snapshot);
        }
        let expected = if is_commit(&asset.revision) {
            asset.within(
                self.cache
                    .repo(asset.at(&asset.revision))
                    .pointer_path(&asset.revision),
            )
        } else {
            asset.folder(&self.cache).join("refs").join(&asset.revision)
        };
        Err(Error::NotCached {
            asset: asset.to_string(),
            path: expected,
        })
    }

    /// Resolves `asset` to a complete local [`Snapshot`] holding `selection` (its files relative
    /// to the asset's folder; every file of it when `None`), fetching what the cache lacks.
    ///
    /// A snapshot recorded complete is returned without contacting the Hub. Otherwise the Hub's
    /// listing of the revision is read; a cache already holding every wanted file at its listed
    /// size is returned (and, in the primary cache, recorded complete), and else the missing files
    /// are fetched into the primary cache, each checked against its listed size and SHA-256 before
    /// it enters the snapshot. The revision's `refs` entry and the scope's complete record are
    /// written only once the whole scope is present.
    ///
    /// # Errors
    ///
    /// [`Error::NotCached`] when offline without a cached snapshot; [`Error::Remote`] when the Hub
    /// fails, a request times out, the listing names an unsafe path or a non-commit, or a fetched
    /// file differs from its listing; [`Error::Invalid`] when `selection` names a file the
    /// listing does not hold; [`Error::Io`] when the cache cannot be written.
    pub async fn snapshot(
        &self,
        asset: &HubAsset,
        selection: Option<&[String]>,
    ) -> Result<Snapshot> {
        if self.offline {
            let snapshot = self.cached_snapshot(asset)?;
            if let Some(missing) = selection
                .unwrap_or_default()
                .iter()
                .find(|name| !snapshot.directory.join(name).is_file())
            {
                return Err(Error::NotCached {
                    asset: asset.to_string(),
                    path: snapshot.directory.join(missing),
                });
            }
            return Ok(snapshot);
        }
        for cache in self.caches() {
            if let Cached::Complete(snapshot) = lookup(cache, asset)? {
                return select(asset, snapshot, selection);
            }
        }

        let (commit, scope) = self.listing(asset).await?;
        let wanted = wanted(asset, &scope, selection)?;
        let whole = selection.is_none();
        let files = relative(asset, &wanted);

        // A cache that already holds every wanted file at its listed size holds the snapshot.
        for (index, cache) in self.caches().enumerate() {
            let root = cache.repo(asset.at(&commit)).pointer_path(&commit);
            if wanted
                .iter()
                .all(|file| sized(&root.join(&file.path), file.size))
            {
                if index == 0 && whole {
                    self.finish(asset, &commit, scope)?;
                }
                return Ok(Snapshot {
                    directory: asset.within(root),
                    commit,
                    files,
                });
            }
        }

        // The record says the scope is being fetched before any of its files changes, so a fetch
        // that ends early is never read as another client's complete snapshot.
        let record_path = asset.record_path(&self.cache, &commit);
        write_atomically(
            &record_path,
            &record_bytes(&Record {
                complete: false,
                files: scope.clone(),
            })?,
        )?;
        for file in &wanted {
            self.place(asset, &commit, file).await?;
        }
        if whole {
            self.finish(asset, &commit, scope)?;
        }
        Ok(Snapshot {
            directory: asset.within(self.cache.repo(asset.at(&commit)).pointer_path(&commit)),
            commit,
            files,
        })
    }

    /// Records `scope` of `asset` at `commit` complete in the primary cache, then points the
    /// revision's `refs` entry at the commit: the last two writes of a resolution.
    fn finish(&self, asset: &HubAsset, commit: &str, scope: Vec<Listed>) -> Result<()> {
        write_atomically(
            &asset.record_path(&self.cache, commit),
            &record_bytes(&Record {
                complete: true,
                files: scope,
            })?,
        )?;
        if asset.revision != commit {
            let reference = asset.folder(&self.cache).join("refs").join(&asset.revision);
            write_atomically(&reference, commit.as_bytes())?;
        }
        Ok(())
    }

    /// The commit `asset`'s revision names and the files of `asset`'s scope, as the Hub lists
    /// them, every name checked before it becomes a path.
    async fn listing(&self, asset: &HubAsset) -> Result<(String, Vec<Listed>)> {
        let remote = |message: String| Error::Remote {
            model: asset.to_string(),
            message,
        };
        let (owner, name) = asset
            .repository
            .split_once('/')
            .ok_or_else(|| remote("the repository has no owner".to_owned()))?;
        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .map_err(|()| remote("the endpoint cannot hold a path".to_owned()))?
            .pop_if_empty()
            .extend([
                "api",
                "models",
                owner,
                name,
                "revision",
                asset.revision.as_str(),
            ]);
        url.query_pairs_mut().append_pair("blobs", "true");

        let response = self
            .authorized(self.client.get(url))
            .timeout(self.listing_timeout)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|error| remote(format!("listing the revision: {}", error.as_report())))?;
        let body = response.bytes().await.map_err(|error| {
            remote(format!(
                "reading the revision's listing: {}",
                error.as_report()
            ))
        })?;
        let listing: Listing = serde_json::from_slice(&body)
            .map_err(|error| remote(format!("the revision's listing does not parse: {error}")))?;

        if !is_commit(&listing.sha) {
            return Err(remote(format!(
                "the Hub names {:?} as the revision's commit, which is not a commit id",
                listing.sha
            )));
        }
        let folder = asset
            .subfolder
            .as_ref()
            .map(|subfolder| format!("{subfolder}/"));
        let mut scope = Vec::new();
        for sibling in listing.siblings {
            let file = listed(sibling).map_err(remote)?;
            let inside = folder
                .as_ref()
                .is_none_or(|folder| file.path.starts_with(folder.as_str()));
            if inside {
                scope.push(file);
            }
        }
        if scope.is_empty() {
            return Err(remote(format!(
                "the revision lists no file{}",
                asset
                    .subfolder
                    .as_ref()
                    .map_or_else(String::new, |subfolder| format!(" in {subfolder}/"))
            )));
        }
        Ok((listing.sha, scope))
    }

    /// Makes `file` of `asset` at `commit` present in the primary cache's snapshot: a link to its
    /// blob, which is fetched first when the cache does not hold it at its listed size.
    async fn place(&self, asset: &HubAsset, commit: &str, file: &Listed) -> Result<()> {
        let repo = self.cache.repo(asset.at(commit));
        let pointer = repo.pointer_path(commit).join(&file.path);
        if sized(&pointer, file.size) {
            return Ok(());
        }
        let blobs = asset.folder(&self.cache).join("blobs");
        let blob = blobs.join(&file.blob);
        if !sized(&blob, file.size) {
            self.download(asset, commit, file, &blobs).await?;
        }
        link(&pointer, file)
    }

    /// Downloads `file` into `blobs/<blob>`, resuming the partial `<blob>.incomplete` a previous
    /// attempt left, and renames it into place only once its size and LFS SHA-256 match the
    /// listing. A lock file serializes the download among processes sharing the cache.
    async fn download(
        &self,
        asset: &HubAsset,
        commit: &str,
        file: &Listed,
        blobs: &Path,
    ) -> Result<()> {
        let remote = |message: String| Error::Remote {
            model: asset.at_commit(commit),
            message: format!("downloading {}: {message}", file.path),
        };
        let io = |path: &Path| {
            let path = path.to_path_buf();
            move |source| Error::Io { path, source }
        };
        std::fs::create_dir_all(blobs).map_err(io(blobs))?;
        let blob = blobs.join(&file.blob);
        let partial = blobs.join(format!("{}.incomplete", file.blob));
        let _lock = lock_blob(&blobs.join(format!("{}.lock", file.blob)), &partial)
            .await
            .map_err(remote)?;
        // Another process may have finished the blob while this one waited for its lock.
        if sized(&blob, file.size) {
            return Ok(());
        }

        let mut target = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&partial)
            .map_err(io(&partial))?;
        let mut have = target.metadata().map_err(io(&partial))?.len();
        if have > file.size {
            target.set_len(0).map_err(io(&partial))?;
            have = 0;
        }
        let mut hasher = file.sha256.as_ref().map(|_| Sha256::new());
        if let Some(hasher) = hasher.as_mut()
            && have > 0
        {
            hash_prefix(&mut target, have, hasher).map_err(io(&partial))?;
        }

        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .map_err(|()| remote("the endpoint cannot hold a path".to_owned()))?
            .pop_if_empty()
            .extend(asset.repository.split('/'))
            .extend(["resolve", commit])
            .extend(file.path.split('/'));
        let mut request = self.authorized(self.client.get(url));
        if have > 0 {
            request = request.header(RANGE, format!("bytes={have}-"));
        }
        let mut response = request
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|error| remote(error.as_report().to_string()))?;
        match response.status() {
            StatusCode::PARTIAL_CONTENT => {
                let range = response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|value| value.to_str().ok())
                    .and_then(content_range)
                    .ok_or_else(|| remote("a partial response states no range".to_owned()))?;
                if range != (have, file.size) {
                    return Err(remote(format!(
                        "the Hub sent bytes from {} of {}, not from {have} of the listed {}",
                        range.0, range.1, file.size
                    )));
                }
            }
            // A server that ignores the range sends the whole file again.
            StatusCode::OK => {
                if have > 0 {
                    target.set_len(0).map_err(io(&partial))?;
                    have = 0;
                    hasher = file.sha256.as_ref().map(|_| Sha256::new());
                }
            }
            other => return Err(remote(format!("the Hub answered {other}"))),
        }
        target.seek(SeekFrom::Start(have)).map_err(io(&partial))?;
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| remote(error.as_report().to_string()))?
        {
            let after = have.saturating_add(chunk.len() as u64);
            if after > file.size {
                return Err(remote(format!(
                    "the Hub sent more than the listed {} bytes",
                    file.size
                )));
            }
            target.write_all(&chunk).map_err(io(&partial))?;
            if let Some(hasher) = hasher.as_mut() {
                hasher.update(&chunk);
            }
            have = after;
        }
        if have != file.size {
            return Err(remote(format!(
                "the transfer ended after {have} of the listed {} bytes",
                file.size
            )));
        }
        if let (Some(hasher), Some(expected)) = (hasher, &file.sha256) {
            let digest = hex(&hasher.finalize());
            if &digest != expected {
                // The bytes are wrong as a whole, so nothing of them is resumed.
                drop(target);
                std::fs::remove_file(&partial).map_err(io(&partial))?;
                return Err(remote(format!(
                    "the content's SHA-256 is {digest}, the listing states {expected}"
                )));
            }
        }
        target.sync_all().map_err(io(&partial))?;
        drop(target);
        std::fs::rename(&partial, &blob).map_err(io(&blob))
    }

    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) => request.header(AUTHORIZATION, format!("Bearer {token}")),
            None => request,
        }
    }
}

/// What `cache` holds of `asset` at the commit its revision names.
fn lookup(cache: &Cache, asset: &HubAsset) -> Result<Cached> {
    let commit = if is_commit(&asset.revision) {
        asset.revision.clone()
    } else {
        let reference = asset.folder(cache).join("refs").join(&asset.revision);
        match std::fs::read_to_string(&reference) {
            // A reference that names no commit names no snapshot.
            Ok(commit) if is_commit(commit.trim()) => commit.trim().to_owned(),
            Ok(_) => return Ok(Cached::Absent),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Cached::Absent);
            }
            Err(source) => {
                return Err(Error::Io {
                    path: reference,
                    source,
                });
            }
        }
    };
    let root = cache.repo(asset.at(&commit)).pointer_path(&commit);
    let directory = asset.within(root.clone());
    let record_path = asset.record_path(cache, &commit);
    let record = match std::fs::read(&record_path) {
        // A record that does not parse records nothing complete.
        Ok(bytes) => Some(serde_json::from_slice::<Record>(&bytes).unwrap_or_default()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(source) => {
            return Err(Error::Io {
                path: record_path,
                source,
            });
        }
    };
    Ok(match record {
        Some(record)
            if record.complete
                && record
                    .files
                    .iter()
                    .all(|file| sized(&root.join(&file.path), file.size)) =>
        {
            Cached::Complete(Snapshot {
                directory,
                commit,
                files: relative(asset, &record.files),
            })
        }
        Some(_) => Cached::Incomplete,
        None if directory.is_dir() => Cached::Unrecorded(Snapshot {
            directory,
            commit,
            files: Vec::new(),
        }),
        None => Cached::Absent,
    })
}

/// `snapshot`, complete for its scope, as the resolution of `selection`.
fn select(asset: &HubAsset, snapshot: Snapshot, selection: Option<&[String]>) -> Result<Snapshot> {
    let Some(selection) = selection else {
        return Ok(snapshot);
    };
    if let Some(missing) = selection.iter().find(|name| !snapshot.files.contains(name)) {
        return Err(Error::invalid(format!("{asset} lists no file {missing:?}")));
    }
    Ok(Snapshot {
        files: selection.to_vec(),
        ..snapshot
    })
}

/// The files of `scope` that `selection` (names relative to `asset`'s folder) asks for.
fn wanted(asset: &HubAsset, scope: &[Listed], selection: Option<&[String]>) -> Result<Vec<Listed>> {
    let Some(selection) = selection else {
        return Ok(scope.to_vec());
    };
    let names = relative(asset, scope);
    selection
        .iter()
        .map(|name| {
            names
                .iter()
                .position(|listed| listed == name)
                .map(|index| scope[index].clone())
                .ok_or_else(|| Error::invalid(format!("{asset} lists no file {name:?}")))
        })
        .collect()
}

/// The paths of `files` relative to `asset`'s folder.
fn relative(asset: &HubAsset, files: &[Listed]) -> Vec<String> {
    files
        .iter()
        .map(|file| match &asset.subfolder {
            Some(subfolder) => file
                .path
                .strip_prefix(subfolder.as_str())
                .and_then(|path| path.strip_prefix('/'))
                .unwrap_or(&file.path)
                .to_owned(),
            None => file.path.clone(),
        })
        .collect()
}

/// One listed file with its name, size and blob checked, or why it is refused.
fn listed(sibling: Sibling) -> std::result::Result<Listed, String> {
    let path = sibling.rfilename;
    if !plain_path(&path) {
        return Err(format!(
            "the listing names {path:?}, which is not a relative path of plain segments"
        ));
    }
    let (size, sha256, blob) = match sibling.lfs {
        Some(lfs) => {
            if !is_hex(&lfs.sha256, 64) {
                return Err(format!(
                    "the listing states {:?} as the SHA-256 of {path:?}",
                    lfs.sha256
                ));
            }
            (lfs.size, Some(lfs.sha256.clone()), lfs.sha256)
        }
        None => {
            let size = sibling
                .size
                .ok_or_else(|| format!("the listing states no size of {path:?}"))?;
            let blob = sibling
                .blob_id
                .filter(|blob| is_hex(blob, 40))
                .ok_or_else(|| format!("the listing states no blob id of {path:?}"))?;
            (size, None, blob)
        }
    };
    Ok(Listed {
        path,
        size,
        sha256,
        blob,
    })
}

/// Whether `path` is a relative path of plain segments: not empty, no NUL, no leading `/`, and
/// no segment that is empty, `.` or `..`, so joined to a directory it stays inside it.
fn plain_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains('\0')
        && !path.starts_with('/')
        && path
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

/// Whether `path` is a regular file (after links) of exactly `size` bytes.
fn sized(path: &Path, size: u64) -> bool {
    std::fs::metadata(path).is_ok_and(|facts| facts.is_file() && facts.len() == size)
}

/// Points `pointer` at `file`'s blob with the relative link every Hub client writes
/// (`snapshots/<commit>/<path>` to `blobs/<blob>`), replacing what was there.
fn link(pointer: &Path, file: &Listed) -> Result<()> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| Error::Io { path, source }
    };
    let parent = pointer
        .parent()
        .ok_or_else(|| Error::invalid(format!("{} has no directory", pointer.display())))?;
    std::fs::create_dir_all(parent).map_err(io(parent))?;
    // A dangling or stale link from an earlier attempt gives way to the checked blob.
    if std::fs::symlink_metadata(pointer).is_ok() {
        std::fs::remove_file(pointer).map_err(io(pointer))?;
    }
    // From `snapshots/<commit>/<dirs...>` up to the repository folder: one step per segment of
    // the file's path (its directories and the commit's), plus `snapshots`.
    let depth = file.path.split('/').count() + 1;
    let target = format!("{}blobs/{}", "../".repeat(depth), file.blob);
    std::os::unix::fs::symlink(target, pointer).map_err(io(pointer))
}

/// Takes the lock serializing `partial`'s download among processes, waiting while another
/// holder's partial file keeps changing and giving up once it stays unchanged for
/// [`LOCK_SILENCE`].
async fn lock_blob(path: &Path, partial: &Path) -> std::result::Result<std::fs::File, String> {
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(|error| format!("opening the lock {}: {error}", path.display()))?;
    let written = || {
        std::fs::metadata(partial)
            .ok()
            .map(|facts| (facts.len(), facts.modified().ok()))
    };
    let mut seen = written();
    let mut changed = Instant::now();
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(error)) => {
                return Err(format!("locking {}: {error}", path.display()));
            }
        }
        let now = written();
        if now != seen {
            seen = now;
            changed = Instant::now();
        } else if changed.elapsed() >= LOCK_SILENCE {
            return Err(format!(
                "another process holds its download and wrote nothing for {LOCK_SILENCE:?}"
            ));
        }
        tokio::time::sleep(LOCK_POLL).await;
    }
}

/// Feeds the first `length` bytes of `file` to `hasher`.
fn hash_prefix(file: &mut std::fs::File, length: u64, hasher: &mut Sha256) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    let mut prefix = file.take(length);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = prefix.read(&mut buffer)?;
        if read == 0 {
            return Ok(());
        }
        hasher.update(&buffer[..read]);
    }
}

/// The `(first byte, total length)` a `Content-Range: bytes <first>-<last>/<total>` states.
fn content_range(value: &str) -> Option<(u64, u64)> {
    let (range, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (first, _) = range.split_once('-')?;
    Some((first.trim().parse().ok()?, total.trim().parse().ok()?))
}

fn record_bytes(record: &Record) -> Result<Vec<u8>> {
    serde_json::to_vec(record)
        .map_err(|error| Error::invalid(format!("encoding a listing record: {error}")))
}

/// Writes `bytes` to `path` so a reader sees either the previous content or all of the new one:
/// a synced temporary file beside it, renamed over it.
fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| Error::Io { path, source }
    };
    let parent = path
        .parent()
        .ok_or_else(|| Error::invalid(format!("{} has no directory", path.display())))?;
    std::fs::create_dir_all(parent).map_err(io(parent))?;
    let name = path
        .file_name()
        .ok_or_else(|| Error::invalid(format!("{} names no file", path.display())))?;
    let mut temporary = name.to_os_string();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = parent.join(temporary);
    let mut file = std::fs::File::create(&temporary).map_err(io(&temporary))?;
    file.write_all(bytes).map_err(io(&temporary))?;
    file.sync_all().map_err(io(&temporary))?;
    drop(file);
    std::fs::rename(&temporary, path).map_err(io(path))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn is_hex(text: &str, length: usize) -> bool {
    text.len() == length
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_commit(revision: &str) -> bool {
    is_hex(revision, 40)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hub_settings_follow_standard_env_precedence() {
        let settings = |variables: &[(&str, &str)]| {
            let map: std::collections::BTreeMap<String, String> = variables
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            HubSettings::from_variables(|name| map.get(name).cloned()).unwrap()
        };
        assert_eq!(
            settings(&[("HOME", "/home/u")]).cache,
            Path::new("/home/u/.cache/huggingface/hub")
        );
        assert!(settings(&[("HOME", "/home/u")]).fallback_caches.is_empty());

        let xdg = settings(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "/x")]);
        assert_eq!(xdg.cache, Path::new("/x/huggingface/hub"));
        assert_eq!(
            xdg.fallback_caches,
            vec![PathBuf::from("/home/u/.cache/huggingface/hub")]
        );
        assert_eq!(
            settings(&[("HOME", "/home/u"), ("HF_HOME", "/hf")]).cache,
            Path::new("/hf/hub")
        );
        assert_eq!(
            settings(&[("HF_HOME", "/hf"), ("HF_HUB_CACHE", "/shared/hub")]).cache,
            Path::new("/shared/hub")
        );

        let timed = settings(&[
            ("HF_HUB_DOWNLOAD_TIMEOUT", "2.5"),
            ("HF_HUB_ETAG_TIMEOUT", "30"),
        ]);
        assert_eq!(timed.timeout, Duration::from_millis(2500));
        assert_eq!(timed.listing_timeout, Duration::from_secs(30));
        assert_eq!(settings(&[]).timeout, DEFAULT_TIMEOUT);
        for refused in ["0", "-1", "soon"] {
            assert!(
                HubSettings::from_variables(|name| {
                    (name == "HF_HUB_DOWNLOAD_TIMEOUT").then(|| refused.to_owned())
                })
                .is_err(),
                "{refused}"
            );
        }
    }

    #[test]
    fn hub_asset_parsing_accepts_valid_and_rejects_escaping_paths() {
        assert_eq!(
            HubAsset::parse("org/model").unwrap().to_string(),
            "org/model@main"
        );
        assert_eq!(
            HubAsset::parse("org/adapters@v2/student/dense")
                .unwrap()
                .to_string(),
            "org/adapters@v2/student/dense"
        );
        assert_eq!(
            HubAsset::parse_locator("hf://org/base@9bfb6693").unwrap(),
            HubAsset::parse("org/base@9bfb6693").unwrap()
        );
        assert_eq!(
            HubAsset::parse_pin("hf://org/base@9bfb6693").unwrap(),
            HubAsset::parse("org/base@9bfb6693").unwrap()
        );
        for refused in [
            "model",
            "/srv/checkpoint",
            "s3://bucket/prefix",
            "org/model/../other",
            "org/model//extra",
            "org/model@",
            "org/model@..",
            "org/model@.",
        ] {
            assert!(HubAsset::parse(refused).is_err(), "{refused}");
        }
        for refused in ["/srv/checkpoint", "./base", "org/base", "hf://org/base"] {
            assert!(HubAsset::parse_pin(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn cached_snapshot_checks_fallback_cache_dirs_and_commit_shas() {
        let primary = tempfile::tempdir().unwrap();
        let fallback = tempfile::tempdir().unwrap();
        let sha = "bcf40ca6f457ed66f8badf13514943e390205fca";
        let snapshot_dir = fallback
            .path()
            .join("models--FastVideo--FastH3")
            .join("snapshots")
            .join(sha)
            .join("vsa-datafree");
        std::fs::create_dir_all(&snapshot_dir).unwrap();

        let hub = Hub::new(HubSettings {
            cache: primary.path().to_path_buf(),
            fallback_caches: vec![fallback.path().to_path_buf()],
            endpoint: None,
            token: None,
            offline: true,
            timeout: DEFAULT_TIMEOUT,
            listing_timeout: DEFAULT_LISTING_TIMEOUT,
        })
        .unwrap();
        let asset = HubAsset::parse(&format!("FastVideo/FastH3@{sha}/vsa-datafree")).unwrap();
        let found = hub.cached_snapshot(&asset).unwrap();
        assert_eq!(found.directory(), snapshot_dir);
    }

    #[test]
    fn listed_paths_must_be_plain_relative_segments() {
        for accepted in [
            "config.json",
            "a/b/c.safetensors",
            ".gitattributes",
            "a/.hidden",
        ] {
            assert!(plain_path(accepted), "{accepted}");
        }
        for refused in [
            "",
            "/etc/passwd",
            "../escape",
            "a/../../escape",
            "a/./b",
            ".",
            "a//b",
            "a/",
            "nul\0byte",
        ] {
            assert!(!plain_path(refused), "{refused:?}");
        }
    }
}
