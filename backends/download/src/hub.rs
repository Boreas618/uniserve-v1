//! Hugging Face Hub checkpoint resolution and snapshot fetching.
//!
//! Snapshots live in the standard Hugging Face cache layout every Hub client shares:
//! `<cache>/models--<owner>--<name>/` holds `refs/<revision>` (the commit a branch or tag names),
//! `blobs/<blob>` (file contents, named by their LFS SHA-256 or git blob id) and
//! `snapshots/<commit>/<path>` (relative symbolic links into `blobs/`).
//!
//! A snapshot is complete only when every file the Hub lists for it is present with the size the
//! listing states and with the cryptographic digest the listing states (LFS SHA-256 for LFS
//! objects, Git blob SHA-1 for non-LFS files). Completeness is recorded per scope (a commit, or
//! one folder of it) in `listings/<commit>[/<folder>].json` beside the layout above: the record
//! holds the scope's listing and is rewritten, atomically and last, with `complete` set once every
//! file was fetched and checked. A download that ends early leaves its record incomplete, and the
//! next online resolution lists the commit again and fetches only the files still missing,
//! resuming a partial blob where it stopped.
//!
//! A snapshot without any record was placed by another Hub client; it counts as complete only
//! once an online resolution checks its files' sizes and digests against the Hub's listing.
//! Without the network (`HF_HUB_OFFLINE`, or a cache-only lookup) the operator's cache is what can
//! be read: a recorded snapshot is read when its record is complete and its files are present, an
//! unrecorded one as the operator placed it.
//!
//! Every name the Hub supplies becomes a path only once checked: the commit must be a commit id,
//! each listed file name a relative path of plain segments (no `..`, `.`, empty segment, absolute
//! path or NUL), and each blob name the hexadecimal digest it is. Every request is bounded by the
//! connect and idle timeout `HF_HUB_DOWNLOAD_TIMEOUT` and the listing also by
//! `HF_HUB_ETAG_TIMEOUT`, as the Hugging Face clients read them.

use std::fmt;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, RANGE, RETRY_AFTER};
use reqwest::{StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use thiserror_ext::AsReport as _;

use crate::Progress;
use crate::error::{Error, Result};

/// The Hub's endpoint when `HF_ENDPOINT` names none.
const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// Default git revision when an asset omits `@<revision>`.
const DEFAULT_REVISION: &str = "main";

/// The connect and idle timeout of every Hub request when `HF_HUB_DOWNLOAD_TIMEOUT` states none:
/// the Hugging Face clients' default.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

/// The whole-request timeout of the Hub's listing when `HF_HUB_ETAG_TIMEOUT` states none: the
/// Hugging Face clients' default for a repository's metadata.
const DEFAULT_LISTING_TIMEOUT: Duration = Duration::from_secs(10);

/// Buffer threshold before flushing downloaded bytes to the blocking I/O pool, keeping Tokio's
/// single-threaded reactor free for heartbeats without excessive per-chunk task overhead.
const WRITE_FLUSH_BYTES: usize = 1 << 20;

/// Process-wide sequence number for unique temporary file and symlink names.
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Minimal standard Hugging Face Hub cache directory layout (`models--<owner>--<name>`).
#[derive(Debug, Clone)]
struct CacheDir(PathBuf);

impl CacheDir {
    fn new(path: PathBuf) -> Self {
        Self(path)
    }

    fn repo_dir(&self, repository: &str) -> PathBuf {
        self.0
            .join(format!("models--{}", repository.replace('/', "--")))
    }

    fn snapshot_dir(&self, repository: &str, commit: &str) -> PathBuf {
        self.repo_dir(repository).join("snapshots").join(commit)
    }
}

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
    pub(crate) fn parse_pin(text: &str) -> Result<Self> {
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
    /// `hf://<owner>/<name>@<commit>[/<folder>]`, which resolves to the same snapshot whatever
    /// its revision names later.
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
        let plain = |segment: &str| {
            !segment.is_empty() && segment != "." && segment != ".." && !segment.contains('\0')
        };
        let named = |part: &str| {
            plain(part)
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
            revision: revision.unwrap_or(DEFAULT_REVISION).to_owned(),
            repository,
            subfolder: subfolder.map(str::to_owned),
        })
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
    fn folder(&self, cache: &CacheDir) -> PathBuf {
        cache.repo_dir(&self.repository)
    }

    /// The snapshot root directory in `cache` at `commit`.
    fn snapshot_root(&self, cache: &CacheDir, commit: &str) -> PathBuf {
        cache.snapshot_dir(&self.repository, commit)
    }

    /// Where the completeness record of this asset's scope at `commit` lives in `cache`.
    fn record_path(&self, cache: &CacheDir, commit: &str) -> PathBuf {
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

/// Typed retry configuration for transient Hub HTTP responses (`429`, `5xx`, or non-timeout
/// connection errors).
///
/// Setting `max_attempts` to `1` disables in-call retries and relies on HTTP `Range` resume on
/// the next resolution attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryConfig {
    /// Total attempts per HTTP request (`1` means initial try only, no retries).
    pub max_attempts: usize,
    /// Base delay for exponential jittered backoff when the server omits `Retry-After`.
    pub base_delay: Duration,
}

impl RetryConfig {
    /// Disables in-call HTTP retries, relying purely on caller retry + HTTP `Range` resume.
    pub const fn none() -> Self {
        Self {
            max_attempts: 1,
            base_delay: Duration::ZERO,
        }
    }

    /// Effective attempt count (always at least `1`).
    pub const fn attempts(&self) -> usize {
        if self.max_attempts == 0 {
            1
        } else {
            self.max_attempts
        }
    }
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay: Duration::from_millis(100),
        }
    }
}

/// Standard Hugging Face environment settings (`HF_HUB_CACHE`, `HF_HOME`, `HF_ENDPOINT`,
/// `HF_TOKEN`, `HF_TOKEN_PATH`, `HF_HUB_OFFLINE`, `HF_HUB_DOWNLOAD_TIMEOUT`,
/// `HF_HUB_ETAG_TIMEOUT`).
#[derive(Clone, PartialEq, Eq)]
pub struct HubSettings {
    /// Primary Hugging Face Hub cache directory (`HF_HUB_CACHE`, else `HF_HOME/hub`, else
    /// `XDG_CACHE_HOME/huggingface/hub`, else `$HOME/.cache/huggingface/hub`).
    pub cache: PathBuf,
    /// Additional read-only fallback cache directories consulted when looking up cached snapshots
    /// (for example `$HOME/.cache/huggingface/hub` when `XDG_CACHE_HOME` is redirected per-worker).
    pub fallback_caches: Vec<PathBuf>,
    pub endpoint: Option<String>,
    pub token: Option<String>,
    pub offline: bool,
    /// The connect timeout of every Hub request and the longest a response may go without
    /// delivering a byte (`HF_HUB_DOWNLOAD_TIMEOUT`, in seconds; 10 by default).
    pub timeout: Duration,
    /// The longest the Hub's listing of a revision may take as a whole (`HF_HUB_ETAG_TIMEOUT`, in
    /// seconds; 10 by default).
    pub listing_timeout: Duration,
    /// Retry policy for transient HTTP `429`/`5xx` and non-timeout connection errors.
    pub retry: RetryConfig,
}

impl fmt::Debug for HubSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HubSettings")
            .field("cache", &self.cache)
            .field("fallback_caches", &self.fallback_caches)
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "<redacted>"))
            .field("offline", &self.offline)
            .field("timeout", &self.timeout)
            .field("listing_timeout", &self.listing_timeout)
            .field("retry", &self.retry)
            .finish()
    }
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
    /// Token precedence follows Hugging Face clients: `HF_TOKEN`, else the file at
    /// `HF_TOKEN_PATH`, else `$HF_HOME/token` (where `$HF_HOME` defaults to
    /// `$XDG_CACHE_HOME/huggingface` or `$HOME/.cache/huggingface`).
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
        let token = variable("HF_TOKEN").or_else(|| {
            let token_path = variable("HF_TOKEN_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join("token"));
            let text = std::fs::read_to_string(token_path).ok()?;
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
        Ok(Self {
            cache,
            fallback_caches,
            endpoint: variable("HF_ENDPOINT"),
            token,
            offline,
            timeout: seconds("HF_HUB_DOWNLOAD_TIMEOUT", DEFAULT_TIMEOUT)?,
            listing_timeout: seconds("HF_HUB_ETAG_TIMEOUT", DEFAULT_LISTING_TIMEOUT)?,
            retry: RetryConfig::default(),
        })
    }
}

/// Hugging Face Hub client paired with its local cache directories.
pub struct Hub {
    client: reqwest::Client,
    endpoint: Url,
    token: Option<String>,
    cache: CacheDir,
    fallback_caches: Vec<CacheDir>,
    offline: bool,
    timeout: Duration,
    listing_timeout: Duration,
    retry: RetryConfig,
}

/// A snapshot directory with the commit it is of and the files of it that were resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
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

impl Listed {
    fn expected_digest(&self) -> &str {
        self.sha256.as_deref().unwrap_or(&self.blob)
    }

    fn digest_kind(&self) -> &'static str {
        if self.sha256.is_some() {
            "SHA-256"
        } else {
            "Git blob SHA-1"
        }
    }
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
        let cache = CacheDir::new(settings.cache);
        let fallback_caches = settings
            .fallback_caches
            .into_iter()
            .map(CacheDir::new)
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
            .user_agent(crate::USER_AGENT)
            .build()
            .map_err(|error| {
                Error::invalid(format!(
                    "the Hugging Face Hub client cannot be built: {}",
                    error.as_report()
                ))
            })?;
        Ok(Self {
            client,
            endpoint,
            token: settings.token,
            cache,
            fallback_caches,
            offline: settings.offline,
            timeout: settings.timeout,
            listing_timeout: settings.listing_timeout,
            retry: settings.retry,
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

    fn caches(&self) -> impl Iterator<Item = &CacheDir> {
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
            asset.within(asset.snapshot_root(&self.cache, &asset.revision))
        } else {
            asset.folder(&self.cache).join("refs").join(&asset.revision)
        };
        Err(Error::NotCached {
            asset: asset.to_string(),
            path: expected,
        })
    }

    /// Resolves `asset` to a complete local [`Snapshot`] holding every file of the asset's scope,
    /// fetching what the cache lacks.
    ///
    /// A snapshot recorded complete is returned without contacting the Hub. Otherwise the Hub's
    /// listing of the revision is read; a cache already holding every listed file with matching
    /// size and cryptographic digest is returned (and, in the primary cache, recorded complete),
    /// and else the missing files are fetched into the primary cache, each checked against its
    /// listed size and digest before it enters the snapshot. The revision's `refs` entry and the
    /// scope's complete record are written only once the whole scope is present.
    ///
    /// # Errors
    ///
    /// [`Error::NotCached`] when offline without a cached snapshot; [`Error::Remote`] when the Hub
    /// fails, a request times out, the listing names an unsafe path or a non-commit, or a fetched
    /// file differs from its listing; [`Error::Io`] when the cache cannot be written.
    pub async fn snapshot(&self, asset: &HubAsset) -> Result<Snapshot> {
        let progress = Progress::new();
        self.snapshot_with_progress(asset, &progress).await
    }

    /// Like [`Self::snapshot`], reporting monotonic byte/stage progress into `progress` so
    /// [`crate::protocol::Service`] emits heartbeats only while the transfer advances.
    pub(crate) async fn snapshot_with_progress(
        &self,
        asset: &HubAsset,
        progress: &Progress,
    ) -> Result<Snapshot> {
        if self.offline {
            return self.cached_snapshot(asset);
        }
        for cache in self.caches() {
            if let Cached::Complete(snapshot) = lookup(cache, asset)? {
                return Ok(snapshot);
            }
        }

        let (commit, scope) = self.listing(asset, progress).await?;
        let files = relative(asset, &scope);

        // A cache that already holds every listed file at its listed size AND verified digest
        // holds the snapshot (preventing unverified third-party/corrupt files from being promoted
        // to `complete: true`).
        for (index, cache) in self.caches().enumerate() {
            let root = asset.snapshot_root(cache, &commit);
            if scope
                .iter()
                .all(|file| sized(&root.join(&file.path), file.size))
            {
                let mut all_valid = true;
                for file in &scope {
                    if !verify_file_digest(root.join(&file.path), file.clone(), progress.clone())
                        .await?
                    {
                        all_valid = false;
                        break;
                    }
                }
                if all_valid {
                    if index == 0 {
                        self.finish(asset, &commit, scope)?;
                    }
                    return Ok(Snapshot {
                        directory: asset.within(root),
                        commit,
                        files,
                    });
                }
            }
        }

        // Record the scope as incomplete before modifying any file so an interrupted fetch is
        // never read as another client's complete snapshot.
        let record_path = asset.record_path(&self.cache, &commit);
        write_atomically(
            &record_path,
            &record_bytes(&Record {
                complete: false,
                files: scope.clone(),
            })?,
        )?;
        for file in &scope {
            self.place(asset, &commit, file, progress).await?;
        }
        self.finish(asset, &commit, scope)?;
        Ok(Snapshot {
            directory: asset.within(asset.snapshot_root(&self.cache, &commit)),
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
    async fn listing(
        &self,
        asset: &HubAsset,
        progress: &Progress,
    ) -> Result<(String, Vec<Listed>)> {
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
            .send_with_retry(|| {
                self.authorized(self.client.get(url.clone()))
                    .timeout(self.listing_timeout)
            })
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|error| remote(format!("listing the revision: {}", error.as_report())))?;
        let body = response.bytes().await.map_err(|error| {
            remote(format!(
                "reading the revision's listing: {}",
                error.as_report()
            ))
        })?;
        progress.advance(body.len() as u64);
        let listing: Listing = serde_json::from_slice(&body)
            .map_err(|error| remote(format!("the revision's listing does not parse: {error}")))?;

        if !is_commit(&listing.sha) {
            return Err(remote(format!(
                "the Hub names {:?} as the revision's commit, which is not a commit id",
                listing.sha
            )));
        }
        if is_commit(&asset.revision) && listing.sha != asset.revision {
            return Err(remote(format!(
                "the Hub answered commit {:?} for pinned commit {:?}",
                listing.sha, asset.revision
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
    /// blob, which is fetched first when the cache does not hold a verified copy of it.
    async fn place(
        &self,
        asset: &HubAsset,
        commit: &str,
        file: &Listed,
        progress: &Progress,
    ) -> Result<()> {
        let pointer = asset.snapshot_root(&self.cache, commit).join(&file.path);
        if sized(&pointer, file.size)
            && verify_file_digest(pointer.clone(), file.clone(), progress.clone()).await?
        {
            return Ok(());
        }
        let blobs = asset.folder(&self.cache).join("blobs");
        let blob = blobs.join(&file.blob);
        let blob_valid = sized(&blob, file.size)
            && verify_file_digest(blob.clone(), file.clone(), progress.clone()).await?;
        if !blob_valid {
            self.download(asset, commit, file, &blobs, progress).await?;
        }
        link(&pointer, file)
    }

    /// Downloads `file` into `blobs/<blob>`, resuming the partial `<blob>.incomplete` a previous
    /// attempt left, and renames it into place only once its size and digest match the listing. A
    /// lock file serializes the download among processes sharing the cache. All blocking disk I/O
    /// and hashing runs on Tokio's blocking pool so the single-threaded reactor continues serving
    /// heartbeats without stalls.
    async fn download(
        &self,
        asset: &HubAsset,
        commit: &str,
        file: &Listed,
        blobs: &Path,
        progress: &Progress,
    ) -> Result<()> {
        let remote = |message: String| Error::Remote {
            model: asset.at_commit(commit),
            message: format!("downloading {}: {message}", file.path),
        };
        let io = |path: &Path| {
            let path = path.to_path_buf();
            move |source| Error::Io { path, source }
        };
        let blobs_dir = blobs.to_path_buf();
        tokio::task::spawn_blocking(move || std::fs::create_dir_all(&blobs_dir))
            .await
            .map_err(|error| remote(format!("creating blobs directory: {error}")))?
            .map_err(io(blobs))?;
        let blob = blobs.join(&file.blob);
        let partial = blobs.join(format!("{}.incomplete", file.blob));
        let locks = asset.folder(&self.cache).join(".locks");
        let _lock = lock_blob(
            locks.join(format!("{}.lock", file.blob)),
            partial.clone(),
            progress.clone(),
        )
        .await
        .map_err(remote)?;
        // Another process may have finished the blob while this one waited for its lock.
        if sized(&blob, file.size)
            && verify_file_digest(blob.clone(), file.clone(), progress.clone()).await?
        {
            return Ok(());
        }

        // Open `partial`, handle oversized or already-complete partial files without blocking the
        // async runtime, and compute the prefix hash when resuming.
        let file_meta = file.clone();
        let partial_path = partial.clone();
        let blob_path = blob.clone();
        let prep_progress = progress.clone();
        let prepared = tokio::task::spawn_blocking(move || -> std::io::Result<PreparedPartial> {
            let mut target = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(&partial_path)?;
            let mut have = target.metadata()?.len();
            if have > file_meta.size {
                target.set_len(0)?;
                have = 0;
            }
            let mut hasher = FileHasher::for_file(&file_meta);
            if have > 0 {
                hash_prefix(&mut target, have, &mut hasher, &prep_progress)?;
            }
            // If a previous crash happened after writing the last byte but before `rename`,
            // `have == file.size`: verify and promote directly instead of sending an invalid
            // `Range: bytes=<size>-` (HTTP 416).
            if have == file_meta.size && file_meta.size > 0 {
                let digest = hasher.finalize_hex();
                if digest == file_meta.expected_digest() {
                    target.sync_all()?;
                    drop(target);
                    std::fs::rename(&partial_path, &blob_path)?;
                    return Ok(PreparedPartial::Promoted);
                }
                // Corrupt full-size partial file: discard and re-download from byte 0.
                target.set_len(0)?;
                target.seek(SeekFrom::Start(0))?;
                return Ok(PreparedPartial::Resume {
                    target,
                    have: 0,
                    hasher: FileHasher::for_file(&file_meta),
                });
            }
            target.seek(SeekFrom::Start(have))?;
            Ok(PreparedPartial::Resume {
                target,
                have,
                hasher,
            })
        })
        .await
        .map_err(|error| remote(format!("preparing partial file: {error}")))?
        .map_err(io(&partial))?;

        let (mut target, mut have, mut hasher) = match prepared {
            PreparedPartial::Promoted => return Ok(()),
            PreparedPartial::Resume {
                target,
                have,
                hasher,
            } => (target, have, hasher),
        };

        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .map_err(|()| remote("the endpoint cannot hold a path".to_owned()))?
            .pop_if_empty()
            .extend(asset.repository.split('/'))
            .extend(["resolve", commit])
            .extend(file.path.split('/'));

        let mut response = self
            .send_with_retry(|| {
                let request = self.authorized(self.client.get(url.clone()));
                if have > 0 {
                    request.header(RANGE, format!("bytes={have}-"))
                } else {
                    request
                }
            })
            .await
            .map_err(|error| remote(error.as_report().to_string()))?;

        // Defensive recovery if a server still answers 416 Range Not Satisfiable: truncate and
        // retry once from byte 0 without `Range`.
        if response.status() == StatusCode::RANGE_NOT_SATISFIABLE && have > 0 {
            target = tokio::task::spawn_blocking(move || -> std::io::Result<std::fs::File> {
                target.set_len(0)?;
                target.seek(SeekFrom::Start(0))?;
                Ok(target)
            })
            .await
            .map_err(|error| remote(format!("truncating partial file: {error}")))?
            .map_err(io(&partial))?;
            have = 0;
            hasher = FileHasher::for_file(file);
            response = self
                .send_with_retry(|| self.authorized(self.client.get(url.clone())))
                .await
                .map_err(|error| remote(error.as_report().to_string()))?;
        }

        let mut response = response
            .error_for_status()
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
                    target =
                        tokio::task::spawn_blocking(move || -> std::io::Result<std::fs::File> {
                            target.set_len(0)?;
                            target.seek(SeekFrom::Start(0))?;
                            Ok(target)
                        })
                        .await
                        .map_err(|error| remote(format!("resetting partial file: {error}")))?
                        .map_err(io(&partial))?;
                    have = 0;
                    hasher = FileHasher::for_file(file);
                }
            }
            other => return Err(remote(format!("the Hub answered {other}"))),
        }

        let mut pending = Vec::with_capacity(WRITE_FLUSH_BYTES);
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    let after = have.saturating_add(chunk.len() as u64);
                    if after > file.size {
                        return Err(remote(format!(
                            "the Hub sent more than the listed {} bytes",
                            file.size
                        )));
                    }
                    pending.extend_from_slice(&chunk);
                    have = after;
                    progress.advance(chunk.len() as u64);
                    if pending.len() >= WRITE_FLUSH_BYTES {
                        let batch =
                            std::mem::replace(&mut pending, Vec::with_capacity(WRITE_FLUSH_BYTES));
                        (target, hasher) = flush_batch(target, hasher, batch)
                            .await
                            .map_err(|error| remote(format!("writing partial file: {error}")))?
                            .map_err(io(&partial))?;
                    }
                }
                Ok(None) => break,
                Err(error) => {
                    // Persist any already-received bytes before returning the transport error so
                    // the next attempt resumes from where the stream actually ended.
                    if !pending.is_empty() {
                        let _ = flush_batch(target, hasher, pending).await;
                    }
                    return Err(remote(error.as_report().to_string()));
                }
            }
        }
        if !pending.is_empty() {
            (target, hasher) = flush_batch(target, hasher, pending)
                .await
                .map_err(|error| remote(format!("writing partial file: {error}")))?
                .map_err(io(&partial))?;
        }
        if have != file.size {
            return Err(remote(format!(
                "the transfer ended after {have} of the listed {} bytes",
                file.size
            )));
        }

        let expected = file.expected_digest().to_owned();
        let digest_kind = file.digest_kind();
        let partial_path = partial.clone();
        let blob_path = blob.clone();
        let mismatch = tokio::task::spawn_blocking(move || -> std::io::Result<Option<String>> {
            let digest = hasher.finalize_hex();
            if digest != expected {
                // The bytes are wrong as a whole, so nothing of them is resumed.
                drop(target);
                let _ = std::fs::remove_file(&partial_path);
                return Ok(Some(digest));
            }
            target.sync_all()?;
            drop(target);
            std::fs::rename(&partial_path, &blob_path)?;
            Ok(None)
        })
        .await
        .map_err(|error| remote(format!("finalizing blob: {error}")))?
        .map_err(io(&blob))?;

        if let Some(digest) = mismatch {
            return Err(remote(format!(
                "the content's {digest_kind} is {digest}, the listing states {}",
                file.expected_digest()
            )));
        }
        Ok(())
    }

    /// Executes an HTTP request with bounded jittered backoff on transient failures (`429`,
    /// `5xx`, or non-timeout connection errors) according to `self.retry`, honoring HTTP
    /// `Retry-After` when present. Timeouts fail immediately without multiplying the configured
    /// timeout budget.
    async fn send_with_retry(
        &self,
        mut build: impl FnMut() -> reqwest::RequestBuilder,
    ) -> std::result::Result<reqwest::Response, reqwest::Error> {
        let max_attempts = self.retry.attempts();
        let mut attempt = 0;
        loop {
            attempt += 1;
            match build().send().await {
                Ok(response) => {
                    let status = response.status();
                    let retryable =
                        status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
                    if retryable && attempt < max_attempts {
                        let delay = retry_after(&response, self.timeout)
                            .unwrap_or_else(|| jittered_backoff(attempt, self.retry.base_delay));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Ok(response);
                }
                Err(error) => {
                    let retryable =
                        !error.is_timeout() && (error.is_connect() || error.is_request());
                    if retryable && attempt < max_attempts {
                        tokio::time::sleep(jittered_backoff(attempt, self.retry.base_delay)).await;
                        continue;
                    }
                    return Err(error);
                }
            }
        }
    }

    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) => request.header(AUTHORIZATION, format!("Bearer {token}")),
            None => request,
        }
    }
}

enum PreparedPartial {
    Promoted,
    Resume {
        target: std::fs::File,
        have: u64,
        hasher: FileHasher,
    },
}

/// Writes `batch` to `target` and updates `hasher` on Tokio's blocking pool.
async fn flush_batch(
    mut target: std::fs::File,
    mut hasher: FileHasher,
    batch: Vec<u8>,
) -> std::result::Result<std::io::Result<(std::fs::File, FileHasher)>, tokio::task::JoinError> {
    tokio::task::spawn_blocking(move || {
        target.write_all(&batch)?;
        hasher.update(&batch);
        Ok((target, hasher))
    })
    .await
}

/// Parses a delay-seconds `Retry-After` header (RFC 9110 §10.2.3), clamped to `max_wait`.
fn retry_after(response: &reqwest::Response, max_wait: Duration) -> Option<Duration> {
    let raw = response.headers().get(RETRY_AFTER)?.to_str().ok()?.trim();
    let seconds: u64 = raw.parse().ok()?;
    Some(Duration::from_secs(seconds).min(max_wait))
}

/// Computes exponential backoff with sub-millisecond wall-clock jitter to avoid synchronized retry
/// herds across concurrent workers.
fn jittered_backoff(attempt: usize, base_delay: Duration) -> Duration {
    if base_delay.is_zero() {
        return Duration::ZERO;
    }
    let shift = u32::try_from(attempt.saturating_sub(1)).unwrap_or(0).min(8);
    let base = base_delay.saturating_mul(1u32 << shift);
    let base_ns = u64::try_from(base.as_nanos()).unwrap_or(u64::MAX).max(1);
    let salt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos() as u64)
        ^ u64::from(std::process::id()).wrapping_mul(0x9e37_79b9);
    base + Duration::from_nanos(salt % base_ns)
}

/// Verifies that `path` exists as a regular file of `file.size` bytes whose digest matches
/// `file.expected_digest()` (LFS SHA-256 or Git blob SHA-1), running on the blocking pool.
async fn verify_file_digest(path: PathBuf, file: Listed, progress: Progress) -> Result<bool> {
    let error_path = path.clone();
    tokio::task::spawn_blocking(move || -> std::io::Result<bool> {
        let mut opened = match std::fs::File::open(&path) {
            Ok(opened) => opened,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error),
        };
        let meta = opened.metadata()?;
        if !meta.is_file() || meta.len() != file.size {
            return Ok(false);
        }
        let mut hasher = FileHasher::for_file(&file);
        hash_prefix(&mut opened, file.size, &mut hasher, &progress)?;
        Ok(hasher.finalize_hex() == file.expected_digest())
    })
    .await
    .map_err(|error| Error::Io {
        path: error_path.clone(),
        source: std::io::Error::other(format!("verifying cached file: {error}")),
    })?
    .map_err(|source| Error::Io {
        path: error_path,
        source,
    })
}

/// What `cache` holds of `asset` at the commit its revision names.
fn lookup(cache: &CacheDir, asset: &HubAsset) -> Result<Cached> {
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
    let root = asset.snapshot_root(cache, &commit);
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
/// (`snapshots/<commit>/<path>` to `blobs/<blob>`), atomically replacing any existing link via a
/// sibling temporary symlink + `rename(2)`.
fn link(pointer: &Path, file: &Listed) -> Result<()> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| Error::Io { path, source }
    };
    let parent = pointer
        .parent()
        .ok_or_else(|| Error::invalid(format!("{} has no directory", pointer.display())))?;
    let name = pointer
        .file_name()
        .ok_or_else(|| Error::invalid(format!("{} names no file", pointer.display())))?;
    std::fs::create_dir_all(parent).map_err(io(parent))?;

    // From `snapshots/<commit>/<dirs...>` up to the repository folder: one step per segment of
    // the file's path (its directories and the commit's), plus `snapshots`.
    let depth = file.path.split('/').count() + 1;
    let target = format!("{}blobs/{}", "../".repeat(depth), file.blob);

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut temp_name = name.to_os_string();
    temp_name.push(format!(".{}.{seq}.link.tmp", std::process::id()));
    let temp = parent.join(temp_name);
    std::os::unix::fs::symlink(&target, &temp).map_err(io(&temp))?;
    if let Err(source) = std::fs::rename(&temp, pointer) {
        let _ = std::fs::remove_file(&temp);
        return Err(Error::Io {
            path: pointer.to_path_buf(),
            source,
        });
    }
    Ok(())
}

/// Takes the `flock(2)` serializing `partial`'s download among processes.
///
/// Uncontended locks succeed immediately via non-blocking `try_lock`. When contended, a dedicated
/// OS thread waits in kernel `flock(2)` (waking immediately when the peer releases or exits, with
/// zero polling sleep) and notifies the async task over a pipe so dropping/cancelling the future
/// never blocks Tokio runtime shutdown; if the future is cancelled before acquisition, the waiter
/// thread releases the lock immediately upon waking.
///
/// Lock files live under `<repo>/.locks/<blob>.lock` (keeping `blobs/` clean while preserving
/// `flock(2)` inode identity across contenders). While waiting on a live holder, advances
/// `progress` on [`service::download::HEARTBEAT`] ticks so the supervisor keeps the waiting helper
/// alive until the lock transfers.
async fn lock_blob(
    path: PathBuf,
    partial: PathBuf,
    progress: Progress,
) -> std::result::Result<std::fs::File, String> {
    let lock_path = path.clone();
    let (lock, acquired) = tokio::task::spawn_blocking(
        move || -> std::result::Result<(std::fs::File, bool), String> {
            if let Some(parent) = lock_path.parent() {
                std::fs::create_dir_all(parent).map_err(|error| {
                    format!("creating lock directory {}: {error}", parent.display())
                })?;
            }
            let lock = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&lock_path)
                .map_err(|error| format!("opening the lock {}: {error}", lock_path.display()))?;
            match lock.try_lock() {
                Ok(()) => Ok((lock, true)),
                Err(std::fs::TryLockError::WouldBlock) => Ok((lock, false)),
                Err(std::fs::TryLockError::Error(error)) => {
                    Err(format!("locking {}: {error}", lock_path.display()))
                }
            }
        },
    )
    .await
    .map_err(|error| format!("locking {}: {error}", path.display()))??;
    if acquired {
        return Ok(lock);
    }

    struct CancelOnDrop {
        flag: Arc<AtomicBool>,
        disarmed: bool,
    }
    impl CancelOnDrop {
        fn disarm(&mut self) {
            self.disarmed = true;
        }
    }
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            if !self.disarmed {
                self.flag.store(true, Ordering::Release);
            }
        }
    }

    let (notify_read, mut notify_write) =
        std::io::pipe().map_err(|error| format!("creating lock wakeup pipe: {error}"))?;
    let notify_rx = tokio::net::unix::pipe::Receiver::from_owned_fd(notify_read.into())
        .map_err(|error| format!("registering lock wakeup pipe: {error}"))?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelOnDrop {
        flag: Arc::clone(&cancelled),
        disarmed: false,
    };
    let slot: Arc<Mutex<Option<std::result::Result<std::fs::File, String>>>> =
        Arc::new(Mutex::new(None));

    let waiter_slot = Arc::clone(&slot);
    let waiter_cancelled = Arc::clone(&cancelled);
    let waiter_path = path.clone();
    std::thread::Builder::new()
        .name("blob-lock".to_owned())
        .spawn(move || {
            let outcome = match lock.lock() {
                Ok(()) => {
                    if waiter_cancelled.load(Ordering::Acquire) {
                        drop(lock);
                        return;
                    }
                    Ok(lock)
                }
                Err(error) => Err(format!("locking {}: {error}", waiter_path.display())),
            };
            *service::lock(&waiter_slot) = Some(outcome);
            let _ = notify_write.write_all(&[1]);
        })
        .map_err(|error| format!("spawning lock waiter thread: {error}"))?;

    let read_len = |partial: PathBuf| async move {
        tokio::task::spawn_blocking(move || std::fs::metadata(&partial).ok().map(|m| m.len()))
            .await
            .ok()
            .flatten()
    };

    let mut seen_len = read_len(partial.clone()).await;
    let start = tokio::time::Instant::now() + service::download::HEARTBEAT;
    let mut watch = tokio::time::interval_at(start, service::download::HEARTBEAT);
    loop {
        tokio::select! {
            ready = notify_rx.readable() => {
                ready.map_err(|error| format!("waiting for {}: {error}", path.display()))?;
                if let Some(outcome) = service::lock(&slot).take() {
                    cancel_guard.disarm();
                    return outcome;
                }
                return Err(format!("lock waiter exited without acquiring {}", path.display()));
            }
            _ = watch.tick() => {
                let now_len = read_len(partial.clone()).await;
                let delta = match (now_len, seen_len) {
                    (Some(now), Some(prev)) => now.saturating_sub(prev),
                    (Some(now), None) => now,
                    (None, _) => 1,
                };
                progress.advance(delta);
                seen_len = now_len;
            }
        }
    }
}

/// Incremental digest state for either an LFS file (SHA-256) or a Git blob (`sha1("blob <n>\0" + data)`).
enum FileHasher {
    Sha256(Sha256),
    GitBlobSha1(Sha1),
}

impl FileHasher {
    fn for_file(file: &Listed) -> Self {
        if file.sha256.is_some() {
            Self::Sha256(Sha256::new())
        } else {
            Self::GitBlobSha1(Sha1::git_blob(file.size))
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        match self {
            Self::Sha256(hasher) => hasher.update(bytes),
            Self::GitBlobSha1(hasher) => hasher.update(bytes),
        }
    }

    fn finalize_hex(self) -> String {
        match self {
            Self::Sha256(hasher) => hex(&hasher.finalize()),
            Self::GitBlobSha1(hasher) => hex(&hasher.finalize()),
        }
    }
}

/// Minimal RFC 3174 SHA-1 implementation used strictly for Git blob integrity checks against
/// Hugging Face Hub `blobId` digests (non-LFS files).
#[derive(Clone)]
struct Sha1 {
    state: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha1 {
    fn new() -> Self {
        Self {
            state: [
                0x6745_2301,
                0xefcd_ab89,
                0x98ba_dcfe,
                0x1032_5476,
                0xc3d2_e1f0,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    /// Initializes a SHA-1 hasher pre-seeded with the Git blob header `"blob <size>\0"`.
    fn git_blob(size: u64) -> Self {
        let mut hasher = Self::new();
        hasher.update(format!("blob {size}\0").as_bytes());
        hasher
    }

    fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(input.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(input.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while input.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[..64]);
            self.compress(&block);
            input = &input[64..];
        }
        if !input.is_empty() {
            self.buf[..input.len()].copy_from_slice(input);
            self.buf_len = input.len();
        }
    }

    fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 20];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = self.state;
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
    }
}

/// Feeds the first `length` bytes of `file` to `hasher`, advancing `progress` per read chunk.
fn hash_prefix(
    file: &mut std::fs::File,
    length: u64,
    hasher: &mut FileHasher,
    progress: &Progress,
) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    let mut prefix = file.take(length);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = prefix.read(&mut buffer)?;
        if read == 0 {
            return Ok(());
        }
        hasher.update(&buffer[..read]);
        progress.advance(read as u64);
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
/// a unique synced temporary file beside it, renamed over it, followed by parent directory sync.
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
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut temporary = name.to_os_string();
    temporary.push(format!(".{}.{seq}.tmp", std::process::id()));
    let temporary = parent.join(temporary);
    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(source) = write_res {
        let _ = std::fs::remove_file(&temporary);
        return Err(Error::Io {
            path: temporary,
            source,
        });
    }
    if let Err(source) = std::fs::rename(&temporary, path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(Error::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    // Best-effort parent directory fsync so the rename entry survives power loss; ignore filesystems
    // that disallow syncing directory descriptors.
    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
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

        // Token resolution follows HF_TOKEN -> HF_TOKEN_PATH -> $HF_HOME/token, even when
        // HF_HUB_CACHE points outside HF_HOME, and Debug output never leaks the secret.
        let dir = tempfile::tempdir().unwrap();
        let hf_home = dir.path().join("hf_home");
        let hub_cache = dir.path().join("other_root/hub");
        let custom_token_file = dir.path().join("custom_token");
        std::fs::create_dir_all(&hf_home).unwrap();
        std::fs::create_dir_all(dir.path().join("other_root")).unwrap();
        std::fs::write(hf_home.join("token"), "  hf_from_home\n").unwrap();
        std::fs::write(dir.path().join("other_root/token"), "wrong_parent_token").unwrap();
        std::fs::write(&custom_token_file, "hf_from_path\n").unwrap();

        let from_home = settings(&[
            ("HF_HOME", hf_home.to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.to_str().unwrap()),
        ]);
        assert_eq!(from_home.token.as_deref(), Some("hf_from_home"));

        let from_path = settings(&[
            ("HF_HOME", hf_home.to_str().unwrap()),
            ("HF_TOKEN_PATH", custom_token_file.to_str().unwrap()),
        ]);
        assert_eq!(from_path.token.as_deref(), Some("hf_from_path"));

        let from_env = settings(&[
            ("HF_HOME", hf_home.to_str().unwrap()),
            ("HF_TOKEN_PATH", custom_token_file.to_str().unwrap()),
            ("HF_TOKEN", "hf_direct_secret"),
        ]);
        assert_eq!(from_env.token.as_deref(), Some("hf_direct_secret"));
        let debug = format!("{from_env:?}");
        assert!(
            !debug.contains("hf_direct_secret") && debug.contains("<redacted>"),
            "Debug must redact token: {debug}"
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
            "../model",
            "./model",
            "org/..",
            "org/.",
        ] {
            assert!(HubAsset::parse(refused).is_err(), "{refused}");
        }
        for refused in ["/srv/checkpoint", "./base", "org/base", "hf://org/base"] {
            assert!(HubAsset::parse_pin(refused).is_err(), "{refused}");
        }
    }

    #[tokio::test]
    async fn offline_snapshot_reads_complete_cached_snapshot() {
        let cache = tempfile::tempdir().unwrap();
        let sha = "bcf40ca6f457ed66f8badf13514943e390205fca";
        let snap = cache
            .path()
            .join("models--org--model")
            .join("snapshots")
            .join(sha);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("config.json"), b"{}").unwrap();
        std::fs::write(snap.join("extra.txt"), b"x").unwrap();

        let hub = Hub::new(HubSettings {
            cache: cache.path().to_path_buf(),
            fallback_caches: Vec::new(),
            endpoint: None,
            token: None,
            offline: true,
            timeout: DEFAULT_TIMEOUT,
            listing_timeout: DEFAULT_LISTING_TIMEOUT,
            retry: RetryConfig::none(),
        })
        .unwrap();
        let asset = HubAsset::parse(&format!("org/model@{sha}")).unwrap();

        let found = hub.snapshot(&asset).await.unwrap();
        assert_eq!(found.directory(), snap);
    }

    #[tokio::test]
    async fn lock_blob_transfers_immediately_when_holder_releases_flock() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("blob.lock");
        let partial_path = dir.path().join("blob.incomplete");
        std::fs::write(&partial_path, b"part").unwrap();

        let holder = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .unwrap();
        holder.lock().unwrap();

        let progress = Progress::new();
        let waiter = tokio::spawn(lock_blob(
            lock_path.clone(),
            partial_path.clone(),
            progress.clone(),
        ));

        // Release the OS file lock and verify the waiter acquires it promptly.
        drop(holder);
        let acquired = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("lock_blob did not wake after holder released flock")
            .expect("lock_blob task panicked")
            .expect("lock_blob failed");
        drop(acquired);
    }

    #[test]
    fn retry_config_attempts_and_backoff_are_well_formed() {
        assert_eq!(RetryConfig::none().attempts(), 1);
        assert_eq!(
            RetryConfig {
                max_attempts: 0,
                base_delay: Duration::ZERO,
            }
            .attempts(),
            1
        );
        assert_eq!(jittered_backoff(1, Duration::ZERO), Duration::ZERO);
        let d = jittered_backoff(2, Duration::from_millis(50));
        assert!(d >= Duration::from_millis(100) && d < Duration::from_millis(200));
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
            retry: RetryConfig::default(),
        })
        .unwrap();
        let asset = HubAsset::parse(&format!("FastVideo/FastH3@{sha}/vsa-datafree")).unwrap();
        let found = hub.cached_snapshot(&asset).unwrap();
        assert_eq!(found.directory(), snapshot_dir);
    }

    /// Cancelling a `lock_blob` wait while another descriptor holds the flock drops promptly and
    /// does not hang Tokio runtime shutdown.
    #[test]
    fn cancelling_contended_lock_blob_does_not_block_runtime_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join(".locks/blob.lock");
        let partial_path = dir.path().join("blobs/blob.incomplete");
        std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();

        let holder = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .unwrap();
        holder.lock().unwrap();

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let started = std::time::Instant::now();
        let timed_out = runtime.block_on(async {
            tokio::time::timeout(
                Duration::from_millis(50),
                lock_blob(lock_path.clone(), partial_path, Progress::new()),
            )
            .await
            .is_err()
        });
        assert!(timed_out);
        // Dropping the runtime while `holder` STILL holds the flock must not hang.
        drop(runtime);
        assert!(started.elapsed() < Duration::from_secs(2));
        drop(holder);
    }
}
