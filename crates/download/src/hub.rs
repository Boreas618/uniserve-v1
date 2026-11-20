//! Hugging Face Hub checkpoint resolution and snapshot fetching.

use std::fmt;
use std::path::{Path, PathBuf};

use hf_hub::api::tokio::{Api, ApiBuilder, ApiError};
use hf_hub::{Cache, Repo, RepoType};
use serde::{Deserialize, Serialize};
use thiserror_ext::AsReport as _;

use crate::error::{Error, Result};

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
    /// Returns [`Error::Invalid`] for malformed repository names, empty revisions, or unsafe
    /// subfolder components (`.`, `..`, empty).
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
        let folder = |folder: &str| {
            folder
                .split('/')
                .all(|part| !part.is_empty() && part != "." && part != "..")
        };
        if !named(owner)
            || !named(name)
            || revision.is_some_and(str::is_empty)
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

/// Standard Hugging Face environment settings (`HF_HUB_CACHE`, `HF_HOME`, `HF_ENDPOINT`,
/// `HF_TOKEN`, `HF_HUB_OFFLINE`).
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
    /// Returns [`Error::Invalid`] when `HF_HUB_OFFLINE` is neither boolean true nor false.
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
    api: Api,
    cache: Cache,
    fallback_caches: Vec<Cache>,
    offline: bool,
}

impl Hub {
    /// Constructs a Hub client from `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when the underlying `hf-hub` client cannot be built.
    pub fn new(settings: HubSettings) -> Result<Self> {
        let cache = Cache::new(settings.cache);
        let fallback_caches = settings
            .fallback_caches
            .into_iter()
            .map(Cache::new)
            .collect();
        let mut builder = ApiBuilder::from_cache(cache.clone()).with_progress(false);
        if let Some(endpoint) = settings.endpoint {
            builder = builder.with_endpoint(endpoint);
        }
        if let Some(token) = settings.token {
            builder = builder.with_token(Some(token));
        }
        let api = builder.build().map_err(|error| {
            Error::invalid(format!(
                "the Hugging Face Hub client cannot be built: {}",
                error.as_report()
            ))
        })?;
        Ok(Self {
            api,
            cache,
            fallback_caches,
            offline: settings.offline,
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

    /// Looks up a cached snapshot of `asset` across the primary and fallback cache directories
    /// without performing any network I/O.
    ///
    /// Returns `Ok(None)` when no cached snapshot is present.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading a cache reference file fails with an error other than
    /// `NotFound`.
    pub fn try_cached_snapshot(&self, asset: &HubAsset) -> Result<Option<Snapshot>> {
        for cache in std::iter::once(&self.cache).chain(self.fallback_caches.iter()) {
            if let Some(snapshot) = lookup_in_cache(cache, asset)? {
                return Ok(Some(snapshot));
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
            self.cache
                .path()
                .join(asset.repo().folder_name())
                .join("refs")
                .join(&asset.revision)
        };
        Err(Error::NotCached {
            asset: asset.to_string(),
            path: expected,
        })
    }

    /// Resolves `asset` to its local cache [`Snapshot`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Remote`] when the Hub listing fails and [`Error::NotCached`] when offline
    /// without a cached snapshot.
    pub async fn snapshot(&self, asset: &HubAsset) -> Result<Snapshot> {
        if self.offline {
            return self.cached_snapshot(asset);
        }

        let listing = self
            .api
            .repo(asset.repo())
            .info()
            .await
            .map_err(|error| Error::Remote {
                model: asset.to_string(),
                message: error.to_report_string(),
            })?;
        let commit = listing.sha;
        let pinned = asset.at(&commit);
        self.cache
            .repo(asset.repo())
            .create_ref(&commit)
            .map_err(|source| Error::Io {
                path: self.cache.path().clone(),
                source,
            })?;
        let folder = asset
            .subfolder
            .as_ref()
            .map(|subfolder| format!("{subfolder}/"));
        let files = listing
            .siblings
            .into_iter()
            .filter_map(|file| match &folder {
                Some(folder) => file
                    .rfilename
                    .strip_prefix(folder.as_str())
                    .map(str::to_owned),
                None => Some(file.rfilename),
            })
            .collect();
        Ok(Snapshot {
            directory: asset.within(self.cache.repo(pinned.clone()).pointer_path(&commit)),
            listed: Some(Listed {
                api: self.api.clone(),
                asset: asset.at_commit(&commit),
                repo: pinned,
                folder,
                files,
            }),
        })
    }
}

fn lookup_in_cache(cache: &Cache, asset: &HubAsset) -> Result<Option<Snapshot>> {
    let commit = if is_commit(&asset.revision) {
        asset.revision.clone()
    } else {
        let reference = cache
            .path()
            .join(asset.repo().folder_name())
            .join("refs")
            .join(&asset.revision);
        match std::fs::read_to_string(&reference) {
            Ok(commit) => commit.trim().to_owned(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => {
                return Err(Error::Io {
                    path: reference,
                    source,
                });
            }
        }
    };
    let directory = asset.within(cache.repo(asset.at(&commit)).pointer_path(&commit));
    if !directory.is_dir() {
        return Ok(None);
    }
    Ok(Some(Snapshot {
        directory,
        listed: None,
    }))
}

/// Resolved local snapshot directory with optional remote file listing.
pub struct Snapshot {
    directory: PathBuf,
    listed: Option<Listed>,
}

struct Listed {
    api: Api,
    asset: String,
    repo: Repo,
    folder: Option<String>,
    files: Vec<String>,
}

impl Snapshot {
    /// Local checkpoint directory read in place.
    pub fn local(directory: PathBuf) -> Self {
        Self {
            directory,
            listed: None,
        }
    }

    /// Directory holding the checkpoint snapshot.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Checkpoint-relative files listed in the snapshot (empty for local or offline snapshots).
    pub fn files(&self) -> &[String] {
        self.listed.as_ref().map_or(&[], |listed| &listed.files)
    }

    /// Downloads every listed file matching `read` that is not already present locally.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Remote`] when downloading a file fails.
    pub async fn fetch(&self, read: impl Fn(&str) -> bool) -> Result<()> {
        let Some(listed) = &self.listed else {
            return Ok(());
        };
        let downloads = listed.api.repo(listed.repo.clone());
        for file in listed.files.iter().filter(|file| read(file)) {
            if self.directory.join(file).is_file() {
                continue;
            }
            let path = match &listed.folder {
                Some(folder) => format!("{folder}{file}"),
                None => file.clone(),
            };
            downloads
                .download(&path)
                .await
                .map_err(|error: ApiError| Error::Remote {
                    model: listed.asset.clone(),
                    message: format!("downloading {file}: {}", error.as_report()),
                })?;
        }
        Ok(())
    }
}

fn is_commit(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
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
        ] {
            assert!(HubAsset::parse(refused).is_err(), "{refused}");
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
        })
        .unwrap();
        let asset = HubAsset::parse(&format!("FastVideo/FastH3@{sha}/vsa-datafree")).unwrap();
        let found = hub.cached_snapshot(&asset).unwrap();
        assert_eq!(found.directory(), snapshot_dir);
    }
}
