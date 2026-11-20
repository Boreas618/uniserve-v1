//! Pluggable checkpoint source abstraction and default resolver.
//!
//! Checkpoint locators may refer to local directories (`/path/to/model`, `file:///path`),
//! Hugging Face Hub repositories (`org/model[@rev][/subfolder]`, `hf://org/model@rev`), or
//! external object stores (such as `s3://` or `oss://`) implemented via [`CheckpointSource`] and
//! registered into [`CheckpointResolver`].

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::hub::{Hub, HubAsset, HubSettings};

/// A resolved local checkpoint directory and its optional relative file listing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedCheckpoint {
    /// Local directory containing the checkpoint files.
    pub directory: PathBuf,
    /// Checkpoint-relative files reported by the source (empty for local or cache-only lookups).
    pub files: Vec<String>,
}

/// Pluggable backend for resolving checkpoint locators into local directories.
///
/// Built-in implementations cover local filesystem directories ([`LocalSource`]) and Hugging Face
/// Hub snapshots ([`HubSource`]). Additional sources (for example S3 or OSS) implement this trait
/// and register with [`CheckpointResolver::with_source`].
#[async_trait]
pub trait CheckpointSource: Send + Sync {
    /// Short identifier for this source (for example `"local"`, `"hf"`, `"s3"`, `"oss"`).
    fn name(&self) -> &'static str;

    /// Returns whether this source recognizes `locator`.
    fn matches(&self, locator: &str) -> bool;

    /// Resolves `locator` from local storage or cache only, performing no network I/O.
    ///
    /// Returns `Ok(None)` when the checkpoint is not present locally.
    fn resolve_cached(&self, locator: &str) -> Result<Option<ResolvedCheckpoint>>;

    /// Resolves `locator` to a local directory, fetching `files` (or every file when `None`) if
    /// not already present locally.
    async fn resolve(&self, locator: &str, files: Option<&[String]>) -> Result<ResolvedCheckpoint>;
}

/// Checkpoint source for local filesystem directories (`file://...` or existing paths).
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalSource;

impl LocalSource {
    fn extract_path(locator: &str) -> Option<&Path> {
        if let Some(rest) = locator.strip_prefix("file://") {
            return Some(Path::new(rest));
        }
        let path = Path::new(locator);
        if path.is_dir()
            || locator.starts_with('/')
            || locator.starts_with("./")
            || locator.starts_with("../")
            || locator == "."
            || locator == ".."
        {
            return Some(path);
        }
        None
    }
}

#[async_trait]
impl CheckpointSource for LocalSource {
    fn name(&self) -> &'static str {
        "local"
    }

    fn matches(&self, locator: &str) -> bool {
        Self::extract_path(locator).is_some()
    }

    fn resolve_cached(&self, locator: &str) -> Result<Option<ResolvedCheckpoint>> {
        let Some(path) = Self::extract_path(locator) else {
            return Ok(None);
        };
        if path.is_dir() {
            Ok(Some(ResolvedCheckpoint {
                directory: path.to_path_buf(),
                files: Vec::new(),
            }))
        } else {
            Ok(None)
        }
    }

    async fn resolve(
        &self,
        locator: &str,
        _files: Option<&[String]>,
    ) -> Result<ResolvedCheckpoint> {
        let path = Self::extract_path(locator)
            .ok_or_else(|| Error::invalid(format!("`{locator}` is not a local checkpoint path")))?;
        if !path.is_dir() {
            return Err(Error::invalid(format!(
                "checkpoint directory {} does not exist",
                path.display()
            )));
        }
        Ok(ResolvedCheckpoint {
            directory: path.to_path_buf(),
            files: Vec::new(),
        })
    }
}

/// Checkpoint source backed by the Hugging Face Hub (`hf://...` or `<owner>/<name>[@rev][/dir]`).
#[derive(Clone, Debug, Default)]
pub struct HubSource {
    settings: Option<HubSettings>,
}

impl HubSource {
    /// Creates a Hub source that reads `HF_*` environment variables on each resolution.
    pub fn from_env() -> Self {
        Self { settings: None }
    }

    /// Creates a Hub source bound to explicit [`HubSettings`].
    pub fn with_settings(settings: HubSettings) -> Self {
        Self {
            settings: Some(settings),
        }
    }

    fn hub(&self) -> Result<Hub> {
        match &self.settings {
            Some(settings) => Hub::new(settings.clone()),
            None => Hub::from_env(),
        }
    }
}

#[async_trait]
impl CheckpointSource for HubSource {
    fn name(&self) -> &'static str {
        "hf"
    }

    fn matches(&self, locator: &str) -> bool {
        if let Some(rest) = locator.strip_prefix("hf://") {
            return HubAsset::parse(rest).is_ok();
        }
        if uri_scheme(locator).is_some() {
            return false;
        }
        !Path::new(locator).is_dir() && HubAsset::parse(locator).is_ok()
    }

    fn resolve_cached(&self, locator: &str) -> Result<Option<ResolvedCheckpoint>> {
        let asset = HubAsset::parse_locator(locator)?;
        let hub = self.hub()?;
        Ok(hub
            .try_cached_snapshot(&asset)?
            .map(|snapshot| ResolvedCheckpoint {
                directory: snapshot.directory().to_path_buf(),
                files: Vec::new(),
            }))
    }

    async fn resolve(&self, locator: &str, files: Option<&[String]>) -> Result<ResolvedCheckpoint> {
        let asset = HubAsset::parse_locator(locator)?;
        let hub = self.hub()?;

        // Prefer an already-cached local snapshot before touching the network, matching offline
        // and air-gapped deployment behavior when all requested files are present on disk.
        if let Some(cached) = hub.try_cached_snapshot(&asset)? {
            let complete = match files {
                Some(selected) => selected
                    .iter()
                    .all(|file| cached.directory().join(file).is_file()),
                None => true,
            };
            if complete {
                return Ok(ResolvedCheckpoint {
                    directory: cached.directory().to_path_buf(),
                    files: Vec::new(),
                });
            }
        }

        let snapshot = hub.snapshot(&asset).await?;
        match files {
            Some(selected) => {
                snapshot
                    .fetch(|file| selected.iter().any(|name| name == file))
                    .await?;
            }
            None => {
                snapshot.fetch(|_| true).await?;
            }
        }
        Ok(ResolvedCheckpoint {
            directory: snapshot.directory().to_path_buf(),
            files: snapshot.files().to_vec(),
        })
    }
}

/// Ordered chain of [`CheckpointSource`] implementations.
pub struct CheckpointResolver {
    sources: Vec<Box<dyn CheckpointSource>>,
}

impl Default for CheckpointResolver {
    fn default() -> Self {
        Self::default_sources()
    }
}

impl CheckpointResolver {
    /// Creates a resolver with the explicit ordered list of `sources`.
    pub fn new(sources: Vec<Box<dyn CheckpointSource>>) -> Self {
        Self { sources }
    }

    /// Creates the default resolver: [`LocalSource`] followed by [`HubSource::from_env`].
    pub fn default_sources() -> Self {
        Self {
            sources: vec![Box::new(LocalSource), Box::new(HubSource::from_env())],
        }
    }

    /// Registers an additional [`CheckpointSource`] (such as S3 or OSS).
    #[must_use]
    pub fn with_source(mut self, source: impl CheckpointSource + 'static) -> Self {
        self.sources.push(Box::new(source));
        self
    }

    /// Resolves `locator` from local storage or cache only, without network I/O.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedSource`] when `locator` names a URI scheme with no registered
    /// source, or the matching source's error.
    pub fn resolve_cached(&self, locator: &str) -> Result<Option<ResolvedCheckpoint>> {
        if let Some(source) = self.sources.iter().find(|source| source.matches(locator)) {
            return source.resolve_cached(locator);
        }
        if let Some(scheme) = uri_scheme(locator) {
            return Err(Error::UnsupportedSource {
                scheme: scheme.to_owned(),
                locator: locator.to_owned(),
            });
        }
        Ok(None)
    }

    /// Resolves `locator` through the first matching [`CheckpointSource`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedSource`] for unregistered URI schemes, [`Error::Invalid`] when
    /// no source matches `locator`, or the matching source's error.
    pub async fn resolve(
        &self,
        locator: &str,
        files: Option<&[String]>,
    ) -> Result<ResolvedCheckpoint> {
        if let Some(source) = self.sources.iter().find(|source| source.matches(locator)) {
            return source.resolve(locator, files).await;
        }
        if let Some(scheme) = uri_scheme(locator) {
            return Err(Error::UnsupportedSource {
                scheme: scheme.to_owned(),
                locator: locator.to_owned(),
            });
        }
        Err(Error::invalid(format!(
            "checkpoint locator `{locator}` matched no registered source"
        )))
    }
}

/// Returns the URI scheme before `"://"` when `locator` is a valid URI.
pub fn uri_scheme(locator: &str) -> Option<&str> {
    let (scheme, _) = locator.split_once("://")?;
    let valid = !scheme.is_empty()
        && scheme
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'));
    valid.then_some(scheme)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StaticSchemeSource {
        scheme: &'static str,
        directory: PathBuf,
    }

    #[async_trait]
    impl CheckpointSource for StaticSchemeSource {
        fn name(&self) -> &'static str {
            self.scheme
        }

        fn matches(&self, locator: &str) -> bool {
            uri_scheme(locator) == Some(self.scheme)
        }

        fn resolve_cached(&self, _locator: &str) -> Result<Option<ResolvedCheckpoint>> {
            Ok(Some(ResolvedCheckpoint {
                directory: self.directory.clone(),
                files: vec!["config.json".to_owned()],
            }))
        }

        async fn resolve(
            &self,
            _locator: &str,
            _files: Option<&[String]>,
        ) -> Result<ResolvedCheckpoint> {
            Ok(ResolvedCheckpoint {
                directory: self.directory.clone(),
                files: vec!["config.json".to_owned()],
            })
        }
    }

    #[tokio::test]
    async fn resolver_handles_local_cached_hub_and_pluggable_s3_sources() {
        let local = tempfile::tempdir().unwrap();
        let hub_cache = tempfile::tempdir().unwrap();
        let s3_stage = tempfile::tempdir().unwrap();

        let commit = "1111111111111111111111111111111111111111";
        let repo_dir = hub_cache.path().join("models--Qwen--Qwen3-8B");
        let snapshot_dir = repo_dir.join("snapshots").join(commit);
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), format!("{commit}\n")).unwrap();

        let resolver = CheckpointResolver::new(vec![
            Box::new(LocalSource),
            Box::new(HubSource::with_settings(HubSettings {
                cache: hub_cache.path().to_path_buf(),
                fallback_caches: Vec::new(),
                endpoint: None,
                token: None,
                offline: true,
            })),
        ])
        .with_source(StaticSchemeSource {
            scheme: "s3",
            directory: s3_stage.path().to_path_buf(),
        });

        let resolved_local = resolver
            .resolve(&local.path().display().to_string(), None)
            .await
            .unwrap();
        assert_eq!(resolved_local.directory, local.path());

        let resolved_file_uri = resolver
            .resolve(&format!("file://{}", local.path().display()), None)
            .await
            .unwrap();
        assert_eq!(resolved_file_uri.directory, local.path());

        let resolved_hub = resolver.resolve("Qwen/Qwen3-8B", None).await.unwrap();
        assert_eq!(resolved_hub.directory, snapshot_dir);

        let resolved_hf_uri = resolver
            .resolve("hf://Qwen/Qwen3-8B@main", None)
            .await
            .unwrap();
        assert_eq!(resolved_hf_uri.directory, snapshot_dir);

        let resolved_s3 = resolver
            .resolve("s3://weights-bucket/qwen3", None)
            .await
            .unwrap();
        assert_eq!(resolved_s3.directory, s3_stage.path());

        let err = resolver
            .resolve("oss://weights-bucket/qwen3", None)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            Error::UnsupportedSource { ref scheme, .. } if scheme == "oss"
        ));
    }
}
