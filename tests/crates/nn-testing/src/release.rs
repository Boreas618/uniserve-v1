//! Released checkpoints by Hugging Face repository identifier, resolved from a local models
//! directory (`HLSE_MODELS_DIR`) or through the standard Hugging Face cache.
//!
//! The cache is the one every Hugging Face client shares, configured by the standard
//! environment: `HF_HUB_CACHE`, or `HF_HOME/hub`, or `~/.cache/huggingface/hub`; `HF_ENDPOINT`
//! for a mirror; `HF_TOKEN`, or the token file under `HF_HOME`, for a gated repository; and
//! `HF_HUB_OFFLINE` for a host that reads the cache alone. Online, files the cache lacks are
//! fetched into it first.
//!
//! A release that cannot be resolved fails the test, naming the repository: a test that reads a
//! release never passes without it.

use std::io::ErrorKind;
use std::path::PathBuf;

use hf_hub::api::sync::{ApiBuilder, ApiError};
use hf_hub::{Cache, Repo, RepoType};
use weights::{Checkpoint, Library, Source, Sources};

/// A released checkpoint identified by its Hugging Face model repository (`owner/name`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    /// The repository identifier, `owner/name`.
    pub repository: &'static str,
}

impl std::fmt::Display for Release {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.repository)
    }
}

impl Release {
    /// Constructs a release handle for `repository` (`owner/name`).
    pub const fn new(repository: &'static str) -> Self {
        Self { repository }
    }

    /// Resolves the release directory from `HLSE_MODELS_DIR` (if present locally) or from the
    /// standard Hugging Face cache, fetching missing files when online.
    ///
    /// # Panics
    ///
    /// Naming the repository when the checkpoint is absent locally and cannot be resolved from
    /// the cache or hub.
    pub fn snapshot(&self) -> PathBuf {
        self.resolve().directory
    }

    /// The release as a checkpoint [`Source`] keyed by its resolved directory or hub snapshot.
    pub fn source(&self) -> Source {
        let resolved = self.resolve();
        match resolved.revision {
            Some(revision) => Source::snapshot(self.repository, revision, resolved.directory),
            None => Source::Local(resolved.directory),
        }
    }

    /// The transformers checkpoint of the release, opened by the shard set it declares.
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint::shards(&self.source(), Library::Transformers)
            .unwrap_or_else(|error| panic!("{self}: {error}"))
    }

    /// The release as a deployment names it alone: its checkpoint, with no base release and no
    /// adapter.
    pub fn sources(&self) -> Sources {
        Sources {
            checkpoint: self.source(),
            base: None,
            adapter: None,
        }
    }

    fn resolve(&self) -> Resolved {
        if let Some(directory) = self.local_directory() {
            return Resolved {
                directory,
                revision: None,
            };
        }

        let cache = cache();
        assert!(
            !(std::fs::symlink_metadata(cache.path()).is_ok() && !cache.path().exists()),
            "{self}: Hugging Face cache path {} is a broken symlink; fix it or set \
             HLSE_MODELS_DIR / HF_HUB_CACHE",
            cache.path().display()
        );
        let repo = Repo::new(self.repository.to_owned(), RepoType::Model);
        if let Some(resolved) = cached_snapshot(&cache, &repo) {
            return resolved;
        }

        assert!(
            !offline(),
            "{self} is not in the Hugging Face cache at {}, and HF_HUB_OFFLINE forbids \
             fetching it",
            cache.path().display()
        );

        let mut builder = ApiBuilder::from_cache(cache.clone()).with_token(token());
        if let Some(endpoint) = std::env::var_os("HF_ENDPOINT") {
            builder = builder.with_endpoint(endpoint.to_string_lossy().into_owned());
        }
        let api = builder
            .build()
            .unwrap_or_else(|error| panic!("{self}: a Hugging Face client: {error}"));
        let remote = api.repo(repo.clone());
        let listing = remote
            .info()
            .unwrap_or_else(|error| panic!("{self}: the hub's listing: {error}"));
        let repo_cache = cache.repo(repo);
        let snapshot = repo_cache.pointer_path(&listing.sha);

        for sibling in &listing.siblings {
            let target = snapshot.join(&sibling.rfilename);
            if !target.exists() {
                // `hf-hub`'s `symlink_or_rename` checks `dst.exists()` and calls `symlink`, which
                // fails with `AlreadyExists` on a dangling symlink or when a concurrent process
                // links the same sibling first.
                if std::fs::symlink_metadata(&target).is_ok() {
                    let _ = std::fs::remove_file(&target);
                }
                match remote.download(&sibling.rfilename) {
                    Ok(_) => {}
                    Err(ApiError::IoError(error))
                        if error.kind() == ErrorKind::AlreadyExists && target.exists() => {}
                    Err(error) => {
                        panic!("{self}: fetching {}: {error}", sibling.rfilename)
                    }
                }
            }
        }
        let _ = repo_cache.create_ref(&listing.sha);
        Resolved {
            directory: snapshot,
            revision: Some(listing.sha),
        }
    }

    fn local_directory(&self) -> Option<PathBuf> {
        let root = std::env::var_os("HLSE_MODELS_DIR")?;
        let name = self
            .repository
            .split_once('/')
            .map_or(self.repository, |(_, name)| name);
        let candidate = PathBuf::from(root).join(name);
        candidate.is_dir().then_some(candidate)
    }
}

struct Resolved {
    directory: PathBuf,
    revision: Option<String>,
}

/// Looks up an existing cached snapshot for `repo` via its default ref pointer without hitting
/// the network.
fn cached_snapshot(cache: &Cache, repo: &Repo) -> Option<Resolved> {
    let ref_path = cache
        .path()
        .join(repo.folder_name())
        .join("refs")
        .join(repo.revision());
    let revision = std::fs::read_to_string(ref_path).ok()?;
    let revision = revision.trim();
    if revision.is_empty() {
        return None;
    }
    let directory = cache.repo(repo.clone()).pointer_path(revision);
    directory.is_dir().then(|| Resolved {
        directory,
        revision: Some(revision.to_owned()),
    })
}

/// The Hugging Face cache the environment configures: `HF_HUB_CACHE`, or `HF_HOME/hub`, or
/// the user's default.
fn cache() -> Cache {
    match std::env::var_os("HF_HUB_CACHE") {
        Some(path) => Cache::new(PathBuf::from(path)),
        None => Cache::from_env(),
    }
}

/// The token of gated repositories: `HF_TOKEN`, or the token file `hf auth login` writes under
/// `HF_HOME`.
fn token() -> Option<String> {
    match std::env::var("HF_TOKEN") {
        Ok(token) if !token.is_empty() => Some(token),
        _ => Cache::from_env().token(),
    }
}

/// Whether `HF_HUB_OFFLINE` states the hub unreachable, as the Hugging Face clients read it.
fn offline() -> bool {
    std::env::var("HF_HUB_OFFLINE").is_ok_and(|value| {
        matches!(
            value.to_ascii_uppercase().as_str(),
            "1" | "ON" | "YES" | "TRUE"
        )
    })
}
