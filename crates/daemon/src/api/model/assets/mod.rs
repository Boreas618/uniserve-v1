//! The served checkpoint's files: where they lie and what they state.
//!
//! A deployment states each of its checkpoints, a model or an adapter, as a [`Source`]: a
//! Hugging Face repository at a revision, resolved through the process's [`Hub`] into the
//! standard cache's snapshot of the revision's commit, or a local directory it names explicitly.
//! Either way a checkpoint is read from a local directory, which is also what the engines open
//! ([`Checkpoint`]).
//!
//! Which files of that directory are read is what the checkpoint's family declares to the
//! built-in processor: the root files that declare the family ([`declared_family`]); a
//! chat checkpoint's tokenizer and the files its family's binding reads ([`ChatFiles`]); a
//! diffusers pipeline's stage folders, over the release a layered checkpoint pins
//! ([`PipelineCheckpoint`]). Every failure is this module's [`Error`].

use std::fmt;
use std::path::{Path, PathBuf};

use scheduling::processing::{Family, RootFile};

use crate::api::processing::Processors;

pub mod error;
mod files;
mod hub;
#[cfg(test)]
mod hub_stub;
mod pipeline;
mod pipeline_index;

pub use error::{Error, Result};
pub use files::{ChatFiles, TOKENIZER_FILE};
pub use hub::{Hub, HubAsset, HubSettings, Snapshot};
pub use pipeline::PipelineCheckpoint;

/// Where a deployment states one of its checkpoints lies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// A Hugging Face repository at a revision, read from the cache's snapshot of it.
    Hub(HubAsset),
    /// A local directory, read in place.
    Directory(PathBuf),
}

impl Source {
    /// The local directory the checkpoint is read from: the snapshot `hub` resolves for a
    /// repository ([`Hub::snapshot`]), or the stated directory.
    ///
    /// # Errors
    ///
    /// The errors of [`Hub::snapshot`], and [`Error::NotDirectory`] for a stated directory that
    /// is not one.
    pub async fn locate(&self, hub: &Hub) -> Result<Snapshot> {
        match self {
            Self::Hub(asset) => hub.snapshot(asset).await,
            Self::Directory(directory) if directory.is_dir() => {
                Ok(Snapshot::local(directory.clone()))
            }
            Self::Directory(directory) => Err(Error::NotDirectory {
                model: directory.display().to_string(),
            }),
        }
    }

    /// The local directory of the checkpoint with every file it lists: a model's or an
    /// adapter's, whose engine reads the checkpoint whole.
    ///
    /// # Errors
    ///
    /// As [`Source::locate`] and [`Snapshot::fetch`].
    pub async fn directory(&self, hub: &Hub) -> Result<PathBuf> {
        let snapshot = self.locate(hub).await?;
        snapshot.fetch(|_| true).await?;
        Ok(snapshot.directory().to_path_buf())
    }
}

impl fmt::Display for Source {
    /// Formats the source as it is stated: `<owner>/<name>@<revision>` or the directory.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hub(asset) => asset.fmt(formatter),
            Self::Directory(directory) => directory.display().fmt(formatter),
        }
    }
}

/// A deployment's checkpoint as its engines open it, in local directories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// The checkpoint's directory.
    pub directory: PathBuf,
    /// The snapshot of the release a layered checkpoint continues, whose stage folders the
    /// checkpoint omits ([`PipelineCheckpoint::base`]); `None` for a checkpoint that holds every
    /// stage.
    pub base: Option<PathBuf>,
    /// The directory of the weight adapter fused into the checkpoint at load, when the
    /// deployment states one.
    pub adapter: Option<PathBuf>,
}

/// The checkpoint the option `name` (a repository) or `<name>_dir` (a directory) states, of
/// which at most one is stated.
fn resolve_source(
    name: &str,
    repository: Option<&str>,
    directory: Option<&Path>,
) -> anyhow::Result<Option<Source>> {
    match (repository, directory) {
        (None, None) => Ok(None),
        (Some(repository), None) => Ok(Some(Source::Hub(HubAsset::parse(repository)?))),
        (None, Some(directory)) => {
            anyhow::ensure!(
                directory.to_str().is_some(),
                "`{name}_dir` {} is not UTF-8, which the engines' configuration states paths in",
                directory.display()
            );
            Ok(Some(Source::Directory(directory.to_path_buf())))
        }
        (Some(_), Some(_)) => {
            anyhow::bail!("`{name}` and `{name}_dir` both state one checkpoint: state one of them")
        }
    }
}

/// Where the configured model lies ([`Source`]).
///
/// # Errors
///
/// Fails when neither or both of `model` and `model_dir` are stated, or
/// `model` names no repository.
pub fn model_source(config: &crate::config::Config) -> anyhow::Result<Source> {
    use anyhow::Context as _;
    resolve_source(
        "model",
        config.model.as_deref(),
        config.model_dir.as_deref(),
    )?
    .context("the configuration states no model: name MODEL or set `model_dir`")
}

/// Where the configured adapter lies ([`Source`]); `None` when the
/// configuration states none.
///
/// # Errors
///
/// Fails when both `lora` and `lora_dir` are stated, or `lora` names no
/// repository.
pub fn adapter_source(config: &crate::config::Config) -> anyhow::Result<Option<Source>> {
    resolve_source("lora", config.lora.as_deref(), config.lora_dir.as_deref())
}

/// The file `name` of the checkpoint in `directory`, which the checkpoint must hold.
///
/// # Errors
///
/// Returns [`Error::MissingFile`] when the checkpoint has no such file.
pub fn required_file(directory: &Path, name: &str) -> Result<PathBuf> {
    optional_file(directory, name).ok_or_else(|| Error::MissingFile {
        model: directory.display().to_string(),
        file: name.to_owned(),
    })
}

/// The file `name` of the checkpoint in `directory`, when the checkpoint publishes it.
pub fn optional_file(directory: &Path, name: &str) -> Option<PathBuf> {
    let path = directory.join(name);
    path.is_file().then_some(path)
}

/// Whether the checkpoint-relative `file` lies at the checkpoint's root, where a checkpoint
/// declares what it is ([`declared_family`]).
pub fn root_file(file: &str) -> bool {
    !file.contains('/')
}

/// The text of the checkpoint's root file `name`, when the checkpoint publishes it.
fn optional_text(directory: &Path, name: &str) -> Result<Option<String>> {
    optional_file(directory, name)
        .map(|path| std::fs::read_to_string(&path).map_err(|source| Error::Io { path, source }))
        .transpose()
}

/// The family of `processors` the checkpoint in `directory` declares in the root files the
/// families declare their classes in ([`Processors::root_files`]), under the one rule of
/// resolution ([`Processors::resolve`]).
///
/// # Errors
///
/// Returns [`Error::Family`] when the checkpoint declares no family `processors` serves, and the
/// errors of reading the root files.
pub fn declared_family(directory: &Path, processors: &Processors) -> Result<Family> {
    let mut files = Vec::new();
    for file in processors.root_files() {
        if let Some(text) = optional_text(directory, file.name())? {
            files.push((file, text));
        }
    }
    Ok(processors
        .resolve(files.iter().map(|(file, text)| (*file, text.as_str())))?
        .clone())
}

/// The architecture the checkpoint in `directory` states (`specs/design.md` §3.4): the first of
/// `architectures` in its `config.json`; `None` for a checkpoint that publishes none or states
/// none there.
///
/// # Errors
///
/// The errors of reading the file.
pub fn architecture(directory: &Path) -> Result<Option<String>> {
    let Some(text) = optional_text(directory, RootFile::Config.name())? else {
        return Ok(None);
    };
    let config: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();

    Ok(config
        .pointer("/architectures/0")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned))
}
