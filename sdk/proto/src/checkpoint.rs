//! What a checkpoint is, stated once for the daemon that resolves it and the engine that opens it.
//!
//! - [`RootFile`]: the file at a checkpoint's root that states its format and its architecture.
//!   The leader classifies the checkpoint it launches by it, and every engine opens the
//!   checkpoint and finds the registered model by the same file, so the two never read one
//!   directory as different formats.
//! - [`Locks`]: the source each of a deployment's checkpoints was resolved to, pinned at the
//!   commit the resolution read. A launch carries them to its engines and a revision records
//!   them, so the revision is served from the same weights whenever it starts again, whatever
//!   the reference its package names points at by then.

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// A file at a checkpoint's root that declares the checkpoint's format and its architecture.
///
/// A checkpoint is a transformers checkpoint when its root holds `config.json`, and otherwise a
/// diffusers modular pipeline when its root holds `modular_model_index.json`; a directory that
/// holds neither is no checkpoint ([`RootFile::of`]). No other index (`model_index.json`, an
/// exporter's own index) states a checkpoint's format: a pipeline is opened component by
/// component from its modular index alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootFile {
    /// A transformers checkpoint's `config.json`, whose `architectures[0]` names the model class.
    Config,
    /// A diffusers modular pipeline's `modular_model_index.json`, whose `_class_name` names the
    /// pipeline class.
    ModularIndex,
}

/// Why a directory states no checkpoint, or no architecture.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The directory holds neither root file.
    #[error(
        "{} holds no checkpoint: its root holds neither config.json nor modular_model_index.json",
        path.display()
    )]
    Unstated {
        /// The directory.
        path: PathBuf,
    },
    /// A root file, or the directory, could not be read.
    #[error("reading {}: {source}", path.display())]
    Io {
        /// The file or directory.
        path: PathBuf,
        /// The failure.
        #[source]
        source: io::Error,
    },
    /// A root file that is not JSON, or states no architecture where its format puts it.
    #[error("{}: {problem}", path.display())]
    Malformed {
        /// The root file.
        path: PathBuf,
        /// What it lacks.
        problem: String,
    },
}

impl RootFile {
    /// Every root file, in the order a directory is classified by: a directory that holds both is
    /// the transformers checkpoint.
    pub const ALL: [Self; 2] = [Self::Config, Self::ModularIndex];

    /// The file's name at the checkpoint's root.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Config => "config.json",
            Self::ModularIndex => "modular_model_index.json",
        }
    }

    /// Where the file states the architecture, as a JSON pointer.
    const fn architecture_pointer(self) -> &'static str {
        match self {
            Self::Config => "/architectures/0",
            Self::ModularIndex => "/_class_name",
        }
    }

    /// The root file the checkpoint at `directory` is classified by: the first of [`Self::ALL`]
    /// its root holds.
    ///
    /// # Errors
    ///
    /// [`Error::Unstated`] when the root holds neither file, and [`Error::Io`] when whether it
    /// holds one cannot be read (a missing file is absence; any other failure is reported, never
    /// read as absence).
    pub fn of(directory: &Path) -> Result<Self, Error> {
        for file in Self::ALL {
            let path = directory.join(file.name());
            match std::fs::metadata(&path) {
                Ok(metadata) if metadata.is_file() => return Ok(file),
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(source) => return Err(Error::Io { path, source }),
            }
        }
        Err(Error::Unstated {
            path: directory.to_path_buf(),
        })
    }

    /// The architecture this root file of the checkpoint at `directory` states: the model class
    /// of a transformers checkpoint, the pipeline class of a modular pipeline.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, is not JSON, or states no architecture.
    pub fn architecture(self, directory: &Path) -> Result<String, Error> {
        let path = directory.join(self.name());
        let text = service::read_bytes(&path).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        let value: serde_json::Value =
            serde_json::from_slice(&text).map_err(|error| Error::Malformed {
                path: path.clone(),
                problem: error.to_string(),
            })?;

        value
            .pointer(self.architecture_pointer())
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| Error::Malformed {
                path,
                problem: format!(
                    "it states no architecture at {}",
                    self.architecture_pointer()
                ),
            })
    }
}

/// The architecture of the checkpoint at `directory`, read from the root file it is classified
/// by ([`RootFile::of`], [`RootFile::architecture`]): the class a deployment's model packages
/// register their model under.
///
/// # Errors
///
/// As [`RootFile::of`] and [`RootFile::architecture`].
pub fn architecture(directory: &Path) -> Result<String, Error> {
    RootFile::of(directory)?.architecture(directory)
}

/// Ordered JSON pointers where transformers and multimodal checkpoints declare their native
/// maximum context length in root `config.json`.
const CONTEXT_LENGTH_POINTERS: &[&str] = &[
    "/max_position_embeddings",
    "/text_config/max_position_embeddings",
    "/text_config/model_max_length",
    "/llm_config/max_position_embeddings",
    "/language_config/max_position_embeddings",
    "/max_sequence_length",
    "/model_max_length",
    "/n_positions",
    "/seq_length",
];

/// Resolves a checkpoint's declared maximum sequence length from its parsed `config.json`,
/// checking standard root and nested text/LLM sub-config keys in canonical precedence order.
///
/// Shared by the daemon (`prepare_engine`) and engine ingress (`Chat`) so both agree on every
/// checkpoint family without silent fallback to an arbitrary length.
pub fn context_length(config: &serde_json::Value) -> Option<u32> {
    CONTEXT_LENGTH_POINTERS.iter().find_map(|pointer| {
        config
            .pointer(pointer)
            .and_then(serde_json::Value::as_u64)
            .filter(|&n| n > 0)
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
    })
}

/// The source each checkpoint of a deployment resolved to, locked at the commit its resolution
/// read, as a Nix flake's lock file records each input's `locked` reference beside the one its
/// flake states: `hf://<owner>/<name>@<commit>[/<folder>]` for a Hugging Face checkpoint. A
/// checkpoint read in place from a local directory, or from a source that states no commit,
/// has no lock: the directory its configuration names is the one it is read from.
///
/// A launch carries the locks of the checkpoints it opens (`ModelConfig::locks`) and a revision
/// records them; a revision started again resolves each lock rather than the reference its
/// package states, so it serves the weights it was resolved to.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Locks {
    /// The served checkpoint's (`model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The weight adapter's (`lora`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// The base release a pipeline export continues, which its contract pins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    /// The drafter released as a checkpoint of its own (`speculative_config.model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
}

impl Locks {
    /// Whether no checkpoint has a lock.
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.adapter.is_none()
            && self.base.is_none()
            && self.drafter.is_none()
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "unit tests write temporary checkpoint fixtures under a tempdir"
)]
mod tests {
    use super::*;

    fn holding(files: &[(&str, &str)]) -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        for (name, text) in files {
            std::fs::write(directory.path().join(name), text).unwrap();
        }
        directory
    }

    /// A transformers checkpoint states its model class, a modular pipeline its pipeline class,
    /// and a directory holding both is the transformers checkpoint.
    #[test]
    fn a_checkpoint_is_classified_by_its_root_file() {
        let flat = holding(&[(
            "config.json",
            r#"{"architectures": ["Qwen3MoeForCausalLM"]}"#,
        )]);
        assert_eq!(RootFile::of(flat.path()).unwrap(), RootFile::Config);
        assert_eq!(architecture(flat.path()).unwrap(), "Qwen3MoeForCausalLM");

        let pipeline = holding(&[(
            "modular_model_index.json",
            r#"{"_class_name": "MiniMaxH3ModularPipeline"}"#,
        )]);
        assert_eq!(
            RootFile::of(pipeline.path()).unwrap(),
            RootFile::ModularIndex
        );
        assert_eq!(
            architecture(pipeline.path()).unwrap(),
            "MiniMaxH3ModularPipeline"
        );

        let both = holding(&[
            ("config.json", r#"{"architectures": ["A"]}"#),
            ("modular_model_index.json", r#"{"_class_name": "B"}"#),
        ]);
        assert_eq!(architecture(both.path()).unwrap(), "A");
    }

    /// A directory whose only index is another index than the modular one is no checkpoint:
    /// nothing opens it, so nothing classifies it either.
    #[test]
    fn a_directory_holding_another_index_alone_is_no_checkpoint() {
        for index in ["model_index.json", "pipeline_index.json"] {
            let directory = holding(&[(index, r#"{"_class_name": "MiniMaxH3ModularPipeline"}"#)]);
            assert!(
                matches!(RootFile::of(directory.path()), Err(Error::Unstated { .. })),
                "{index}"
            );
            assert!(architecture(directory.path()).is_err(), "{index}");
        }
    }

    /// A root file that states no architecture is refused, naming the file.
    #[test]
    fn a_root_file_without_an_architecture_is_refused() {
        let directory = holding(&[("config.json", r#"{"architectures": []}"#)]);
        let error = architecture(directory.path()).unwrap_err().to_string();
        assert!(error.contains("config.json"), "{error}");
        assert!(error.contains("no architecture"), "{error}");
    }

    /// Locks serialize as the locked locators alone, and an empty set as nothing.
    #[test]
    fn locks_state_only_the_checkpoints_that_have_one() {
        let locks = Locks {
            model: Some("hf://Org/Model@0123456789012345678901234567890123456789/sub".to_owned()),
            ..Locks::default()
        };
        let text = serde_json::to_string(&locks).unwrap();
        assert_eq!(
            text,
            r#"{"model":"hf://Org/Model@0123456789012345678901234567890123456789/sub"}"#
        );
        assert_eq!(serde_json::from_str::<Locks>(&text).unwrap(), locks);
        assert!(Locks::default().is_empty());
    }

    #[test]
    fn context_length_reads_root_and_nested_multimodal_checkpoint_keys() {
        let parse = |json: &str| serde_json::from_str::<serde_json::Value>(json).unwrap();
        assert_eq!(
            context_length(&parse(r#"{"max_position_embeddings": 1048576}"#)),
            Some(1_048_576)
        );
        assert_eq!(
            context_length(&parse(
                r#"{"text_config": {"max_position_embeddings": 262144}}"#
            )),
            Some(262_144)
        );
        assert_eq!(
            context_length(&parse(r#"{"text_config": {"model_max_length": 1048576}}"#)),
            Some(1_048_576)
        );
        assert_eq!(
            context_length(&parse(
                r#"{"llm_config": {"max_position_embeddings": 32768}}"#
            )),
            Some(32_768)
        );
        assert_eq!(
            context_length(&parse(
                r#"{"language_config": {"max_position_embeddings": 131072}}"#
            )),
            Some(131_072)
        );
        assert_eq!(
            context_length(&parse(r#"{"max_position_embeddings": 0}"#)),
            None
        );
        assert_eq!(context_length(&parse(r#"{}"#)), None);
    }
}
