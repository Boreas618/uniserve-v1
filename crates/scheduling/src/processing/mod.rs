//! The messages of request processing: how the leader daemon binds a model family's request side
//! to a checkpoint, renders chat requests into prompts, parses completions into reasoning,
//! content and tool calls, and applies a video family's request rules.
//!
//! The daemon holds what is common to every model (the OpenAI protocol, tokenization and
//! detokenization, stop strings, sampling, media fetching and decoding, response assembly); a
//! family's request side is the built-in processor's (`processing::processor`), which states the
//! families it serves ([`Family`]), binds one to a checkpoint ([`Bind`], [`Bound`]), renders
//! ([`Render`], [`Prompt`]), parses ([`Open`], [`Event`]) and applies a video family's rules
//! ([`video`]).

pub mod chat;
pub mod video;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use chat::{
    Content, ContentPart, Event, Function, FunctionCall, ImageBlock, ImageSize, Message, Open,
    Prompt, Refusal, Render, Segment, Tool, ToolCall,
};

/// A file at a checkpoint's root that names the checkpoint's class.
///
/// Each checkpoint format declares its class in one file under one key, and a family names the
/// format its checkpoints are published in: no file is read in place of another, and no second
/// key stands in for the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootFile {
    /// A transformers checkpoint's `config.json`, whose `architectures[0]` names the model
    /// class.
    Config,
    /// A diffusers modular pipeline's `modular_model_index.json`, whose `_class_name` names the
    /// pipeline class.
    ModularIndex,
}

impl RootFile {
    /// The file's name at the checkpoint's root.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Config => "config.json",
            Self::ModularIndex => "modular_model_index.json",
        }
    }

    /// The class the file's JSON object names, if it names one.
    pub fn class(self, object: &Map<String, Value>) -> Option<&str> {
        match self {
            Self::Config => object
                .get("architectures")
                .and_then(Value::as_array)
                .and_then(|architectures| architectures.first())
                .and_then(Value::as_str),
            Self::ModularIndex => object.get("_class_name").and_then(Value::as_str),
        }
    }
}

/// One model family as the built-in processor declares it: its identity, the classes
/// its checkpoints declare, and what the daemon reads of a checkpoint to bind it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Family {
    /// The family's stable identifier, as the daemon reports it.
    pub id: String,
    /// The root file the family's checkpoints name their class in.
    pub root: RootFile,
    /// The classes a checkpoint of this family names in [`Self::root`].
    pub classes: Vec<String>,
    /// What the family serves and what of a checkpoint its binding reads.
    pub serving: Serving,
}

/// What a family serves, with the checkpoint files its binding reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Serving {
    /// Chat and completions over a causal language model whose tokenizer (`tokenizer.json`
    /// with `tokenizer_config.json`) lies at the checkpoint's root.
    Chat {
        /// The files at the checkpoint's root its binding reads, beside the tokenizer
        /// definition; every one of them decides how a request is processed.
        files: Vec<CheckpointFile>,
    },
    /// Video generation over a diffusers pipeline, whose prompt tokenizer is its `tokenizer`
    /// stage.
    Video(video::Pipeline),
}

/// A file a family's binding reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointFile {
    /// The file's path relative to the checkpoint's root.
    pub name: String,
    /// Whether a checkpoint of the family must publish it; an optional file is bound without
    /// when the checkpoint publishes none.
    pub required: bool,
}

/// Why a checkpoint resolves to no family ([`resolve`]).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResolveError {
    /// A root file the checkpoint publishes is not a JSON object.
    #[error("the checkpoint's {} is not a JSON object: {message}", file.name())]
    Malformed {
        /// The file.
        file: RootFile,
        /// What is wrong with it.
        message: String,
    },
    /// No root file the families declare in names a class.
    #[error(
        "the checkpoint declares no model class: none of {files} it publishes names one",
        files = files.join(", ")
    )]
    Undeclared {
        /// The root files the families declare their classes in.
        files: Vec<&'static str>,
    },
    /// No family claims what the checkpoint declares.
    #[error(
        "the checkpoint declares {declared}, which this build cannot serve: it serves {served}"
    )]
    Unserved {
        /// Each class the checkpoint declares, with the file that declares it.
        declared: String,
        /// Every class the families claim.
        served: String,
    },
    /// Two root files declare classes of two families.
    #[error("the checkpoint declares {first} and {second}, two families' classes")]
    Ambiguous {
        /// The first family's class, with the file that declares it.
        first: String,
        /// The second family's class, with the file that declares it.
        second: String,
    },
}

/// A family as [`resolve`] reads it: the root file it declares in and the classes it claims
/// there. Both a declaration ([`Family`]) and the native families a build links
/// implement it, so one rule resolves a checkpoint wherever it is resolved.
pub trait Claim {
    /// The family's identity.
    fn id(&self) -> &str;
    /// The root file its checkpoints name their class in.
    fn root(&self) -> RootFile;
    /// The classes it claims.
    fn classes(&self) -> Vec<&str>;
}

impl Claim for Family {
    fn id(&self) -> &str {
        &self.id
    }

    fn root(&self) -> RootFile {
        self.root
    }

    fn classes(&self) -> Vec<&str> {
        self.classes.iter().map(String::as_str).collect()
    }
}

/// The root files `families` declare their classes in, each once, in their order: the files a
/// checkpoint is resolved from.
pub fn root_files<C: Claim>(families: &[C]) -> Vec<RootFile> {
    let mut files = Vec::new();
    for family in families {
        if !files.contains(&family.root()) {
            files.push(family.root());
        }
    }
    files
}

/// The family of `families` a checkpoint declares in its root files: `files` holds the text of
/// each of [`root_files`] the checkpoint publishes.
///
/// Every published file is read under its own key, and a family claims the checkpoint when the
/// file it declares in names one of its classes. Exactly one family must claim it.
///
/// # Errors
///
/// [`ResolveError::Malformed`] for a file that is not a JSON object,
/// [`ResolveError::Undeclared`] when no file names a class, [`ResolveError::Unserved`] when no
/// family claims a class the files name, and [`ResolveError::Ambiguous`] when two files name
/// classes of two families.
pub fn resolve<'f, 't, C: Claim>(
    families: &'f [C],
    files: impl IntoIterator<Item = (RootFile, &'t str)>,
) -> Result<&'f C, ResolveError> {
    let mut declared = Vec::new();
    let mut claimed: Option<(&C, String)> = None;
    for (file, text) in files {
        let malformed = |message: String| ResolveError::Malformed { file, message };
        let object = match serde_json::from_str(text) {
            Ok(Value::Object(object)) => object,
            Ok(_) => return Err(malformed("it is not an object".to_owned())),
            Err(error) => return Err(malformed(error.to_string())),
        };
        let Some(class) = file.class(&object) else {
            continue;
        };
        let stated = format!("class {class} ({})", file.name());
        let family = families
            .iter()
            .find(|family| family.root() == file && family.classes().contains(&class));
        match (family, &claimed) {
            (None, _) => declared.push(stated),
            (Some(family), None) => claimed = Some((family, stated)),
            (Some(family), Some((first, _))) if family.id() == first.id() => {}
            (Some(_), Some((_, first))) => {
                return Err(ResolveError::Ambiguous {
                    first: first.clone(),
                    second: stated,
                });
            }
        }
    }

    if let Some((family, _)) = claimed {
        return Ok(family);
    }
    if declared.is_empty() {
        return Err(ResolveError::Undeclared {
            files: root_files(families)
                .into_iter()
                .map(RootFile::name)
                .collect(),
        });
    }
    Err(ResolveError::Unserved {
        declared: declared.join(" and "),
        served: families
            .iter()
            .flat_map(|family| family.classes())
            .collect::<Vec<_>>()
            .join(", "),
    })
}

/// What the daemon binds an instance's family with: the checkpoint's files the family declared
/// and the deployment's options of request processing. The control tokens a family names (its
/// EOS, its reasoning delimiters) resolve through the vocabulary's host functions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bind {
    /// The family to bind, by its identity.
    pub family: String,
    /// The text of every file the family declared that the checkpoint publishes, by its path:
    /// a chat family's [`Serving::Chat`] files relative to the checkpoint's root; a video
    /// family's processor files as `<stage>/<file>` of its pipeline.
    pub files: std::collections::BTreeMap<String, String>,
    /// The deployment's chat options.
    pub chat: ChatOptions,
    /// The deployment's processor options (`mm_processor_kwargs`), which the family alone reads
    /// and validates.
    pub processor_options: Map<String, Value>,
    /// The deployment's `max_model_len`, when it states one.
    pub max_model_len: Option<u32>,
    /// What a video family binds its processor to, once the workers described the placed
    /// denoiser; `None` for a chat family.
    pub video: Option<video::Binding>,
}

/// The deployment's chat options (`chat_config`), as request processing reads them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatOptions {
    /// The template every request renders with in place of the checkpoint's own, as the
    /// deployment states it.
    pub template: Option<String>,
    /// Keyword arguments bound into every render, which a request's own replace by name.
    pub template_kwargs: Map<String, Value>,
    /// The shape message content renders in; detected from the template when unset.
    pub content_format: Option<ContentFormat>,
    /// Whether reasoning is responded to apart from content (`chat_config.reasoning_parser`).
    pub reasoning: bool,
}

/// The shape a chat template takes message `content` in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentFormat {
    /// Content is one string.
    String,
    /// Content is a list of typed parts, as OpenAI states it.
    OpenAi,
    /// String content stays a string and a list stays a list.
    Preserve,
}

/// What a binding states of the bound checkpoint: the facts the daemon serves the model with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bound {
    /// A chat family's facts.
    Chat(ChatFacts),
    /// A video family's facts.
    Video(video::Facts),
}

/// The facts of a bound chat checkpoint.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatFacts {
    /// The longest sequence a request may reach, in tokens: the deployment's `max_model_len`,
    /// else the context length the checkpoint states where its family keeps it.
    pub max_model_len: u32,
    /// The tokenizer configuration's `eos_token`, as a vocabulary id.
    pub primary_eos: Option<u32>,
    /// Every id that ends generation: the generation defaults' `eos_token_id` and the primary.
    pub eos: Vec<u32>,
    /// The checkpoint's generation defaults.
    pub sampling: SamplingDefaults,
    /// Whether the family's tool calls are parsed from its output.
    pub tools: bool,
    /// Whether the family delimits reasoning in its output.
    pub reasoning: bool,
    /// Whether the family takes image parts.
    pub images: bool,
}

/// A checkpoint's generation defaults (`generation_config.json`); `None` where it states none.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingDefaults {
    /// Temperature; zero selects greedy sampling.
    pub temperature: Option<f32>,
    /// Nucleus probability mass.
    pub top_p: Option<f32>,
    /// Candidate limit; zero disables top-k filtering.
    pub top_k: Option<u32>,
    /// Minimum probability relative to the most likely token.
    pub min_p: Option<f32>,
    /// Multiplicative penalty for repeated tokens.
    pub repetition_penalty: Option<f32>,
    /// Generation length (`max_new_tokens`), used when a request states none.
    pub max_output_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A family declared by a `config.json` class.
    fn chat() -> Family {
        Family {
            id: "chat".to_owned(),
            root: RootFile::Config,
            classes: vec!["ChatForCausalLM".to_owned()],
            serving: Serving::Chat { files: Vec::new() },
        }
    }

    /// A family declared by a modular pipeline's class.
    fn video() -> Family {
        Family {
            id: "video".to_owned(),
            root: RootFile::ModularIndex,
            classes: vec!["VideoModularPipeline".to_owned()],
            serving: Serving::Chat { files: Vec::new() },
        }
    }

    const CONFIG: &str = r#"{"architectures": ["ChatForCausalLM"], "model_type": "chat_model"}"#;
    const INDEX: &str =
        r#"{"_class_name": "VideoModularPipeline", "transformer": ["diffusers", "X"]}"#;

    /// A checkpoint resolves by the class the file its family declares in names, whichever other
    /// files it publishes.
    #[test]
    fn a_checkpoint_resolves_by_its_familys_root_file() {
        let families = [chat(), video()];
        assert_eq!(
            root_files(&families),
            [RootFile::Config, RootFile::ModularIndex]
        );
        assert_eq!(
            resolve(&families, [(RootFile::Config, CONFIG)]).map(|family| &family.id),
            Ok(&"chat".to_owned())
        );
        assert_eq!(
            resolve(
                &families,
                [(RootFile::Config, "{}"), (RootFile::ModularIndex, INDEX)]
            )
            .map(|family| &family.id),
            Ok(&"video".to_owned())
        );
    }

    /// A class no family claims is refused naming what the checkpoint declares and everything
    /// the families serve; no class, two families' classes and a file that is no JSON object
    /// are each refused as such.
    #[test]
    fn an_unserved_undeclared_or_ambiguous_checkpoint_is_refused() {
        let families = [chat(), video()];
        let unserved = r#"{"architectures": ["OtherForCausalLM"]}"#;
        let message = resolve(&families, [(RootFile::Config, unserved)])
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("OtherForCausalLM (config.json)"),
            "{message}"
        );
        assert!(
            message.contains("ChatForCausalLM, VideoModularPipeline"),
            "{message}"
        );

        assert!(matches!(
            resolve(&families, []),
            Err(ResolveError::Undeclared { .. })
        ));
        assert!(matches!(
            resolve(
                &families,
                [(RootFile::Config, CONFIG), (RootFile::ModularIndex, INDEX)]
            ),
            Err(ResolveError::Ambiguous { .. })
        ));
        assert!(matches!(
            resolve(&families, [(RootFile::Config, "[1]")]),
            Err(ResolveError::Malformed {
                file: RootFile::Config,
                ..
            })
        ));
    }
}
