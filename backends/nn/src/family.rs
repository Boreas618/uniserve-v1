//! Model family metadata and parallel partition values (`specs/core.md` C4).
//!
//! All legacy per-modality capability traits (`VideoFamily`, `VideoCheckpoint`, `VideoModel`,
//! and modality `Model` enums) are removed; every model runs uniformly through
//! `engine::package::PackageModel`.

use std::collections::BTreeMap;

use crate::collective::Split;
use crate::Result;

pub use proto::video::{
    ConditionBounds, ConditionMediaKind as ConditionMedia, Description, LayoutCapacity,
    RequestKind, VisionTokens,
};

/// One model family's request-processing metadata.
#[derive(Clone)]
pub struct Family {
    /// How the family's checkpoints declare it and what request processing serves of it.
    pub request: processing::Family,
}

impl Family {
    /// The family's stable identifier, as the daemon reports it.
    pub fn id(&self) -> &'static str {
        self.request.id
    }
}

impl std::fmt::Debug for Family {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.request.fmt(formatter)
    }
}

impl PartialEq for Family {
    fn eq(&self, other: &Self) -> bool {
        self.request == other.request
    }
}

impl Eq for Family {}

/// Registry resolving checkpoint classes to request-processing family rules.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    families: Vec<Family>,
    claims: processing::Registry,
}

impl Registry {
    /// A registry of `families`.
    ///
    /// # Errors
    ///
    /// Fails when two families claim the same checkpoint class.
    pub fn new(families: impl IntoIterator<Item = Family>) -> Result<Self> {
        let families: Vec<Family> = families.into_iter().collect();
        let claims = processing::Registry::new(families.iter().map(|family| family.request))
            .map_err(|error| crate::Error::Unsupported(error.to_string()))?;
        Ok(Self { families, claims })
    }

    /// The family a checkpoint declares by its class.
    pub fn by_class(&self, class: &str) -> Option<Family> {
        let claimed = self.claims.by_class(class)?;
        self.families
            .iter()
            .find(|family| family.request == claimed)
            .cloned()
    }

    /// Every family, in registration order.
    pub fn families(&self) -> &[Family] {
        &self.families
    }
}

/// The expert slots of each routed layer, by module path: entry `i` is the checkpoint expert
/// held in slot `i`.
pub type ExpertOrder = BTreeMap<String, Vec<u32>>;

/// How a deployment splits a model, and this rank's place in the split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextPlacement {
    pub tensor: Split,
    pub pipeline: Split,
    pub sequence: SequenceSplit,
    pub experts: Split,
    pub tensor_experts: bool,
    pub drafter: bool,
    pub vision: bool,
    pub draft_tokens: u32,
}

impl TextPlacement {
    /// One rank holding the whole model.
    pub const WHOLE: Self = Self {
        tensor: Split::WHOLE,
        pipeline: Split::WHOLE,
        sequence: SequenceSplit::WHOLE,
        experts: Split::WHOLE,
        tensor_experts: false,
        drafter: false,
        vision: false,
        draft_tokens: 0,
    };
}

/// The token ids before each token a model's layers read beside the embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenHistory {
    pub width: u32,
    pub fill: u32,
}

/// The routed experts of a model, as an expert exchange carries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    pub experts: u32,
    pub intermediate: u32,
    pub top: u32,
    pub encoded: bool,
}

/// A Ulysses sequence split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceSplit {
    pub split: Split,
    pub projection: Projection,
}

impl SequenceSplit {
    pub const WHOLE: Self = Self {
        split: Split::WHOLE,
        projection: Projection::Exchange,
    };
}

/// How the members of a sequence split reach their merged head projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Gather,
    Exchange,
}

/// The `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM` test fixture family.
pub const QWEN3: Family = Family {
    request: processing::qwen::QWEN3,
};

/// The `Qwen3_5MoeForConditionalGeneration` test fixture family.
pub const QWEN3_5_MOE: Family = Family {
    request: processing::qwen::QWEN3_5_MOE,
};

/// The `Qwen4ExpForConditionalGeneration` test fixture family.
pub const QWEN4_EXP: Family = Family {
    request: processing::qwen::QWEN4_EXP,
};

#[cfg(test)]
mod tests {
    use processing::{ChatProfile, Serving};

    use super::*;

    const CHAT: Family = Family {
        request: processing::Family {
            id: "chat",
            root: processing::RootFile::Config,
            classes: &["ChatForCausalLM"],
            serving: Serving::Chat(ChatProfile {
                reasoning: None,
                tool_calls: None,
                images: None,
                checkpoint: processing::ChatCheckpoint {
                    context_length: &["max_position_embeddings"],
                    chat_template: processing::ChatTemplate::FileOrTokenizerConfig(
                        "chat_template.jinja",
                    ),
                },
            }),
        },
    };

    #[test]
    fn a_family_is_found_by_its_declared_class() {
        let registry = Registry::new([CHAT]).unwrap();
        assert_eq!(registry.by_class("ChatForCausalLM"), Some(CHAT));
        assert_eq!(registry.by_class("chat_model"), None);
    }

    #[test]
    fn two_families_may_not_claim_one_class() {
        let second = Family {
            request: processing::Family {
                id: "second",
                ..CHAT.request
            },
        };
        let error = Registry::new([CHAT, second]).unwrap_err();
        assert!(error.to_string().contains("ChatForCausalLM"), "{error}");
    }
}
