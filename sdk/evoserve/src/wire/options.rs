//! The options of a deployment, as the root package states them.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The options packages read. Their names and meanings are the base's, the names of vLLM's and
/// SGLang's options; the root package states their values under `[package.metadata.evoserve]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Options {
    pub model: String,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub max_running_requests: u32,
    pub chunked_prefill_size: u32,
    pub tensor_parallel_size: u32,
    pub data_parallel_size: u32,
    /// Additional named deployment options exposed to controllers (such as an update's step
    /// options and the side of a trial a call judges).
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
}

impl Options {
    /// Returns the extra option named `key`, if present.
    pub fn extra(&self, key: &str) -> Option<&str> {
        self.extra.get(key).map(String::as_str)
    }
}

/// The precision policy (`quantization`): a mode, and representations selected by module that
/// override what the mode gives those modules.
///
/// Empty selects the checkpoint's own representation. The model interprets the policy where it
/// reads the checkpoint (a model package where it composes it, `video::Video::compose`): it
/// names the modules a selection may state, gives each mode's representation of them, and
/// refuses a policy it does not serve, naming the module, so no statement of the policy is
/// ignored. A checkpoint that declares its own quantization takes none.
///
/// Every field is serialized, also when it states nothing: the policy crosses the package
/// interface as a postcard message (`crate::abi`), whose fields are positional, so a field left
/// out would shift every later one.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Quantization {
    /// The mode every module takes that `modules` does not select.
    pub mode: Option<PrecisionMode>,
    /// Representations selected by module, under the names the model family declares for its
    /// modules; the family refuses a name it does not declare.
    pub modules: BTreeMap<String, WeightFormat>,
}

impl Quantization {
    /// Whether the policy states nothing, so the checkpoint's own representation is served.
    pub fn is_empty(&self) -> bool {
        self.mode.is_none() && self.modules.is_empty()
    }
}

impl fmt::Display for Quantization {
    /// The policy as the TOML inline table `--set quantization=…` states it, such as
    /// `{ mode = "performance", modules = { video_vae = "bf16" } }`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut fields = Vec::new();
        if let Some(mode) = self.mode {
            fields.push(format!("mode = \"{mode}\""));
        }
        if !self.modules.is_empty() {
            let modules = self
                .modules
                .iter()
                .map(|(module, format)| format!("{module} = \"{format}\""))
                .collect::<Vec<_>>()
                .join(", ");
            fields.push(format!("modules = {{ {modules} }}"));
        }

        if fields.is_empty() {
            formatter.write_str("{}")
        } else {
            write!(formatter, "{{ {} }}", fields.join(", "))
        }
    }
}

/// A precision mode: what a model family gives each of its modules, from the representation the
/// reference computes in (`quality`) to the narrowest it serves (`maximum`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrecisionMode {
    /// The representation the reference computes in; the default of a dense checkpoint.
    Quality,
    /// The modules whose narrowing changes the output least narrowed.
    Balanced,
    /// More modules narrowed than `balanced`.
    Performance,
    /// The narrowest representation the family states for each module.
    Maximum,
}

impl PrecisionMode {
    /// The mode as the configuration names it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Quality => "quality",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Maximum => "maximum",
        }
    }
}

impl fmt::Display for PrecisionMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The representation a precision policy gives a module's weights, and with them its products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightFormat {
    /// BF16 weights, BF16 products.
    Bf16,
    /// FP16 weights, FP16 products.
    Fp16,
    /// E4M3 weights, with activations encoded to E4M3 for the product.
    Fp8,
    /// NVFP4 weights (E2M1 values, E4M3 scales per sixteen elements, one tensor scale), with
    /// activations encoded to NVFP4 for the product.
    Nvfp4,
}

impl WeightFormat {
    /// The representation as the configuration names it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

impl fmt::Display for WeightFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{PrecisionMode, Quantization, WeightFormat};
    use crate::abi;

    #[test]
    fn a_policy_crosses_the_package_interface_whole() {
        let stated = Quantization {
            mode: Some(PrecisionMode::Performance),
            modules: BTreeMap::from([("video_vae".to_owned(), WeightFormat::Bf16)]),
        };

        // The empty policy too: a deployment that states none still passes it, followed by
        // the arguments after it.
        for policy in [Quantization::default(), stated] {
            let message = abi::encode(&(policy.clone(), 7_u32)).unwrap();
            let (decoded, after): (Quantization, u32) = abi::decode(&message).unwrap();
            assert_eq!((decoded, after), (policy, 7));
        }
    }
}
