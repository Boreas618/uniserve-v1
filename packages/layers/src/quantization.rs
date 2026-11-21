//! How a checkpoint stores its projections' weights: the quantization it declares, normalized
//! once at a model package's loading boundary into one typed record, from which every layer
//! constructor reads the [`Scheme`] of its own weight.
//!
//! A quantized checkpoint states its representation in its metadata: `config.json`'s
//! `quantization_config`, whose `quant_method` names the producer whose schema the rest of the
//! object follows. A model's typed config deserializes it as a [`Quantization`] field
//! ([`Quantization::declared`]), reading ModelOpt's (`modelopt`), the producer of the
//! NVFP4 and FP8 exports served: `quant_algo` names the algorithm of every packed projection, or
//! `MIXED_PRECISION` with `quantized_layers` stating one per module. Another producer is refused
//! by name, because its fields would be read under names that mean something else.
//!
//! A declaration states what a calibration intended and the shards what it did: an exclusion
//! list may name a module the export packed, or a declaration may cover a matrix the shard holds
//! in BF16. The tensor is the fact: a module the declaration covers is encoded exactly when its
//! checkpoint stores the block scale `weight_scale` beside its weight ([`Quantization::scheme`]),
//! the name every served algorithm stores it under.
//!
//! A model may also encode a dense checkpoint's projections at load ([`Quantization::converted`]),
//! and a packed export may state its activations' calibration outside its shards
//! ([`Quantization::calibrated`]); both are the model package's own normalization of what its
//! deployment and checkpoint state, held in the same record.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use evoserve::checkpoint::Weights;
use evoserve::{Error, Result};

/// How one projection's weight is stored, and so which product computes with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// The checkpoint's own floating-point representation.
    Dense,
    /// ModelOpt `NVFP4`: packed E2M1 values, E4M3 block scales of sixteen elements, the weight's
    /// tensor scale and the calibration's activation scale; the activations are encoded to
    /// NVFP4 for the product.
    Nvfp4,
    /// ModelOpt `FP8`: an E4M3 weight, its tensor scale `weight_scale` and the static activation
    /// scale `input_scale`; the activations are encoded to E4M3 for the product.
    Fp8,
    /// ModelOpt `W4A16_NVFP4`: an NVFP4 weight under 16-bit activations, decoded inside the
    /// product; the export's activation scale is not read.
    Nvfp4WeightOnly,
    /// ModelOpt `FP8_PB_WO`: an E4M3 weight with one FP32 scale per `block × block` elements
    /// (`group_size`) under 16-bit activations, decoded inside the product.
    Fp8Blocks { block: usize },
    /// A dense weight the model encodes at load under its own largest magnitude; each activation
    /// is encoded at a scale measured from it on every call.
    Converted(Encoding),
}

/// The encoding a projection converted at load takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Fp8,
    Nvfp4,
}

/// The tensor names a packed NVFP4 projection's four fields are stored under, beside its module.
///
/// The names are the export's, not the format's: the block scales are `weight_scale` in every
/// export served, and the packed values and the weight's tensor scale differ between a ModelOpt
/// unified checkpoint ([`Fields::UNIFIED`]) and a packed export of a diffusers pipeline
/// ([`Fields::PACKED`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fields {
    /// The packed E2M1 values, two codes a byte.
    pub values: &'static str,
    /// The E4M3 block scales, one byte each.
    pub block_scale: &'static str,
    /// The weight's FP32 tensor scale.
    pub tensor_scale: &'static str,
    /// The activation's FP32 tensor scale, when the export stores it in its shards.
    pub input_scale: &'static str,
}

impl Fields {
    /// A ModelOpt unified checkpoint's spelling.
    pub const UNIFIED: Self = Self {
        values: "weight",
        block_scale: "weight_scale",
        tensor_scale: "weight_scale_2",
        input_scale: "input_scale",
    };

    /// A ModelOpt packed export's spelling, whose activation scales its manifest states.
    pub const PACKED: Self = Self {
        values: "weight_packed",
        block_scale: "weight_scale",
        tensor_scale: "weight_tensor_scale",
        input_scale: "input_scale",
    };
}

/// What a checkpoint, and the model package that reads it, state about how each projection's
/// weight is stored.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantization {
    /// The scheme of each module a declaration covers, longest module first, so a module nested
    /// in another takes its own entry; the module `""` covers every projection.
    declared: Vec<(String, Scheme)>,
    /// The projections the model encodes at load: a module pattern, `*` standing for any run of
    /// characters, and the encoding its weight takes.
    converted: Vec<(String, Encoding)>,
    /// The spelling of a packed NVFP4 projection's fields.
    fields: Fields,
    /// Each calibrated module's activation tensor scale, by its module path, when the export
    /// states its calibration outside its shards.
    activations: BTreeMap<String, f32>,
}

impl Quantization {
    /// A checkpoint that declares nothing: every projection in its own floating-point type.
    pub const DENSE: Self = Self {
        declared: Vec::new(),
        converted: Vec::new(),
        fields: Fields::UNIFIED,
        activations: BTreeMap::new(),
    };

    /// The declaration `stated`, a checkpoint's `quantization_config`.
    ///
    /// # Errors
    ///
    /// A declaration of another producer than ModelOpt, or of an algorithm, a block or a module
    /// entry no product serves.
    pub fn declared(stated: &Value) -> Result<Self> {
        let fields = object("quantization_config", stated)?;

        match text(&fields, "quantization_config", "quant_method")? {
            "modelopt" => {}
            other => {
                return Err(Error::new(format!(
                    "quantization_config.quant_method names the producer `{other}`; the \
                     declaration read is ModelOpt's (`modelopt`)"
                )));
            }
        }

        let declared = match text(&fields, "quantization_config", "quant_algo")? {
            "MIXED_PRECISION" => {
                let owner = "quantization_config.quantized_layers";
                let layers = object(
                    owner,
                    fields.get("quantized_layers").ok_or_else(|| {
                        Error::new(format!(
                            "a MIXED_PRECISION declaration states each module's algorithm in \
                             `{owner}`, which it lacks"
                        ))
                    })?,
                )?;
                let mut declared = layers
                    .iter()
                    .map(|(module, entry)| {
                        let owner = format!("{owner}.{module}");
                        Ok((module.clone(), algorithm(&owner, &object(&owner, entry)?)?))
                    })
                    .collect::<Result<Vec<_>>>()?;
                declared.sort_by_key(|(module, _)| std::cmp::Reverse(module.len()));
                declared
            }
            _ => vec![(String::new(), algorithm("quantization_config", &fields)?)],
        };

        Ok(Self {
            declared,
            ..Self::DENSE
        })
    }

    /// A dense checkpoint whose projections `modules` names the model encodes at load: each
    /// entry a module pattern, matched against a module's whole path with `*` standing for any
    /// run of characters, and the encoding the module's weight takes.
    pub fn converted(modules: Vec<(String, Encoding)>) -> Self {
        Self {
            converted: modules,
            ..Self::DENSE
        }
    }

    /// A packed NVFP4 export in the spelling `fields`, whose activations' tensor scales
    /// `activations` states by module path: every module it lists is encoded.
    pub fn calibrated(fields: Fields, activations: BTreeMap<String, f32>) -> Self {
        Self {
            declared: activations
                .keys()
                .map(|module| (module.clone(), Scheme::Nvfp4))
                .collect(),
            fields,
            activations,
            converted: Vec::new(),
        }
    }

    /// The scheme of the projection at `module` (a position whose `weight` the projection
    /// reads): a conversion the model states, or the declaration of the longest declared module
    /// that owns it when its shard stores the block scale `weight_scale` beside the weight.
    ///
    /// # Errors
    ///
    /// The base's refusal to say whether the checkpoint holds the block scale.
    pub fn scheme(&self, module: &Weights<'_>) -> Result<Scheme> {
        let path = module.path();
        if let Some((_, encoding)) = self
            .converted
            .iter()
            .find(|(pattern, _)| glob(pattern, path))
        {
            return Ok(Scheme::Converted(*encoding));
        }

        let Some((_, scheme)) = self
            .declared
            .iter()
            .find(|(declared, _)| owns(declared, path))
        else {
            return Ok(Scheme::Dense);
        };
        match module.at(self.fields.block_scale).holds()? {
            true => Ok(*scheme),
            false => Ok(Scheme::Dense),
        }
    }

    /// Rejects a non-empty deployment quantization policy for models that serve only their
    /// checkpoint's own representation.
    pub fn check_own(checkpoint: &evoserve::checkpoint::Checkpoint, model: &str) -> Result<()> {
        let policy = checkpoint.quantization();
        if !policy.is_empty() {
            return Err(Error::new(format!(
                "`quantization = {policy}`: {model} serves its checkpoint's own representation \
                 and takes no quantization policy; drop `quantization`"
            )));
        }
        Ok(())
    }

    /// The spelling of a packed NVFP4 projection's fields.
    pub fn fields(&self) -> Fields {
        self.fields
    }

    /// The activation tensor scale of the module at `path` the export states outside its
    /// shards; `None` when its shard stores it ([`Fields::input_scale`]).
    pub fn activation_scale(&self, path: &str) -> Option<f32> {
        self.activations.get(path).copied()
    }
}

impl Default for Quantization {
    /// A checkpoint that states no `quantization_config`.
    fn default() -> Self {
        Self::DENSE
    }
}

impl<'de> Deserialize<'de> for Quantization {
    /// A `config.json`'s `quantization_config`, normalized as it is read ([`Self::declared`]):
    /// a model's typed config holds the checkpoint's quantization as one of its fields, and a
    /// `null` declares nothing.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Null => Ok(Self::DENSE),
            stated => Self::declared(&stated).map_err(serde::de::Error::custom),
        }
    }
}

/// The scheme of one algorithm a ModelOpt declaration states for the projections it covers.
fn algorithm(owner: &str, fields: &Map<String, Value>) -> Result<Scheme> {
    let group = match fields.get("group_size") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.as_u64().ok_or_else(|| {
            Error::new(format!("{owner}.group_size is {value}, not a block size"))
        })? as usize),
    };

    let scheme = match text(fields, owner, "quant_algo")? {
        "NVFP4" => Scheme::Nvfp4,
        "FP8" => Scheme::Fp8,
        "W4A16_NVFP4" => Scheme::Nvfp4WeightOnly,
        "FP8_PB_WO" => Scheme::Fp8Blocks {
            block: group.unwrap_or(128),
        },
        other => {
            return Err(Error::new(format!(
                "{owner}.quant_algo is `{other}`; the algorithms served are NVFP4, FP8, \
                 W4A16_NVFP4 and FP8_PB_WO"
            )));
        }
    };
    if matches!(scheme, Scheme::Nvfp4 | Scheme::Nvfp4WeightOnly)
        && group.is_some_and(|group| group != crate::ops::NVFP4_BLOCK)
    {
        return Err(Error::new(format!(
            "{owner} states NVFP4 blocks of {} elements; an NVFP4 block scale covers {}",
            group.unwrap_or_default(),
            crate::ops::NVFP4_BLOCK
        )));
    }
    Ok(scheme)
}

/// `value` as the JSON object `owner` names.
fn object(owner: &str, value: &Value) -> Result<Map<String, Value>> {
    value
        .as_object()
        .cloned()
        .ok_or_else(|| Error::new(format!("{owner} is {value}, not an object")))
}

/// The text field `key` of `fields`, the object `owner` names.
fn text<'a>(fields: &'a Map<String, Value>, owner: &str, key: &str) -> Result<&'a str> {
    fields
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(format!("{owner}.{key} is not stated as text")))
}

/// Whether the declared module `declared` owns the module at `path`: the same module or one
/// under it (`mlp.experts` owns `mlp.experts.3.up_proj`); `""` owns every module.
fn owns(declared: &str, path: &str) -> bool {
    declared.is_empty()
        || path
            .strip_prefix(declared)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

/// Whether `text` matches `pattern` whole, `*` in the pattern standing for any run of
/// characters: the first piece anchors the front, the last the back, the middle ones are found
/// in order.
fn glob(pattern: &str, text: &str) -> bool {
    let pieces: Vec<&str> = pattern.split('*').collect();
    let (first, rest) = (pieces[0], &pieces[1..]);
    let Some(mut cursor) = text.strip_prefix(first) else {
        return false;
    };
    let Some((last, middle)) = rest.split_last() else {
        return cursor.is_empty();
    };

    for piece in middle {
        match cursor.find(piece) {
            Some(at) => cursor = &cursor[at + piece.len()..],
            None => return false,
        }
    }
    cursor.len() >= last.len() && cursor.ends_with(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declared_module_owns_the_modules_under_it_and_no_sibling() {
        assert!(owns("model.layers.0.mlp.experts", "model.layers.0.mlp.experts.3.up_proj"));
        assert!(owns("model.layers.0.mlp.experts", "model.layers.0.mlp.experts"));
        assert!(!owns("model.layers.0.mlp.experts", "model.layers.0.mlp.experts_gate"));
        assert!(owns("", "lm_head"));
    }

    #[test]
    fn a_pattern_matches_a_whole_module_path() {
        assert!(glob("blocks.*.attn.to_q", "blocks.12.attn.to_q"));
        assert!(!glob("blocks.*.attn.to_q", "blocks.12.attn.to_q.lora"));
        assert!(glob("*", "anything"));
        assert!(!glob("blocks.1", "blocks.12"));
    }

    #[test]
    fn each_modelopt_algorithm_states_its_scheme_and_others_are_refused() {
        let entry = |value: Value| object("entry", &value).unwrap();
        let cases = [
            (serde_json::json!({"quant_algo": "NVFP4", "group_size": 16}), Scheme::Nvfp4),
            (serde_json::json!({"quant_algo": "FP8"}), Scheme::Fp8),
            (
                serde_json::json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
                Scheme::Nvfp4WeightOnly,
            ),
            (
                serde_json::json!({"quant_algo": "FP8_PB_WO", "group_size": 128}),
                Scheme::Fp8Blocks { block: 128 },
            ),
        ];
        for (stated, scheme) in cases {
            assert_eq!(algorithm("entry", &entry(stated)).unwrap(), scheme);
        }
        assert!(algorithm("entry", &entry(serde_json::json!({"quant_algo": "W4A8_AWQ"}))).is_err());
        assert!(
            algorithm("entry", &entry(serde_json::json!({"quant_algo": "NVFP4", "group_size": 32})))
                .is_err()
        );
    }
}
