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
//! A packed export may also state its activations' calibration outside its shards
//! ([`Quantization::calibrated`]): the model package's own normalization of what its checkpoint
//! states, held in the same record.

use std::collections::BTreeMap;

use hlse::checkpoint::Weights;
use hlse::{Error, Result};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

pub use crate::ops::NVFP4_BLOCK;

/// Largest finite magnitude represented by E2M1 codes.
pub const E2M1_MAX: f64 = 6.0;

/// Largest finite magnitude represented by E4M3 codes.
pub const E4M3_MAX: f64 = 448.0;

/// Schema version read from a packed ModelOpt export's `modelopt_manifest.json`.
const MODELOPT_MANIFEST_SCHEMA: u32 = 1;

/// Expected `numerical_format` entries for static ModelOpt NVFP4 packed exports.
const MODELOPT_NVFP4_FORMAT: [(&str, &str); 6] = [
    ("activation", "a4"),
    ("block_scale", "fp8_e4m3"),
    ("output", "bf16"),
    ("tensor_scale", "fp32"),
    ("values", "e2m1"),
    ("weight", "w4"),
];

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
    /// MXFP4 checkpoint declaration (`quant_method = "mxfp4"`): E2M1 expert stacks under UE8M0
    /// 32-element block scales, with non-expert projections dense.
    Mxfp4,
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
        let fields = json_object("quantization_config", stated)?;

        let declared = match json_text("quantization_config", fields, "quant_method")? {
            "modelopt" => match json_text("quantization_config", fields, "quant_algo")? {
                "MIXED_PRECISION" => {
                    let owner = "quantization_config.quantized_layers";
                    let layers = json_object(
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
                            Ok((
                                module.clone(),
                                algorithm(&owner, json_object(&owner, entry)?)?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    sort_declared(&mut declared);
                    declared
                }
                _ => vec![(String::new(), algorithm("quantization_config", fields)?)],
            },
            "mxfp4" => vec![(String::new(), Scheme::Mxfp4)],
            other => {
                return Err(Error::new(format!(
                    "quantization_config.quant_method names the producer `{other}`; the \
                     declarations read are `modelopt` and `mxfp4`"
                )));
            }
        };

        Ok(Self {
            declared,
            ..Self::DENSE
        })
    }

    /// A packed NVFP4 export in the spelling `fields`, whose activations' tensor scales
    /// `activations` states by module path: every module it lists is encoded.
    pub fn calibrated(fields: Fields, activations: BTreeMap<String, f32>) -> Self {
        let mut declared: Vec<(String, Scheme)> = activations
            .keys()
            .map(|module| (module.clone(), Scheme::Nvfp4))
            .collect();
        sort_declared(&mut declared);
        Self {
            declared,
            fields,
            activations,
        }
    }

    /// The declared scheme of the longest declared module that owns `path`, or [`Scheme::Dense`]
    /// if no declaration covers `path`.
    pub fn declared_scheme(&self, path: &str) -> Scheme {
        self.declared
            .iter()
            .find(|(declared, _)| owns(declared, path))
            .map_or(Scheme::Dense, |(_, scheme)| *scheme)
    }

    /// The scheme of the projection at `module` (a position whose `weight` the projection
    /// reads): the declaration of the longest declared module that owns it when its shard stores
    /// the block scale `weight_scale` beside the weight.
    ///
    /// # Errors
    ///
    /// The base's refusal to say whether the checkpoint holds the block scale.
    pub fn scheme(&self, module: &Weights<'_>) -> Result<Scheme> {
        let scheme = self.declared_scheme(module.path());
        if scheme == Scheme::Dense {
            return Ok(Scheme::Dense);
        }
        match module.at(self.fields.block_scale).holds()? {
            true => Ok(scheme),
            false => Ok(Scheme::Dense),
        }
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
    let group =
        match fields.get("group_size") {
            None | Some(Value::Null) => None,
            Some(value) => Some(value.as_u64().ok_or_else(|| {
                Error::new(format!("{owner}.group_size is {value}, not a block size"))
            })? as usize),
        };

    let scheme = match json_text(owner, fields, "quant_algo")? {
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
        && group.is_some_and(|group| group != NVFP4_BLOCK)
    {
        return Err(Error::new(format!(
            "{owner} states NVFP4 blocks of {} elements; an NVFP4 block scale covers \
             {NVFP4_BLOCK}",
            group.unwrap_or_default()
        )));
    }
    Ok(scheme)
}

/// Maintains the longest-prefix-first invariant on `Quantization::declared` so a nested module
/// always matches before its enclosing prefix.
fn sort_declared(declared: &mut [(String, Scheme)]) {
    declared.sort_by_key(|(module, _)| std::cmp::Reverse(module.len()));
}

/// Returns `value` as a borrowed JSON object named by `owner`.
pub fn json_object<'a>(owner: &str, value: &'a Value) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| Error::new(format!("{owner} must be a JSON object")))
}

/// Returns the non-null JSON field `key` of `fields`, named by `owner`.
pub fn json_member<'a>(
    owner: &str,
    fields: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Value> {
    fields
        .get(key)
        .filter(|value| !value.is_null())
        .ok_or_else(|| Error::new(format!("{owner}.{key} is missing")))
}

/// Returns the string field `key` of `fields`, named by `owner`.
pub fn json_text<'a>(owner: &str, fields: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    json_member(owner, fields, key)?
        .as_str()
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a string")))
}

fn json_u32(owner: &str, fields: &Map<String, Value>, key: &str) -> Result<u32> {
    json_member(owner, fields, key)?
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a non-negative integer")))
}

fn json_bool(owner: &str, fields: &Map<String, Value>, key: &str) -> Result<bool> {
    json_member(owner, fields, key)?
        .as_bool()
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a boolean")))
}

fn json_positive_f64(owner: &str, fields: &Map<String, Value>, key: &str) -> Result<f64> {
    let value = json_member(owner, fields, key)?
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a finite number")))?;
    if value <= 0.0 {
        return Err(Error::new(format!(
            "{owner}.{key} must be finite and positive, got {value}"
        )));
    }
    Ok(value)
}

/// Parses and validates a packed ModelOpt NVFP4 export's `modelopt_manifest.json` (`name` used in
/// diagnostics) and returns each calibrated module's activation tensor scale
/// (`activation_amax / (E2M1_MAX * E4M3_MAX)`).
///
/// # Errors
///
/// An unsupported `schema_version`, unexpected `numerical_format` field or block size, stage
/// `enabled`/`modules` mismatch, non-positive or non-finite scale, duplicate module across stages,
/// or a manifest calibrating no modules.
pub fn modelopt_manifest(name: &str, manifest: &Value) -> Result<BTreeMap<String, f32>> {
    let root = json_object(name, manifest)?;
    let version = json_u32(name, root, "schema_version")?;
    if version != MODELOPT_MANIFEST_SCHEMA {
        return Err(Error::new(format!(
            "{name}.schema_version is {version}, and the manifest read here is version \
             {MODELOPT_MANIFEST_SCHEMA}"
        )));
    }

    let format_owner = format!("{name}.numerical_format");
    let format = json_object(&format_owner, json_member(name, root, "numerical_format")?)?;
    for (key, expected) in MODELOPT_NVFP4_FORMAT {
        let stated = json_text(&format_owner, format, key)?;
        if stated != expected {
            return Err(Error::new(format!(
                "{format_owner}.{key} is `{stated}`, and a packed NVFP4 export states \
                 `{expected}`"
            )));
        }
    }
    let block = json_u32(&format_owner, format, "block_size")? as usize;
    if block != NVFP4_BLOCK {
        return Err(Error::new(format!(
            "{format_owner}.block_size is {block}, and an NVFP4 block scale covers {NVFP4_BLOCK} \
             elements"
        )));
    }
    if let Some(unknown) = format.keys().find(|key| {
        key.as_str() != "block_size" && !MODELOPT_NVFP4_FORMAT.iter().any(|(known, _)| known == key)
    }) {
        return Err(Error::new(format!(
            "{format_owner}.{unknown} is not a field of the static NVFP4 format this reader reads"
        )));
    }

    let stages = json_object(
        &format!("{name}.components"),
        json_member(name, root, "components")?,
    )?;
    let mut scales = BTreeMap::new();
    for (stage_name, stage_val) in stages {
        let stage_owner = format!("{name}.components.{stage_name}");
        let stage = json_object(&stage_owner, stage_val)?;
        let enabled = json_bool(&stage_owner, stage, "enabled")?;
        let modules_owner = format!("{stage_owner}.modules");
        let modules = json_object(&modules_owner, json_member(&stage_owner, stage, "modules")?)?;

        if enabled && modules.is_empty() {
            return Err(Error::new(format!(
                "{modules_owner} lists no module, and the stage is enabled"
            )));
        }
        if !enabled && !modules.is_empty() {
            return Err(Error::new(format!(
                "{modules_owner} lists {} calibrated modules, and the stage is not enabled",
                modules.len()
            )));
        }

        for (path, entry_val) in modules {
            let entry_owner = format!("{modules_owner}.{path}");
            let entry = json_object(&entry_owner, entry_val)?;
            let amax = json_positive_f64(&entry_owner, entry, "activation_amax")?;
            let scale = (amax / (E2M1_MAX * E4M3_MAX)) as f32;
            if !(scale.is_finite() && scale > 0.0) {
                return Err(Error::new(format!(
                    "{entry_owner}.activation_amax is {amax}, whose tensor scale is not a \
                     positive FP32 number"
                )));
            }
            if scales.insert(path.clone(), scale).is_some() {
                return Err(Error::new(format!(
                    "{modules_owner}.{path} is listed under two stages, and a module is \
                     calibrated once"
                )));
            }
        }
    }

    if scales.is_empty() {
        return Err(Error::new(format!(
            "{name}.components calibrates no module"
        )));
    }
    Ok(scales)
}

/// Whether the declared module `declared` owns the module at `path`: the same module or one
/// under it (`mlp.experts` owns `mlp.experts.3.up_proj`); `""` owns every module.
fn owns(declared: &str, path: &str) -> bool {
    declared.is_empty()
        || path
            .strip_prefix(declared)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declared_module_owns_the_modules_under_it_and_no_sibling() {
        assert!(owns(
            "model.layers.0.mlp.experts",
            "model.layers.0.mlp.experts.3.up_proj"
        ));
        assert!(owns(
            "model.layers.0.mlp.experts",
            "model.layers.0.mlp.experts"
        ));
        assert!(!owns(
            "model.layers.0.mlp.experts",
            "model.layers.0.mlp.experts_gate"
        ));
        assert!(owns("", "lm_head"));
    }

    #[test]
    fn each_modelopt_algorithm_states_its_scheme_and_others_are_refused() {
        let cases = [
            (
                serde_json::json!({"quant_algo": "NVFP4", "group_size": 16}),
                Scheme::Nvfp4,
            ),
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
            let fields = json_object("entry", &stated).unwrap();
            assert_eq!(algorithm("entry", fields).unwrap(), scheme);
        }
        let awq = serde_json::json!({"quant_algo": "W4A8_AWQ"});
        assert!(algorithm("entry", json_object("entry", &awq).unwrap()).is_err());
        let bad_group = serde_json::json!({"quant_algo": "NVFP4", "group_size": 32});
        assert!(algorithm("entry", json_object("entry", &bad_group).unwrap()).is_err());
    }

    #[test]
    fn calibrated_and_mixed_precision_preserve_longest_prefix_first_invariant() {
        // Mixed precision: child module must win over its parent prefix.
        let mixed = Quantization::declared(&serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp": {"quant_algo": "FP8"},
                "model.layers.0.mlp.experts.0.up_proj": {"quant_algo": "NVFP4", "group_size": 16},
            }
        }))
        .unwrap();
        assert_eq!(
            mixed.declared_scheme("model.layers.0.mlp.experts.0.up_proj"),
            Scheme::Nvfp4
        );
        assert_eq!(
            mixed.declared_scheme("model.layers.0.mlp.gate"),
            Scheme::Fp8
        );

        // Calibrated: BTreeMap yields shorter prefix before nested path lexicographically;
        // `Quantization::calibrated` must re-sort longest-prefix-first.
        let mut activations = BTreeMap::new();
        activations.insert("model.layers.0".to_owned(), 1.0);
        activations.insert("model.layers.0.mlp.experts.0.up_proj".to_owned(), 2.0);
        activations.insert("model.layers.0.mlp".to_owned(), 1.5);
        let calibrated = Quantization::calibrated(Fields::PACKED, activations);
        let lengths: Vec<usize> = calibrated.declared.iter().map(|(m, _)| m.len()).collect();
        assert!(
            lengths.windows(2).all(|pair| pair[0] >= pair[1]),
            "expected descending prefix lengths, got {lengths:?}"
        );
        assert_eq!(
            calibrated
                .declared
                .iter()
                .find(|(m, _)| owns(m, "model.layers.0.mlp.experts.0.up_proj"))
                .map(|(m, _)| m.as_str()),
            Some("model.layers.0.mlp.experts.0.up_proj")
        );
    }

    #[test]
    fn mxfp4_declaration_and_modelopt_manifest_parse_cleanly() {
        let mxfp4 = Quantization::declared(&serde_json::json!({"quant_method": "mxfp4"})).unwrap();
        assert_eq!(mxfp4.declared_scheme(""), Scheme::Mxfp4);
        assert_eq!(
            mxfp4.declared_scheme("layers.1.feed_forward"),
            Scheme::Mxfp4
        );

        let manifest = serde_json::json!({
            "schema_version": 1,
            "numerical_format": {
                "activation": "a4",
                "block_scale": "fp8_e4m3",
                "block_size": 16,
                "output": "bf16",
                "tensor_scale": "fp32",
                "values": "e2m1",
                "weight": "w4",
            },
            "components": {
                "denoiser": {
                    "enabled": true,
                    "modules": {
                        "denoiser.mlp.down": {"activation_amax": 2688.0}
                    }
                },
                "text_encoder": {
                    "enabled": false,
                    "modules": {}
                }
            }
        });
        let scales = modelopt_manifest("modelopt_manifest.json", &manifest).unwrap();
        assert_eq!(scales.get("denoiser.mlp.down"), Some(&1.0));

        // Duplicate module across stages is rejected.
        let duplicate = serde_json::json!({
            "schema_version": 1,
            "numerical_format": manifest["numerical_format"],
            "components": {
                "a": {"enabled": true, "modules": {"m": {"activation_amax": 2688.0}}},
                "b": {"enabled": true, "modules": {"m": {"activation_amax": 2688.0}}},
            }
        });
        assert!(modelopt_manifest("modelopt_manifest.json", &duplicate).is_err());

        // Enabled stage with no modules is rejected.
        let empty_enabled = serde_json::json!({
            "schema_version": 1,
            "numerical_format": manifest["numerical_format"],
            "components": {
                "a": {"enabled": true, "modules": {}},
            }
        });
        assert!(modelopt_manifest("modelopt_manifest.json", &empty_enabled).is_err());
    }
}
