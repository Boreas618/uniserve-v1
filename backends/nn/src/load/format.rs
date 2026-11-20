//! What a calibrated checkpoint declares about its own numeric representation, and the method
//! each module reads a weight with.
//!
//! A quantized checkpoint states it in its metadata, not in its tensors: `config.json`'s
//! `quantization_config`, whose `quant_method` names the producer whose schema the rest of the
//! object follows. [`Declaration::read`] is the one place it is read, and it reads one
//! producer's schema in that producer's spelling: ModelOpt's (`modelopt`). Another producer, or
//! an algorithm no operator of this build serves, is refused by name before any tensor is read.
//!
//! ## The shard decides
//!
//! A declaration states what a calibration intended; the shards state what it did. The two can
//! differ — an exclusion list that names a module the export then packed, or a declaration that
//! quantizes a vocabulary matrix the shard holds in BF16 — and the tensor is the fact.
//! [`Declaration::resolve`] reads the shard headers once and records which weights they store
//! packed (a `weight_scale` beside the weight) into a [`Representation`], the one record
//! [`Representation::scheme`] reads.
//!
//! ## Mixed precision
//!
//! A ModelOpt `MIXED_PRECISION` export states one algorithm per module (`quantized_layers`), and
//! each packed weight takes the scheme its module states: per-tensor FP8 ([`Scheme::Fp8`]) or
//! NVFP4 with encoded activations ([`Scheme::Nvfp4`]).
//!
//! ## Weight-only representations
//!
//! A weight-only export encodes its weights and keeps its activations in 16 bits: NVFP4 weights
//! (ModelOpt's `W4A16_NVFP4`, [`Scheme::Nvfp4WeightOnly`]: the same four fields as a calibrated
//! NVFP4 projection, its activation scale unread) and FP8 weights scaled per block (ModelOpt's
//! `FP8_PB_WO`, [`Scheme::Fp8BlockWeightOnly`]: an E4M3 `weight` and an FP32 `weight_scale` of
//! one entry per block of the matrix). Their products decode the stored weight tile by tile
//! inside the product (`ops::dequant`); no dense matrix is made of them. The `fp8` producer's
//! block-scaled checkpoints (a `weight_scale_inv` beside a weight) are refused: their
//! declaration is another producer's, read under other names.
//!
//! ## The method follows the module
//!
//! There is no table of roles: a module asks for its weight through its
//! [`VarBuilder`](crate::VarBuilder), and the module's type decides what a packed weight means. A
//! `Linear` reads an NVFP4 weight as an activation encoder and a packed
//! product, and an FP8 weight as a product that encodes its activations by their static scale.
//! Every other packed tensor reaching a module is refused by name instead of being read as a
//! matrix.
//!
//! ## The spelling and the activation scales
//!
//! A calibrated NVFP4 projection is four fields (packed values, block scales, a tensor scale and
//! the activation's tensor scale), and two things about them are the export's and not the
//! format's: the names of the fields ([`Nvfp4Names`]) and where the activation's scale is
//! stated. A ModelOpt unified checkpoint states both in its tensors ([`UNIFIED_EXPORT`], an
//! `input_scale` beside each weight). A packed export of a diffusers pipeline states its
//! calibration in a manifest ([`ModeloptManifest`]): its fields are in the manifest export's
//! spelling ([`ModeloptManifest::NAMES`]) and each module's activation scale is the manifest's.
//! A declaration holds both facts, and every module that reads packed fields reads them by the
//! representation its loader resolved ([`Representation::names`],
//! [`Representation::activation_scale`]).
//!
//! ## The deployment's policy
//!
//! A deployment states its precision as a policy (`quantization`: a mode and selections by
//! module), which each family interprets against what its checkpoint declares when it opens
//! it ([`crate::family`]). A family that states no mode and no selection serves the checkpoint's
//! own representation and refuses any other policy ([`own_representation`]).
//!
//! A family that converts a dense checkpoint's modules states the projections it converts in
//! the declaration of their stage ([`Declaration::converted`]): each named projection's weight is
//! read as [`Scheme::DynamicFp8`] or [`Scheme::DynamicNvfp4`], encoded once at load from the
//! checkpoint's own values under the whole tensor's largest magnitude ([`dynamic`]), and its
//! product encodes each activation at a scale measured from that activation on every call
//! ([`ops::dynamic_scale`]). Every other tensor of the stage, the projection's bias included,
//! stays dense, and a module that reads a converted weight with no encoded form is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use ops::fp4::BLOCK_ELEMENTS;
use ops::fp8::E4M3_MAX;
use serde_json::{Map, Value};

use proto::config::Quantization;

use super::checkpoint::Checkpoint;
use crate::error::{Error, Result};

/// One JSON object of a checkpoint configuration, and the document it was read from.
#[derive(Clone, Debug)]
struct Fields<'a> {
    owner: String,
    values: &'a Map<String, Value>,
}

impl<'a> Fields<'a> {
    fn of(owner: impl Into<String>, value: &'a Value) -> Result<Self> {
        let owner = owner.into();
        match value.as_object() {
            Some(values) => Ok(Self { owner, values }),
            None => Err(Error::config(owner, "", "must be a JSON object")),
        }
    }

    fn owner(&self) -> &str {
        &self.owner
    }

    fn keys(&self) -> impl Iterator<Item = &'a str> + use<'a> {
        self.values.keys().map(String::as_str)
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.values.get(key).filter(|value| !value.is_null())
    }

    fn refuse(&self, key: &str, problem: impl Into<String>) -> Error {
        Error::config(self.owner.clone(), key, problem)
    }

    fn member(&self, key: &str) -> Result<&'a Value> {
        self.get(key).ok_or_else(|| self.refuse(key, "is missing"))
    }

    fn object(&self, key: &str) -> Result<Fields<'a>> {
        Fields::of(format!("{}.{key}", self.owner), self.member(key)?)
    }

    fn count(&self, key: &str) -> Result<u32> {
        let value = self.index(key)?;
        if value == 0 {
            return Err(self.refuse(key, "must be a positive integer, got 0"));
        }
        Ok(value)
    }

    fn index(&self, key: &str) -> Result<u32> {
        self.member(key)?
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| self.refuse(key, "must be a non-negative integer"))
    }

    fn optional_index(&self, key: &str) -> Result<Option<u32>> {
        if self.get(key).is_some() {
            self.index(key).map(Some)
        } else {
            Ok(None)
        }
    }

    fn positive(&self, key: &str) -> Result<f64> {
        let value = self
            .member(key)?
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| self.refuse(key, "must be a finite number"))?;
        if value <= 0.0 {
            return Err(self.refuse(key, format!("must be finite and positive, got {value}")));
        }
        Ok(value)
    }

    fn text(&self, key: &str) -> Result<&'a str> {
        self.member(key)?
            .as_str()
            .ok_or_else(|| self.refuse(key, "must be a string"))
    }

    fn flag(&self, key: &str) -> Result<bool> {
        self.member(key)?
            .as_bool()
            .ok_or_else(|| self.refuse(key, "must be a boolean"))
    }
}

/// The suffix one export spells each field of a calibrated NVFP4 projection with.
///
/// A calibrated checkpoint states a projection's fields as four tensor names that differ only in
/// their suffix, and the suffix set is a property of the export, not of the format: two
/// calibration runs of the same model written by different toolchains name the same three
/// numbers differently. The loader is told which vocabulary its checkpoint speaks, because
/// reading it as the other one would either fail or accept a half-converted checkpoint whose
/// plain `weight` is a BF16 matrix beside a `weight_scale` nothing normalizes.
///
/// The two constructors are the export shapes this tree meets. **`weight_scale` is the same name
/// in both and means the same thing**, the K16 block scales, so the two disagree about the
/// packed values and the per-tensor scale only. The per-tensor scale is `weight_scale_2` in the
/// vLLM spelling and `weight_tensor_scale` in the diffusers one. An export that keeps its
/// calibration in a manifest stores no tensor under [`Nvfp4Names::input_scale`]: its activation
/// scales are the manifest's ([`ModeloptManifest`](super::ModeloptManifest)), and a projection
/// that reads the tensor of an export without one is refused under this vocabulary and not as a
/// missing name.
///
/// A checkpoint's spelling is its producer schema's: [`UNIFIED_EXPORT`](super::UNIFIED_EXPORT)
/// for a ModelOpt unified checkpoint and [`ModeloptManifest::NAMES`](super::ModeloptManifest::NAMES)
/// for a packed export calibrated by its manifest. Every module that reads packed fields takes it
/// from the representation its loader resolved ([`Representation::names`](super::Representation::names)).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Nvfp4Names {
    /// What this vocabulary is called, in refusals: the export that writes it.
    pub export: &'static str,
    /// The packed E2M1 values, two codes a byte.
    pub values: &'static str,
    /// The K16 block scales, one byte each in `F8_E4M3` or `U8`.
    pub block_scale: &'static str,
    /// The per-tensor scale the block scales are normalized against.
    pub tensor_scale: &'static str,
    /// The calibration's activation scale, when the export states one.
    pub input_scale: &'static str,
}

impl fmt::Display for Nvfp4Names {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} (`{}`, `{}`, `{}`)",
            self.export, self.values, self.block_scale, self.tensor_scale
        )
    }
}

/// The spelling of a ModelOpt unified checkpoint's calibrated NVFP4 projection: the four fields
/// are tensors beside each other under the projection's module, the activation scale among
/// them.
pub const UNIFIED_EXPORT: Nvfp4Names = Nvfp4Names {
    export: "a ModelOpt unified checkpoint",
    values: "weight",
    block_scale: "weight_scale",
    tensor_scale: "weight_scale_2",
    input_scale: "input_scale",
};

/// How one weight is stored, and so how the module that owns it reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scheme {
    /// The checkpoint's own floating-point representation.
    Dense,
    /// ModelOpt NVFP4: packed E2M1 values, K16 block scales in `F8_E4M3`, one tensor scale and
    /// the calibration's activation scale, under the names of the export's spelling
    /// ([`Nvfp4Names`]).
    Nvfp4,
    /// ModelOpt per-tensor FP8: `weight` in `F8_E4M3`, one `weight_scale` and the static
    /// `input_scale` the activations are encoded by.
    Fp8,
    /// A dense weight the deployment's policy converts at load into per-tensor FP8: the E4M3
    /// values `e4m3(x · 448 / amax_w)` under the whole checkpoint tensor's largest magnitude
    /// `amax_w`. Its product encodes each activation at a scale measured from that activation
    /// on every call.
    DynamicFp8,
    /// A dense weight converted at load into NVFP4: packed E2M1 codes and an E4M3 scale per
    /// sixteen elements under the tensor scale `amax_w / (6 · 448)`, as a calibrated export
    /// stores them. Its product encodes each activation into NVFP4 at a scale measured from
    /// that activation on every call.
    DynamicNvfp4,
    /// ModelOpt `W4A16_NVFP4`: an NVFP4 weight's packed values, block scales and tensor scale
    /// under 16-bit activations, which its product reads as they are and multiplies with the
    /// decoded weight; the export's activation scale is not read.
    Nvfp4WeightOnly,
    /// ModelOpt `FP8_PB_WO`: `weight` in `F8_E4M3` and `weight_scale` in F32, one scale per
    /// block of the matrix (the blocks' extents are the two tables' ratio), under 16-bit
    /// activations that its product multiplies with the decoded weight.
    Fp8BlockWeightOnly,
}

/// What a checkpoint declares about the representation of its weights, before its shards are
/// consulted.
#[derive(Clone, PartialEq, Debug)]
pub struct Declaration {
    /// The scheme the calibration applies to the linear projections it packs; [`Scheme::Dense`]
    /// for a checkpoint that packs nothing and for a mixed export, whose modules state their
    /// own.
    scheme: Scheme,
    /// A mixed-precision export's scheme per module, longest name first; `None` when one scheme
    /// covers every packed weight.
    layers: Option<Vec<(String, Scheme)>>,
    /// The spelling the export writes a calibrated NVFP4 projection's fields in.
    names: Nvfp4Names,
    /// Each calibrated module's activation tensor scale, by the module's name in the checkpoint,
    /// when the export states its calibration in a manifest; `None` when each packed weight
    /// stores its activation scale beside it.
    activations: Option<BTreeMap<String, f32>>,
    /// The projections of a dense checkpoint converted at load: a module pattern and the scheme
    /// the module's `weight` takes, [`Scheme::DynamicFp8`] or [`Scheme::DynamicNvfp4`].
    converted: Vec<(String, Scheme)>,
}

impl Declaration {
    /// A checkpoint that declares nothing: every weight is in its own dtype.
    pub fn dense() -> Self {
        Self {
            scheme: Scheme::Dense,
            layers: None,
            names: UNIFIED_EXPORT,
            activations: None,
            converted: Vec::new(),
        }
    }

    /// A dense checkpoint whose projections `modules` names are converted at load.
    ///
    /// Each entry is a module pattern, in which `*` stands for any run of characters and which
    /// matches a module's whole name, with the scheme the module's `weight` is read in:
    /// [`Scheme::DynamicFp8`] or [`Scheme::DynamicNvfp4`]. A module no pattern names, and every
    /// tensor of a named module but its `weight`, stays dense.
    ///
    /// # Errors
    ///
    /// When an entry states another scheme: the others are what a checkpoint's shards state, not
    /// a conversion.
    pub fn converted(modules: Vec<(String, Scheme)>) -> Result<Self> {
        if let Some((module, scheme)) = modules
            .iter()
            .find(|(_, scheme)| !matches!(scheme, Scheme::DynamicFp8 | Scheme::DynamicNvfp4))
        {
            return Err(refuse(
                module,
                format!("{scheme:?} is a checkpoint's representation, not a conversion at load"),
            ));
        }

        Ok(Self {
            converted: modules,
            ..Self::dense()
        })
    }

    /// Read the declaration of `checkpoint`: `config.json`'s `quantization_config`, whose
    /// `quant_method` names the producer whose schema the rest of the object follows.
    ///
    /// A checkpoint that states no `quantization_config` is [`Self::dense`]: the absence of a
    /// declaration is a statement about the checkpoint (nothing was quantized), not a gap to
    /// fill with a guess. The producer served is ModelOpt (`quant_method: modelopt`), read in
    /// its own spelling ([`modelopt_config`]); every other producer is refused by name, because
    /// its fields would be read under names that mean something else.
    ///
    /// # Errors
    ///
    /// When the declaration names another producer, or states an algorithm, a group or a
    /// per-module algorithm this library does not serve.
    pub fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let Some(config) = checkpoint.sidecar("config.json")? else {
            return Ok(Self::dense());
        };
        let Some(stated) = config
            .get("quantization_config")
            .filter(|value| !value.is_null())
        else {
            return Ok(Self::dense());
        };

        let fields = Fields::of("config.json.quantization_config", stated)?;
        match fields.text("quant_method")? {
            "modelopt" => modelopt_config(&fields),
            other => Err(fields.refuse(
                "quant_method",
                format!(
                    "names the producer `{other}`; this build reads ModelOpt's declaration \
                     (`modelopt`), and another producer's fields would be read under names that \
                     mean something else"
                ),
            )),
        }
    }

    /// This declaration with every weight's packing taken from what `checkpoint`'s shards hold:
    /// a weight is packed when its shard stores the block scale (`weight_scale`) beside it.
    ///
    /// Both spellings name the block scales `weight_scale`, so a packed module's weight is
    /// `<module>.weight` under either, whichever tensor holds its values.
    ///
    /// # Errors
    ///
    /// When a shard stores the `fp8` producer's block-scaled FP8 (a `weight_scale_inv` beside a
    /// weight), whose declaration this build does not read, or a manifest calibrates a module
    /// whose shard stores no packed weight: the export states an activation scale for a product
    /// the checkpoint cannot compute encoded.
    pub fn resolve(&self, checkpoint: &Checkpoint) -> Result<Representation> {
        let beside = |suffix: &'static str| -> BTreeSet<String> {
            checkpoint
                .names()
                .filter_map(|name| name.strip_suffix(suffix))
                .filter(|weight| weight.ends_with("weight"))
                .map(str::to_owned)
                .collect()
        };

        if let Some(weight) = beside("_scale_inv").into_iter().next() {
            return Err(Error::weight(
                &weight,
                "is stored block-scaled under the `fp8` producer's names (a `weight_scale_inv` \
                 beside it); this build reads ModelOpt's block-scaled FP8 (`FP8_PB_WO`, a \
                 `weight_scale` table beside the weight)",
            ));
        }

        let packed = if self.scheme == Scheme::Dense && self.layers.is_none() {
            BTreeSet::new()
        } else {
            beside("_scale")
        };
        for module in self.activations.iter().flat_map(BTreeMap::keys) {
            if !packed.contains(&format!("{module}.weight")) {
                return Err(Error::weight(
                    &format!("{module}.{}", self.names.values),
                    format!(
                        "the export's manifest calibrates the activations of `{module}`, and the \
                         checkpoint stores no packed weight for it (no `{module}.{}`)",
                        self.names.block_scale
                    ),
                ));
            }
        }

        Ok(Representation {
            declaration: self.clone(),
            packed,
        })
    }

    /// Whether any weight is declared packed with encoded activations: whether the encoded
    /// kernels are the ones that run.
    pub fn is_encoded(&self) -> bool {
        self.scheme == Scheme::Nvfp4
            || self
                .layers
                .iter()
                .flatten()
                .any(|(_, scheme)| *scheme == Scheme::Nvfp4)
    }

    /// The calibrated activation tensor scale of `module`, a module's name in the checkpoint,
    /// when the export states its calibration in a manifest. `None` says the scale is the
    /// tensor the export's spelling names beside the module's weight
    /// ([`Nvfp4Names::input_scale`]).
    ///
    /// # Errors
    ///
    /// When a manifest calibrates the checkpoint and lists nothing for `module`: a packed
    /// projection it does not calibrate has no scale to encode its activations by.
    pub fn activation_scale(&self, module: &str) -> Result<Option<f32>> {
        let Some(activations) = &self.activations else {
            return Ok(None);
        };

        activations.get(module).copied().map(Some).ok_or_else(|| {
            Error::config(
                ModeloptManifest::FILE,
                module,
                "is stored packed, and the manifest lists no calibration that names it: its \
                 activations have no tensor scale to be encoded by",
            )
        })
    }
}

/// A declaration resolved against the shards of the checkpoint it describes: how each weight
/// is stored, the one record a module's weight is read by.
///
/// The declaration states what a calibration intended and the shards what it did: an
/// exclusion list may name a module the export then packed, or a declaration may quantize a
/// matrix the shard holds in BF16, and the tensor is the fact. [`Declaration::resolve`] reads
/// the shard headers once, and [`Self::scheme`] reads only what it recorded.
#[derive(Clone, PartialEq, Debug)]
pub struct Representation {
    /// What the checkpoint declares.
    declaration: Declaration,
    /// The weights whose shards store a block scale beside them.
    packed: BTreeSet<String>,
}

impl Representation {
    /// The representation of a checkpoint that declares nothing and packs nothing.
    pub fn dense() -> Self {
        Self {
            declaration: Declaration::dense(),
            packed: BTreeSet::new(),
        }
    }

    /// How the checkpoint stores `weight`, a weight's full checkpoint name.
    pub fn scheme(&self, weight: &str) -> Scheme {
        let declaration = &self.declaration;
        let packed = self.packed.contains(weight);

        if let Some(layers) = &declaration.layers {
            // A mixed export: a weight its shard stores packed takes its module's scheme.
            if !packed {
                return Scheme::Dense;
            }
            return layers
                .iter()
                .find(|(module, _)| owns(module, weight))
                .map_or(Scheme::Dense, |(_, scheme)| *scheme);
        }
        if declaration.scheme == Scheme::Dense {
            return declaration.conversion(weight).unwrap_or(Scheme::Dense);
        }
        if packed {
            declaration.scheme
        } else {
            Scheme::Dense
        }
    }

    /// The spelling the checkpoint's calibrated NVFP4 fields are read in.
    pub fn names(&self) -> Nvfp4Names {
        self.declaration.names
    }

    /// The calibrated activation tensor scale of `module` ([`Declaration::activation_scale`]).
    ///
    /// # Errors
    ///
    /// As [`Declaration::activation_scale`].
    pub fn activation_scale(&self, module: &str) -> Result<Option<f32>> {
        self.declaration.activation_scale(module)
    }
}

impl Declaration {
    /// The scheme a dense checkpoint's `weight` is converted to at load, when a pattern of
    /// [`Self::converted`] names the module whose `weight` it is; `None` for a weight the
    /// declaration converts nothing of.
    pub fn conversion(&self, weight: &str) -> Option<Scheme> {
        let module = weight.strip_suffix(".weight")?;

        self.converted
            .iter()
            .find(|(pattern, _)| glob(pattern, module))
            .map(|(_, scheme)| *scheme)
    }
}

/// Refuses a precision policy for `family`, a family that states no precision mode and no
/// module selection, naming the family and the policy.
///
/// Such a family serves every checkpoint in the representation the checkpoint states: its own
/// element type, or the quantization its export declares ([`Declaration::read`]). An empty
/// policy selects exactly that and is accepted; any other would be ignored by the load, so it is
/// refused instead.
///
/// # Errors
///
/// [`Error::Unsupported`] when `policy` states a mode or a module selection.
pub fn own_representation(family: &str, policy: &Quantization) -> Result<()> {
    if policy.is_empty() {
        return Ok(());
    }

    Err(Error::Unsupported(format!(
        "`quantization = {policy}`: the {family} family states no precision mode and no module \
         selection; it serves each checkpoint in the checkpoint's own representation (an NVFP4 \
         or FP8 export as its quantization declaration states), so leave `quantization` empty \
         and serve the export of the precision wanted"
    )))
}

/// Whether the module `module` owns `weight`, a weight's full checkpoint name: the weight is a
/// leaf of the module or of a module under it (`mlp.experts` owns `mlp.experts.3.up_proj.weight`).
fn owns(module: &str, weight: &str) -> bool {
    weight
        .strip_prefix(module)
        .is_some_and(|rest| rest.starts_with('.'))
}

/// The scheme of one algorithm ModelOpt's declaration states for the projections it covers,
/// the whole checkpoint's (`quant_algo`) or one module's (a `quantized_layers` entry), refused
/// when no operator of this build serves it.
///
/// Served are NVFP4 with encoded activations (`NVFP4`, over blocks of sixteen), per-tensor FP8
/// (`FP8`), and the two weight-only algorithms: NVFP4 weights under 16-bit activations
/// (`W4A16_NVFP4`, over blocks of sixteen) and FP8 weights scaled per block (`FP8_PB_WO`).
fn algorithm_scheme(owner: &str, module: &str, fields: &Fields<'_>) -> Result<Scheme> {
    let scheme = match fields.text("quant_algo")? {
        "FP8" => Scheme::Fp8,
        "NVFP4" => Scheme::Nvfp4,
        "W4A16_NVFP4" => Scheme::Nvfp4WeightOnly,
        "FP8_PB_WO" => Scheme::Fp8BlockWeightOnly,
        other => {
            return Err(refuse(
                owner,
                format!(
                    "states `{other}` for {module}; the algorithms served are NVFP4, FP8, \
                     W4A16_NVFP4 and FP8_PB_WO, and loading `{other}` as one of them would read \
                     its storage under the wrong names"
                ),
            ));
        }
    };

    if matches!(scheme, Scheme::Nvfp4 | Scheme::Nvfp4WeightOnly)
        && let Some(group) = fields.optional_index("group_size")?
        && group != 16
    {
        return Err(refuse(
            owner,
            format!("states NVFP4 blocks of {group} for {module}; NVFP4 blocks are sixteen"),
        ));
    }
    Ok(scheme)
}

/// A refusal of `what` a declaration states.
fn refuse(what: &str, problem: impl Into<String>) -> Error {
    Error::Config {
        owner: what.to_owned(),
        field: String::new(),
        problem: problem.into(),
    }
}

/// The declaration a ModelOpt unified checkpoint's `quantization_config` states.
///
/// ModelOpt's schema there: `quant_algo` names the algorithm of every packed projection, or
/// `MIXED_PRECISION` with `quantized_layers` stating one per module (each entry its own
/// `quant_algo` and, for NVFP4, `group_size`). The other fields ModelOpt writes describe what
/// the shards then state (`ignore`, the modules left dense; `config_groups`, a summary of the
/// algorithms) or the key/value cache's calibration (`kv_cache_scheme`), which a deployment's
/// cache type decides; the packing is the shards' ([`Declaration::resolve`]), so no load reads
/// them.
///
/// # Errors
///
/// When the algorithm, or a module's, is not served, or a mixed export states no module.
fn modelopt_config(fields: &Fields<'_>) -> Result<Declaration> {
    let owner = fields.owner();

    let (scheme, layers) = match fields.text("quant_algo")? {
        "MIXED_PRECISION" => {
            let map = fields.object("quantized_layers")?;
            let mut layers = Vec::new();
            for module in map.keys() {
                layers.push((
                    module.to_owned(),
                    algorithm_scheme(map.owner(), module, &map.object(module)?)?,
                ));
            }
            if layers.is_empty() {
                return Err(refuse(
                    owner,
                    "declares MIXED_PRECISION and no `quantized_layers`: a mixed export states \
                     each module's algorithm",
                ));
            }

            // The longest module first, so a module nested in another takes its own entry.
            layers.sort_by_key(|(module, _)| std::cmp::Reverse(module.len()));
            (Scheme::Dense, Some(layers))
        }
        _ => (
            algorithm_scheme(owner, "every packed projection", fields)?,
            None,
        ),
    };

    Ok(Declaration {
        scheme,
        layers,
        ..Declaration::dense()
    })
}

/// Whether `text` matches `pattern` whole, `*` in the pattern standing for any run of characters.
///
/// The pattern is split on `*` and its pieces taken in order: the first piece anchors the front,
/// the last anchors the back, and the middle pieces are found in sequence. A pattern without `*`
/// matches only itself.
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

/// The manifest version this reader reads.
const SCHEMA_VERSION: u32 = 1;

/// The key the manifest lists its pipeline stages under.
const STAGES: &str = "components";

/// The representation a packed export states under `numerical_format`, beside its block size:
/// static NVFP4 weights and activations (`w4`, `a4`) of E2M1 values under E4M3 block scales and
/// an FP32 tensor scale. Another value under any of these names is another quantization stored
/// under the same tensor names.
const NUMERICAL_FORMAT: [(&str, &str); 6] = [
    ("activation", "a4"),
    ("block_scale", "fp8_e4m3"),
    ("output", "bf16"),
    ("tensor_scale", "fp32"),
    ("values", "e2m1"),
    ("weight", "w4"),
];

/// The largest magnitude an E2M1 code states.
const E2M1_MAX: f64 = 6.0;

/// The calibration a packed ModelOpt export states in its `modelopt_manifest.json`.
#[derive(Clone, PartialEq, Debug)]
pub struct ModeloptManifest {
    /// Each calibrated module's activation tensor scale, by the path the manifest lists the
    /// module under.
    activations: BTreeMap<String, f32>,
}

impl ModeloptManifest {
    /// The manifest's file, at the root of the export.
    pub const FILE: &'static str = "modelopt_manifest.json";

    /// The spelling a packed export calibrated by its manifest writes each projection's fields
    /// in: the packed values `weight_packed`, the block scales `weight_scale` and the tensor
    /// scale `weight_tensor_scale`, with no activation scale beside them (it is the manifest's).
    /// A packed projection keeps the `bias` its module states, in the stage's own
    /// floating-point type.
    pub const NAMES: Nvfp4Names = Nvfp4Names {
        export: "a ModelOpt packed export",
        values: "weight_packed",
        block_scale: "weight_scale",
        tensor_scale: "weight_tensor_scale",
        input_scale: "input_scale",
    };

    /// The manifest `value` states.
    ///
    /// # Errors
    ///
    /// [`Error::Config`](crate::Error::Config) naming the field when the manifest is another
    /// version, states another numerical format than static NVFP4 over sixteen-element blocks,
    /// lists a stage whose `enabled` and `modules` disagree (an enabled stage with no module,
    /// or modules under a stage that is not enabled), lists a module without a positive finite
    /// `activation_amax` or under two stages, or calibrates no module at all.
    pub fn parse(value: &Value) -> Result<Self> {
        let manifest = Fields::of(Self::FILE, value)?;

        let version = manifest.index("schema_version")?;
        if version != SCHEMA_VERSION {
            return Err(manifest.refuse(
                "schema_version",
                format!("is {version}, and the manifest read here is version {SCHEMA_VERSION}"),
            ));
        }
        numerical_format(&manifest.object("numerical_format")?)?;

        let stages = manifest.object(STAGES)?;
        let mut activations = BTreeMap::new();

        for name in stages.keys() {
            let stage = stages.object(name)?;
            let enabled = stage.flag("enabled")?;
            let modules = stage.object("modules")?;

            // A stage is calibrated exactly when it lists modules: either statement alone is a
            // manifest whose export cannot be told from a half-written one.
            let listed = modules.keys().count();
            if enabled && listed == 0 {
                return Err(stage.refuse(
                    "modules",
                    "lists no module, and the stage is enabled: a calibrated stage states each \
                     module's activation scale",
                ));
            }
            if !enabled && listed > 0 {
                return Err(stage.refuse(
                    "modules",
                    format!("lists {listed} calibrated modules, and the stage is not enabled"),
                ));
            }

            for path in modules.keys() {
                let module = modules.object(path)?;
                let amax = module.positive("activation_amax")?;

                // The scale is a launch value of an FP32 kernel operand: a magnitude whose
                // scale is not a positive FP32 number encodes nothing.
                let scale = (amax / (E2M1_MAX * f64::from(E4M3_MAX))) as f32;
                if !(scale.is_finite() && scale > 0.0) {
                    return Err(module.refuse(
                        "activation_amax",
                        format!("is {amax}, whose tensor scale is not a positive FP32 number"),
                    ));
                }

                if activations.insert(path.to_owned(), scale).is_some() {
                    return Err(modules.refuse(
                        path,
                        "is listed under two stages, and a module is calibrated once",
                    ));
                }
            }
        }

        if activations.is_empty() {
            return Err(manifest.refuse(
                STAGES,
                "calibrates no module: a packed export states the activation scale of every \
                 projection it packs",
            ));
        }
        Ok(Self { activations })
    }

    /// The paths the manifest lists its calibrated modules under, in lexical order.
    pub fn modules(&self) -> impl Iterator<Item = &str> {
        self.activations.keys().map(String::as_str)
    }

    /// What the manifest declares of one stage of its export: the stage's packed projections in
    /// the diffusers spelling, each with the activation scale the manifest lists for it.
    ///
    /// `module` maps a listed path to the module that stores it in the stage's checkpoint, as
    /// the checkpoint names it (`transformer_blocks.0.ff.net.2`), and returns `None` for a path
    /// of another stage. Several listed paths may name one stored module (the two halves of a
    /// projection the checkpoint stores fused), and they must then agree. A stage none of the
    /// listed paths belong to is dense.
    ///
    /// # Errors
    ///
    /// [`Error::Config`](crate::Error::Config) naming the listed path when two paths of one
    /// stored module state different activation scales.
    pub fn declaration(&self, module: impl Fn(&str) -> Option<String>) -> Result<Declaration> {
        let mut activations = BTreeMap::new();

        for (listed, scale) in &self.activations {
            let Some(stored) = module(listed) else {
                continue;
            };

            if let Some(previous) = activations.insert(stored.clone(), *scale)
                && previous != *scale
            {
                return Err(crate::Error::config(
                    Self::FILE,
                    listed.as_str(),
                    format!(
                        "calibrates the activations of `{stored}` at a tensor scale of {scale}, \
                         and another path of the same stored projection at {previous}: one \
                         product encodes its activations once"
                    ),
                ));
            }
        }

        if activations.is_empty() {
            return Ok(Declaration::dense());
        }
        Ok(Declaration {
            scheme: Scheme::Nvfp4,
            names: Self::NAMES,
            activations: Some(activations),
            ..Declaration::dense()
        })
    }
}

/// Checks that `format`, the manifest's `numerical_format`, states static NVFP4 over
/// sixteen-element blocks and nothing else.
fn numerical_format(format: &Fields<'_>) -> Result<()> {
    for (key, expected) in NUMERICAL_FORMAT {
        let stated = format.text(key)?;
        if stated != expected {
            return Err(format.refuse(
                key,
                format!("is `{stated}`, and a packed NVFP4 export states `{expected}`"),
            ));
        }
    }

    let block = format.count("block_size")?;
    if block != BLOCK_ELEMENTS {
        return Err(format.refuse(
            "block_size",
            format!("is {block}, and an NVFP4 block scale covers {BLOCK_ELEMENTS} elements"),
        ));
    }

    // A field this reader does not know states something about the representation that the
    // loader would then ignore.
    if let Some(unknown) = format
        .keys()
        .find(|key| *key != "block_size" && !NUMERICAL_FORMAT.iter().any(|(known, _)| known == key))
    {
        return Err(format.refuse(
            unknown,
            "is not a field of the static NVFP4 format this reader reads",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod modelopt_tests {
    use serde_json::json;

    use super::*;
    use crate::Error;

    /// A manifest of two calibrated stages and one listed stage that is not calibrated: the
    /// first block's feed-forward of a network (its down projection, and the gate and up
    /// halves of one stored projection at one magnitude), one projection of a decoder, and an
    /// encoder. An exporter's statements the reader does not read (its calibration record, a
    /// stage's patterns) stand beside them.
    ///
    /// The magnitudes are multiples of `6 · 448 = 2688`, so each activation scale is exact.
    fn manifest() -> Value {
        json!({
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
            "calibration": {"records": 1},
            "components": {
                "network": {
                    "enabled": true,
                    "quantized_patterns": ["blocks.*.mlp"],
                    "modules": {
                        DOWN: {"activation_amax": 1344.0},
                        GATE: {"activation_amax": 2688.0},
                        UP: {"activation_amax": 2688.0},
                    },
                },
                "decoder": {
                    "enabled": true,
                    "modules": {
                        DECODER: {"activation_amax": 5376.0},
                    },
                },
                "encoder": {
                    "enabled": false,
                    "modules": {},
                },
            },
        })
    }

    // The paths `manifest` lists its calibrated modules under.
    const DOWN: &str = "network.layers.0.mlp.down";
    const GATE: &str = "network.layers.0.mlp.gate_up.gate";
    const UP: &str = "network.layers.0.mlp.gate_up.up";
    const DECODER: &str = "decoder.layers.0.output";

    /// The field and the problem of a configuration refusal.
    fn refusal(error: Error) -> (String, String) {
        match error {
            Error::Config { field, problem, .. } => (field, problem),
            other => panic!("not a configuration refusal: {other}"),
        }
    }

    #[test]
    fn a_manifest_lists_each_calibrated_module_with_its_activation_scale() {
        let manifest = ModeloptManifest::parse(&manifest()).unwrap();

        // Three paths of the network's first block and one of the decoder; the encoder is
        // listed and not calibrated.
        let modules: Vec<&str> = manifest.modules().collect();
        assert_eq!(modules, [DECODER, DOWN, GATE, UP]);

        // An activation's tensor scale is its calibrated magnitude over 6 · 448.
        assert_eq!(manifest.activations[DOWN], (1344.0_f64 / 2688.0) as f32);
        assert_eq!(manifest.activations[DECODER], (5376.0_f64 / 2688.0) as f32);
    }

    #[test]
    fn a_stage_s_declaration_holds_its_stored_modules_in_the_diffusers_spelling() {
        let manifest = ModeloptManifest::parse(&manifest()).unwrap();

        // The network's stored modules: the gate and the up halves are one stored projection.
        let stored = |listed: &str| {
            let rest = listed.strip_prefix("network.layers.0.mlp.")?;
            Some(
                if rest == "down" {
                    "blocks.0.ff.net.2"
                } else {
                    "blocks.0.ff.net.0.proj"
                }
                .to_owned(),
            )
        };
        let declaration = manifest.declaration(stored).unwrap();

        assert_eq!(declaration.names, ModeloptManifest::NAMES);
        assert!(declaration.is_encoded());
        assert_eq!(
            declaration.activation_scale("blocks.0.ff.net.2").unwrap(),
            Some((1344.0_f64 / 2688.0) as f32)
        );
        assert_eq!(
            declaration
                .activation_scale("blocks.0.ff.net.0.proj")
                .unwrap(),
            Some((2688.0_f64 / 2688.0) as f32)
        );

        // A packed module the manifest does not calibrate has no activation scale to encode by.
        let (field, problem) = refusal(
            declaration
                .activation_scale("blocks.1.ff.net.2")
                .unwrap_err(),
        );
        assert_eq!(field, "blocks.1.ff.net.2");
        assert!(problem.contains("lists no calibration"), "{problem}");

        // A stage none of the listed paths belong to is dense.
        assert_eq!(
            manifest.declaration(|_| None).unwrap(),
            Declaration::dense()
        );
    }

    #[test]
    fn two_paths_of_one_stored_projection_must_agree() {
        let mut value = manifest();
        value["components"]["network"]["modules"][GATE]["activation_amax"] = json!(2689.0);
        let manifest = ModeloptManifest::parse(&value).unwrap();

        let error = manifest
            .declaration(|listed| {
                listed
                    .contains("gate_up")
                    .then(|| "blocks.0.ff.net.0.proj".to_owned())
            })
            .unwrap_err();
        let (field, problem) = refusal(error);
        assert!(field == GATE || field == UP, "{field}");
        assert!(problem.contains("blocks.0.ff.net.0.proj"), "{problem}");
    }

    #[test]
    fn a_missing_or_inconsistent_entry_is_refused_by_its_field() {
        let refused = |edit: &dyn Fn(&mut Value)| {
            let mut value = manifest();
            edit(&mut value);
            refusal(ModeloptManifest::parse(&value).unwrap_err())
        };

        // A listed module without its calibrated magnitude, or with one that scales nothing.
        let (field, problem) = refused(&|value| {
            value["components"]["network"]["modules"][DOWN] = json!({});
        });
        assert_eq!(
            (field.as_str(), problem.as_str()),
            ("activation_amax", "is missing")
        );

        for amax in [json!(0.0), json!(-3.5), json!("1344.0"), json!(true)] {
            let (field, _) = refused(&|value| {
                value["components"]["network"]["modules"][DOWN]["activation_amax"] = amax.clone();
            });
            assert_eq!(field, "activation_amax", "{amax}");
        }

        // A stage whose two statements disagree.
        let (field, problem) = refused(&|value| {
            value["components"]["network"]["enabled"] = json!(false);
        });
        assert_eq!(field, "modules");
        assert!(problem.contains("not enabled"), "{problem}");

        let (field, problem) = refused(&|value| {
            value["components"]["encoder"]["enabled"] = json!(true);
        });
        assert_eq!(field, "modules");
        assert!(problem.contains("lists no module"), "{problem}");

        // A module listed under two stages.
        let (field, _) = refused(&|value| {
            value["components"]["encoder"] = json!({
                "enabled": true,
                "modules": {DOWN: {"activation_amax": 1.0}},
            });
        });
        assert_eq!(field, DOWN);

        // Another representation under the same tensor names, another version, no stage.
        let (field, problem) = refused(&|value| {
            value["numerical_format"]["activation"] = json!("a16");
        });
        assert_eq!(field, "activation");
        assert!(problem.contains("`a4`"), "{problem}");

        let (field, _) = refused(&|value| {
            value["numerical_format"]["block_size"] = json!(32);
        });
        assert_eq!(field, "block_size");

        let (field, _) = refused(&|value| {
            value["numerical_format"]["rounding"] = json!("stochastic");
        });
        assert_eq!(field, "rounding");

        let (field, _) = refused(&|value| {
            value["schema_version"] = json!(2);
        });
        assert_eq!(field, "schema_version");

        let (field, _) = refused(&|value| {
            value.as_object_mut().unwrap().remove("components");
        });
        assert_eq!(field, "components");

        let (field, problem) = refused(&|value| {
            for stage in ["network", "decoder"] {
                value["components"][stage] = json!({"enabled": false, "modules": {}});
            }
        });
        assert_eq!(field, "components");
        assert!(problem.contains("calibrates no module"), "{problem}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ModelOpt declaration `value` states, as `config.json`'s `quantization_config`.
    fn declared(value: serde_json::Value) -> Result<Declaration> {
        modelopt_config(&Fields::of("config.json.quantization_config", &value).unwrap())
    }

    /// A representation over `packed` weights, as resolving the declaration against shards
    /// that store a block scale beside each of them records it.
    fn packed(declaration: Declaration, weights: &[&str]) -> Representation {
        Representation {
            declaration,
            packed: weights.iter().map(|weight| (*weight).to_owned()).collect(),
        }
    }

    /// A mixed export's packed weights take their modules' algorithms, the nested module its
    /// own entry, and a weight its shard holds unpacked stays dense.
    #[test]
    fn a_mixed_export_states_each_modules_scheme() {
        let declaration = declared(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "m.layers.0.linear_attn.in_proj_qkv": {"quant_algo": "FP8"},
                "m.layers.0.linear_attn": {"quant_algo": "NVFP4", "group_size": 16},
                "lm_head": {"quant_algo": "NVFP4", "group_size": 16},
            }
        }))
        .unwrap();
        assert!(declaration.is_encoded());

        let representation = packed(
            declaration,
            &[
                "m.layers.0.linear_attn.in_proj_qkv.weight",
                "m.layers.0.linear_attn.out_proj.weight",
                "lm_head.weight",
            ],
        );
        for (weight, scheme) in [
            ("m.layers.0.linear_attn.in_proj_qkv.weight", Scheme::Fp8),
            ("m.layers.0.linear_attn.out_proj.weight", Scheme::Nvfp4),
            ("lm_head.weight", Scheme::Nvfp4),
            ("m.layers.0.linear_attn.in_proj_a.weight", Scheme::Dense),
        ] {
            assert_eq!(representation.scheme(weight), scheme, "{weight}");
        }
    }

    /// The weight-only algorithms take their own schemes, NVFP4's over blocks of sixteen alone,
    /// and a weight-only export reads no activation encoder.
    #[test]
    fn a_weight_only_algorithm_states_its_own_scheme() {
        let declaration = declared(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "m.layers.0.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "m.layers.0.self_attn.q_proj": {"quant_algo": "FP8_PB_WO"},
            }
        }))
        .unwrap();
        assert!(!declaration.is_encoded());

        let representation = packed(
            declaration,
            &[
                "m.layers.0.mlp.experts.3.up_proj.weight",
                "m.layers.0.self_attn.q_proj.weight",
            ],
        );
        for (weight, scheme) in [
            (
                "m.layers.0.mlp.experts.3.up_proj.weight",
                Scheme::Nvfp4WeightOnly,
            ),
            (
                "m.layers.0.self_attn.q_proj.weight",
                Scheme::Fp8BlockWeightOnly,
            ),
            ("m.layers.0.mlp.gate.weight", Scheme::Dense),
        ] {
            assert_eq!(representation.scheme(weight), scheme, "{weight}");
        }

        let error = declared(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 32,
        }))
        .expect_err("NVFP4 blocks are sixteen");
        assert!(error.to_string().contains("blocks of 32"), "{error}");
    }

    /// A declaration states one algorithm or one per module; an algorithm no operator serves
    /// is refused naming it, and a mixed export without modules is refused.
    #[test]
    fn an_algorithm_no_operator_serves_is_refused_by_name() {
        for algorithm in ["INT4_AWQ", "W8A8_SQ"] {
            let error = declared(serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"m.q_proj": {"quant_algo": algorithm}}
            }))
            .expect_err("an unserved per-module algorithm");
            assert!(error.to_string().contains(algorithm), "{error}");

            let error = declared(serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": algorithm,
            }))
            .expect_err("an unserved algorithm");
            assert!(error.to_string().contains(algorithm), "{error}");
        }

        let empty = serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {},
        });
        assert!(declared(empty).is_err());
    }

    /// A conversion names a projection's `weight` by its module's whole name; its bias, its
    /// sub-modules and a module the pattern only begins or ends are dense, and a scheme that is
    /// no conversion is refused.
    #[test]
    fn a_conversion_names_the_weight_of_each_module_its_pattern_matches_whole() {
        let declaration = Declaration::converted(vec![
            ("blocks.*.attn.to_q".to_owned(), Scheme::DynamicFp8),
            ("blocks.*.ff.net.2".to_owned(), Scheme::DynamicNvfp4),
        ])
        .unwrap();
        assert!(!declaration.is_encoded());
        assert_ne!(declaration, Declaration::dense());

        let representation = packed(declaration, &[]);
        for (weight, scheme) in [
            ("blocks.0.attn.to_q.weight", Scheme::DynamicFp8),
            ("blocks.49.ff.net.2.weight", Scheme::DynamicNvfp4),
            ("blocks.0.attn.to_q.bias", Scheme::Dense),
            ("blocks.0.attn.to_q.lora.weight", Scheme::Dense),
            ("refiner.blocks.0.attn.to_q.weight", Scheme::Dense),
            ("blocks.0.ff.net.20.weight", Scheme::Dense),
            ("blocks.0.attn.norm_q.weight", Scheme::Dense),
        ] {
            assert_eq!(representation.scheme(weight), scheme, "{weight}");
        }

        assert!(Declaration::converted(vec![("proj".to_owned(), Scheme::Nvfp4)]).is_err());
    }

    #[test]
    fn json_fields_rejects_missing_or_wrong_typed_entries() {
        let value: Value =
            serde_json::from_str(r#"{"depth": 0, "width": "wide", "nested": {"heads": 4}}"#)
                .unwrap();
        let fields = Fields::of("vae/config.json", &value).unwrap();
        assert_eq!(
            fields.count("depth").unwrap_err().to_string(),
            "vae/config.json.depth must be a positive integer, got 0"
        );
        assert_eq!(
            fields.count("width").unwrap_err().to_string(),
            "vae/config.json.width must be a non-negative integer"
        );
        assert_eq!(
            fields.count("missing").unwrap_err().to_string(),
            "vae/config.json.missing is missing"
        );
        let nested = fields.object("nested").unwrap();
        assert_eq!(nested.count("heads").unwrap(), 4);
        assert_eq!(
            nested.flag("heads").unwrap_err().to_string(),
            "vae/config.json.nested.heads must be a boolean"
        );

        let optional: Value =
            serde_json::from_str(r#"{"group": null, "size": 16, "bad": "one"}"#).unwrap();
        let fields = Fields::of("config.json", &optional).unwrap();
        assert_eq!(fields.optional_index("group").unwrap(), None);
        assert_eq!(fields.optional_index("missing").unwrap(), None);
        assert_eq!(fields.optional_index("size").unwrap(), Some(16));
        assert!(fields.optional_index("bad").is_err());
    }
}
