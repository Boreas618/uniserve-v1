//! The precision each component's projections are read in: the deployment's policy
//! (`quantization`) interpreted against the checkpoint, or a packed ModelOpt export's calibration.
//!
//! A policy names a mode and selects representations by module, under four names: `attention`
//! (the networks' attention projections), `mlp` (the networks' feed-forward projections),
//! `text_encoder` (the text encoder's language layers) and `video_vae` (the video VAE decoder's
//! projections). Each mode gives the four these representations (the reference's tiers):
//!
//! ```text
//! mode          attention  mlp    text_encoder  video_vae
//! quality       bf16       bf16   bf16          fp16
//! balanced      bf16       bf16   bf16          nvfp4
//! performance   bf16       fp8    bf16          nvfp4
//! maximum       bf16       nvfp4  fp8           nvfp4
//! ```
//!
//! A selection under `modules` replaces its module's representation; a policy that states no
//! mode takes `quality`'s for the modules it does not select. A module in `bf16` (the video VAE
//! decoder: `fp16`, the type its reference computes in) keeps the checkpoint's representation; a
//! module in `fp8` or `nvfp4` has these projections encoded as its component loads.
//!
//! A packed ModelOpt export states its calibration in `modelopt_manifest.json`: every calibrated
//! projection by its path in the exporter's module tree, which names a projection a component
//! stores under its own name, and the export takes no policy.

use std::collections::BTreeMap;

use layers::quantization::{Encoding, Fields, Quantization as LayerQuantization};
use serde_json::{Map, Value};
use evoserve::options::{PrecisionMode, Quantization, WeightFormat};
use evoserve::prelude::*;

/// A packed export's manifest, at the root of the export.
pub(crate) const MANIFEST: &str = "modelopt_manifest.json";

/// Schema version read from `modelopt_manifest.json`.
const SCHEMA_VERSION: u32 = 1;

/// NVFP4 block size in elements.
const NVFP4_BLOCK: u32 = 16;

/// Largest magnitude represented by E2M1 and E4M3 codes.
const E2M1_MAX: f64 = 6.0;
const E4M3_MAX: f64 = 448.0;

/// Expected `numerical_format` entries for static ModelOpt NVFP4 packed exports.
const NUMERICAL_FORMAT: [(&str, &str); 6] = [
    ("activation", "a4"),
    ("block_scale", "fp8_e4m3"),
    ("output", "bf16"),
    ("tensor_scale", "fp32"),
    ("values", "e2m1"),
    ("weight", "w4"),
];

/// The modules a policy selects, in the order of every table below.
const MODULES: [&str; 4] = ["attention", "mlp", "text_encoder", "video_vae"];

const ATTENTION: usize = 0;
const MLP: usize = 1;
const TEXT_ENCODER: usize = 2;
const VIDEO_VAE: usize = 3;

const NETWORK_BLOCKS: &str = "transformer_blocks";
const NETWORK_ATTENTION: [&str; 5] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_gate_compress",
    "attn.to_out.0",
];
const NETWORK_FEED_FORWARD: [&str; 2] = ["ff.net.0.proj", "ff.net.2"];

const LANGUAGE_LAYERS: &str = "model.language_model.layers";
const TEXT_PROJECTIONS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

const DECODER_BLOCKS: &str = "decoder.transformer_blocks";
const DECODER_PROJECTIONS: [&str; 6] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];

const fn tier(mode: PrecisionMode) -> [WeightFormat; 4] {
    use WeightFormat::{Bf16, Fp8, Fp16, Nvfp4};
    match mode {
        PrecisionMode::Quality => [Bf16, Bf16, Bf16, Fp16],
        PrecisionMode::Balanced => [Bf16, Bf16, Bf16, Nvfp4],
        PrecisionMode::Performance => [Bf16, Fp8, Bf16, Nvfp4],
        PrecisionMode::Maximum => [Bf16, Nvfp4, Fp8, Nvfp4],
    }
}

const SELECTABLE: [&[WeightFormat]; 4] = {
    use WeightFormat::{Bf16, Fp8, Fp16, Nvfp4};
    [
        &[Bf16, Fp8, Nvfp4],
        &[Bf16, Fp8, Nvfp4],
        &[Bf16, Fp8, Nvfp4],
        &[Fp16, Bf16, Nvfp4],
    ]
};

const fn encoding(format: WeightFormat) -> Option<Encoding> {
    match format {
        WeightFormat::Fp8 => Some(Encoding::Fp8),
        WeightFormat::Nvfp4 => Some(Encoding::Nvfp4),
        WeightFormat::Bf16 | WeightFormat::Fp16 => None,
    }
}

fn patterns(
    component: &str,
    prefix: &str,
    projections: &[&str],
    enc: Encoding,
) -> Vec<(String, Encoding)> {
    projections
        .iter()
        .map(|projection| (format!("{component}.{prefix}.*.{projection}"), enc))
        .collect()
}

fn listed(items: impl Iterator<Item = String>) -> String {
    let items: Vec<String> = items.collect();
    match items.split_last() {
        None => String::new(),
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
    }
}

/// Validates and resolves each component's [`LayerQuantization`] from the checkpoint's
/// `modelopt_manifest.json` (if present) or from the deployment's `policy`.
pub(crate) fn validate(
    checkpoint: &Checkpoint,
    networks: &[&'static str],
    policy: &Quantization,
) -> Result<BTreeMap<&'static str, LayerQuantization>> {
    match checkpoint.file(MANIFEST) {
        Ok(bytes) => {
            if !policy.is_empty() {
                return Err(Error::new(format!(
                    "`quantization = {policy}`: checkpoint format 'modelopt_nvfp4' owns its \
                     numerical configuration (its `{MANIFEST}` states each module's \
                     representation); drop `quantization`"
                )));
            }
            let manifest: Value = serde_json::from_slice(&bytes)
                .map_err(|error| Error::new(format!("parsing {MANIFEST}: {error}")))?;
            calibrated(&manifest)
        }
        Err(_) => converted(policy, networks),
    }
}

/// The precision `policy` gives each component it converts, by the component's name: every
/// network of `networks`, the text encoder and the video VAE. An empty policy converts none.
pub(crate) fn converted(
    policy: &Quantization,
    networks: &[&'static str],
) -> Result<BTreeMap<&'static str, LayerQuantization>> {
    let mut precisions = BTreeMap::new();
    if policy.is_empty() {
        return Ok(precisions);
    }

    for (module, format) in &policy.modules {
        let Some(index) = MODULES.iter().position(|name| name == module) else {
            return Err(Error::new(format!(
                "`quantization.modules.{module}`: MiniMax-H3 selects the representation of {}, \
                 not of `{module}`",
                listed(MODULES.iter().map(|name| format!("`{name}`")))
            )));
        };
        if !SELECTABLE[index].contains(format) {
            return Err(Error::new(format!(
                "`quantization.modules.{module} = \"{format}\"`: `{module}` takes {}",
                listed(SELECTABLE[index].iter().map(|format| format!("`{format}`")))
            )));
        }
    }

    let mut resolved = tier(policy.mode.unwrap_or(PrecisionMode::Quality));
    for (index, module) in MODULES.iter().enumerate() {
        if let Some(format) = policy.modules.get(*module) {
            resolved[index] = *format;
        }
    }
    if resolved[VIDEO_VAE] == WeightFormat::Bf16 {
        return Err(Error::new(format!(
            "`quantization = {policy}` gives `video_vae` in bf16, and the video VAE decoder \
             computes in fp16, the type its reference computes in: its raster, splice and codec \
             read fp16; select `video_vae` in fp16 or nvfp4"
        )));
    }

    for &name in networks {
        let mut network = Vec::new();
        if let Some(enc) = encoding(resolved[ATTENTION]) {
            network.extend(patterns(name, NETWORK_BLOCKS, &NETWORK_ATTENTION, enc));
        }
        if let Some(enc) = encoding(resolved[MLP]) {
            network.extend(patterns(name, NETWORK_BLOCKS, &NETWORK_FEED_FORWARD, enc));
        }
        if !network.is_empty() {
            precisions.insert(name, LayerQuantization::converted(network));
        }
    }

    if let Some(enc) = encoding(resolved[TEXT_ENCODER]) {
        let rules = patterns("text_encoder", LANGUAGE_LAYERS, &TEXT_PROJECTIONS, enc);
        precisions.insert("text_encoder", LayerQuantization::converted(rules));
    }

    if let Some(enc) = encoding(resolved[VIDEO_VAE]) {
        let rules = patterns("vae", DECODER_BLOCKS, &DECODER_PROJECTIONS, enc);
        precisions.insert("vae", LayerQuantization::converted(rules));
    }
    Ok(precisions)
}

fn feed_forward(listed: &[&str], [gate_up, down]: [&'static str; 2]) -> Option<&'static str> {
    match listed {
        ["gate_up", "projections", "gate" | "up"] => Some(gate_up),
        ["down"] => Some(down),
        _ => None,
    }
}

fn stored_module(listed: &str) -> Option<(&'static str, String)> {
    let path: Vec<&str> = listed.split('.').collect();
    match path.as_slice() {
        [
            root @ ("denoiser" | "reference_denoiser"),
            "transformer",
            "layers",
            block,
            "mlp",
            projection @ ..,
        ] => {
            let network = match *root {
                "denoiser" => "transformer",
                _ => "transformer_ref",
            };
            let block: u32 = block.parse().ok()?;
            let projection = feed_forward(projection, NETWORK_FEED_FORWARD)?;
            Some((network, format!("{NETWORK_BLOCKS}.{block}.{projection}")))
        }
        [
            "video_decoder",
            "decoder",
            "decoder",
            "decoder",
            "layers",
            block,
            projection @ ..,
        ] => {
            let block: u32 = block.parse().ok()?;
            let projection = match projection {
                ["qkv", "projections", "q"] => "attn.to_q",
                ["qkv", "projections", "k"] => "attn.to_k",
                ["qkv", "projections", "v"] => "attn.to_v",
                ["output"] => "attn.to_out.0",
                ["mlp", projection @ ..] => {
                    match feed_forward(projection, ["net.0.proj", "net.2"])? {
                        "net.0.proj" => "ff.net.0.proj",
                        _ => "ff.net.2",
                    }
                }
                _ => return None,
            };
            Some(("vae", format!("{DECODER_BLOCKS}.{block}.{projection}")))
        }
        _ => None,
    }
}

fn object<'a>(owner: &str, value: &'a Value) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| Error::new(format!("{owner} must be a JSON object")))
}

fn member<'a>(owner: &str, map: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    map.get(key)
        .filter(|value| !value.is_null())
        .ok_or_else(|| Error::new(format!("{owner}.{key} is missing")))
}

fn text<'a>(owner: &str, map: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    member(owner, map, key)?
        .as_str()
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a string")))
}

fn index_u32(owner: &str, map: &Map<String, Value>, key: &str) -> Result<u32> {
    member(owner, map, key)?
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a non-negative integer")))
}

fn flag(owner: &str, map: &Map<String, Value>, key: &str) -> Result<bool> {
    member(owner, map, key)?
        .as_bool()
        .ok_or_else(|| Error::new(format!("{owner}.{key} must be a boolean")))
}

fn positive_f64(owner: &str, map: &Map<String, Value>, key: &str) -> Result<f64> {
    let value = member(owner, map, key)?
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

fn check_numerical_format(format: &Map<String, Value>) -> Result<()> {
    let owner = format!("{MANIFEST}.numerical_format");
    for (key, expected) in NUMERICAL_FORMAT {
        let stated = text(&owner, format, key)?;
        if stated != expected {
            return Err(Error::new(format!(
                "{owner}.{key} is `{stated}`, and a packed NVFP4 export states `{expected}`"
            )));
        }
    }
    let block = index_u32(&owner, format, "block_size")?;
    if block != NVFP4_BLOCK {
        return Err(Error::new(format!(
            "{owner}.block_size is {block}, and an NVFP4 block scale covers {NVFP4_BLOCK} elements"
        )));
    }
    if let Some(unknown) = format.keys().find(|key| {
        key.as_str() != "block_size" && !NUMERICAL_FORMAT.iter().any(|(known, _)| known == key)
    }) {
        return Err(Error::new(format!(
            "{owner}.{unknown} is not a field of the static NVFP4 format this reader reads"
        )));
    }
    Ok(())
}

/// Parses and validates a ModelOpt packed export's `modelopt_manifest.json` and builds one
/// [`LayerQuantization::calibrated`] entry per component, keyed by component-prefixed module path.
pub(crate) fn calibrated(manifest: &Value) -> Result<BTreeMap<&'static str, LayerQuantization>> {
    let root = object(MANIFEST, manifest)?;
    let version = index_u32(MANIFEST, root, "schema_version")?;
    if version != SCHEMA_VERSION {
        return Err(Error::new(format!(
            "{MANIFEST}.schema_version is {version}, and the manifest read here is version \
             {SCHEMA_VERSION}"
        )));
    }
    check_numerical_format(object(
        &format!("{MANIFEST}.numerical_format"),
        member(MANIFEST, root, "numerical_format")?,
    )?)?;

    let stages = object(
        &format!("{MANIFEST}.components"),
        member(MANIFEST, root, "components")?,
    )?;
    let mut seen: BTreeMap<String, f32> = BTreeMap::new();
    let mut by_component: BTreeMap<&'static str, BTreeMap<String, f32>> = BTreeMap::new();

    for (stage_name, stage_val) in stages {
        let stage_owner = format!("{MANIFEST}.components.{stage_name}");
        let stage = object(&stage_owner, stage_val)?;
        let enabled = flag(&stage_owner, stage, "enabled")?;
        let modules_owner = format!("{stage_owner}.modules");
        let modules = object(&modules_owner, member(&stage_owner, stage, "modules")?)?;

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
            let entry = object(&entry_owner, entry_val)?;
            let amax = positive_f64(&entry_owner, entry, "activation_amax")?;
            let scale = (amax / (E2M1_MAX * E4M3_MAX)) as f32;
            if !(scale.is_finite() && scale > 0.0) {
                return Err(Error::new(format!(
                    "{entry_owner}.activation_amax is {amax}, whose tensor scale is not a \
                     positive FP32 number"
                )));
            }
            if seen.insert(path.clone(), scale).is_some() {
                return Err(Error::new(format!(
                    "{modules_owner}.{path} is listed under two stages, and a module is \
                     calibrated once"
                )));
            }

            let (component, module) = stored_module(path).ok_or_else(|| {
                Error::new(format!(
                    "{MANIFEST} calibrates `{path}`, which names no projection a MiniMax-H3 \
                     component stores packed"
                ))
            })?;
            let full = format!("{component}.{module}");
            let table = by_component.entry(component).or_default();
            if let Some(previous) = table.insert(full.clone(), scale)
                && previous != scale
            {
                return Err(Error::new(format!(
                    "{MANIFEST} `{path}` calibrates `{full}` at {scale}, and another path of \
                     the same stored projection at {previous}"
                )));
            }
        }
    }

    if seen.is_empty() {
        return Err(Error::new(format!(
            "{MANIFEST}.components calibrates no module"
        )));
    }

    Ok(by_component
        .into_iter()
        .map(|(component, activations)| {
            (
                component,
                LayerQuantization::calibrated(Fields::PACKED, activations),
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(mode: Option<PrecisionMode>, modules: &[(&str, WeightFormat)]) -> Quantization {
        Quantization {
            mode,
            modules: modules
                .iter()
                .map(|(module, format)| ((*module).to_owned(), *format))
                .collect(),
        }
    }

    fn manifest_header(components: Value) -> Value {
        serde_json::json!({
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
            "components": components,
        })
    }

    #[test]
    fn each_mode_converts_the_projections_of_the_modules_its_tier_narrows() {
        let networks = ["transformer"];
        let balanced = converted(&policy(Some(PrecisionMode::Balanced), &[]), &networks).unwrap();
        assert!(!balanced.contains_key("transformer"));
        assert!(!balanced.contains_key("text_encoder"));
        assert!(balanced.contains_key("vae"));

        let maximum = converted(&policy(Some(PrecisionMode::Maximum), &[]), &networks).unwrap();
        assert!(maximum.contains_key("transformer"));
        assert!(maximum.contains_key("text_encoder"));
        assert!(maximum.contains_key("vae"));
    }

    #[test]
    fn a_policy_the_model_does_not_serve_is_refused() {
        let refused = |policy: &Quantization| converted(policy, &["transformer"]).unwrap_err();
        assert!(
            refused(&policy(None, &[("refiner", WeightFormat::Fp8)]))
                .to_string()
                .contains("refiner")
        );
        assert!(
            refused(&policy(None, &[("text_encoder", WeightFormat::Fp16)]))
                .to_string()
                .contains("text_encoder")
        );
        assert!(
            refused(&policy(None, &[("video_vae", WeightFormat::Bf16)]))
                .to_string()
                .contains("fp16")
        );
    }

    #[test]
    fn a_manifest_resolves_prefixed_activation_scales_and_refuses_conflicts() {
        let manifest = manifest_header(serde_json::json!({
            "denoiser": {"enabled": true, "modules": {
                "denoiser.transformer.layers.7.mlp.gate_up.projections.gate": {"activation_amax": 2688.0},
                "denoiser.transformer.layers.7.mlp.gate_up.projections.up": {"activation_amax": 2688.0},
                "denoiser.transformer.layers.49.mlp.down": {"activation_amax": 1344.0},
            }},
            "video_decoder": {"enabled": true, "modules": {
                "video_decoder.decoder.decoder.decoder.layers.35.qkv.projections.k": {"activation_amax": 5376.0},
            }},
            "text_encoder": {"enabled": false, "modules": {}},
        }));
        let precisions = calibrated(&manifest).unwrap();
        let network = precisions.get("transformer").expect("network calibrated");
        assert_eq!(network.fields(), Fields::PACKED);
        assert_eq!(
            network.activation_scale("transformer.transformer_blocks.7.ff.net.0.proj"),
            Some(1.0)
        );
        assert_eq!(
            network.activation_scale("transformer.transformer_blocks.49.ff.net.2"),
            Some(0.5)
        );
        let decoder = precisions.get("vae").expect("decoder calibrated");
        assert_eq!(
            decoder.activation_scale("vae.decoder.transformer_blocks.35.attn.to_k"),
            Some(2.0)
        );
        assert!(!precisions.contains_key("text_encoder"));

        // Conflicting gate/up scales on one fused projection are rejected.
        let conflict = manifest_header(serde_json::json!({
            "denoiser": {"enabled": true, "modules": {
                "denoiser.transformer.layers.7.mlp.gate_up.projections.gate": {"activation_amax": 2688.0},
                "denoiser.transformer.layers.7.mlp.gate_up.projections.up": {"activation_amax": 5376.0},
            }},
        }));
        assert!(calibrated(&conflict).is_err());

        // Stray unknown path is rejected.
        let stray = manifest_header(serde_json::json!({
            "denoiser": {"enabled": true, "modules": {
                "denoiser.refiner.layers.0.mlp.down": {"activation_amax": 2688.0},
            }},
        }));
        assert!(calibrated(&stray).is_err());
    }
}
