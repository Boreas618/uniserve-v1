//! The precision each component's projections are read in: the checkpoint's own representation,
//! or a packed ModelOpt export's calibration.
//!
//! A packed ModelOpt export states its calibration in `modelopt_manifest.json`: every calibrated
//! projection by its path in the exporter's module tree, which names a projection a component
//! stores under its own name. A checkpoint without the manifest is read as it is stored.

use std::collections::BTreeMap;

use hlse::prelude::*;
use layers::quantization::{Fields, Quantization as LayerQuantization};
use serde_json::{Map, Value};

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

/// Where a network's blocks and their feed-forward projections lie in its component, and the
/// video decoder's blocks in the VAE: the names a calibrated projection is stored under.
const NETWORK_BLOCKS: &str = "transformer_blocks";
const NETWORK_FEED_FORWARD: [&str; 2] = ["ff.net.0.proj", "ff.net.2"];
const DECODER_BLOCKS: &str = "decoder.transformer_blocks";

/// Whether an error returned by [`Checkpoint::file`] indicates that the optional manifest file
/// does not exist rather than an I/O, permission, or directory failure.
///
/// The `Checkpoint` host API crosses the package boundary with a string error message
/// (`"reading {name}: {io_error}"`), so missing-file detection matches standard
/// `ErrorKind::NotFound` / `ENOENT` diagnostics while letting every other error propagate.
fn is_missing_file(error: &Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("no such file")
        || message.contains("not found")
        || message.contains("(os error 2)")
        || message.contains("cannot find the file")
        || message.contains("cannot find the path")
}

/// What each component's projections are read in, by the component's name: the calibration of
/// the packed export `checkpoint` is when it holds `modelopt_manifest.json`, and none (every
/// projection in the checkpoint's own representation) when the manifest file is absent.
///
/// # Errors
///
/// A non-missing read failure on `modelopt_manifest.json` (for example permission or I/O
/// errors), a manifest that does not parse, or one that the export's calibration reader refuses
/// ([`calibrated`]).
pub(crate) fn precisions(
    checkpoint: &Checkpoint,
) -> Result<BTreeMap<&'static str, LayerQuantization>> {
    let bytes = match checkpoint.file(MANIFEST) {
        Ok(bytes) => bytes,
        Err(error) if is_missing_file(&error) => return Ok(BTreeMap::new()),
        Err(error) => return Err(error),
    };
    let manifest: Value = serde_json::from_slice(&bytes)
        .map_err(|error| Error::new(format!("parsing {MANIFEST}: {error}")))?;
    calibrated(&manifest)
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
        // Matches the ModelOpt exporter's nested PyTorch module path for the video VAE decoder
        // (`video_decoder.decoder.decoder.decoder.layers.<block>.<projection>`).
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

    struct ManifestCheckpoint {
        response: std::result::Result<Vec<u8>, String>,
    }

    impl hlse::objects::Checkpoint for ManifestCheckpoint {
        fn file(&self, name: &str) -> Result<Vec<u8>> {
            assert_eq!(name, MANIFEST);
            self.response.clone().map_err(Error::new)
        }
    }

    struct ManifestDispatcher {
        response: std::result::Result<Vec<u8>, String>,
    }

    impl hlse::base::test_objects::Dispatcher for ManifestDispatcher {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            use hlse::interface::Interface;
            assert_eq!(interface, "Checkpoint");
            let mut checkpoint: Box<dyn hlse::objects::Checkpoint> = Box::new(ManifestCheckpoint {
                response: self.response.clone(),
            });
            <dyn hlse::objects::Checkpoint as Interface>::dispatch(&mut *checkpoint, method, input)
        }

        fn startup(&mut self, _interface: &str) -> Result<u32> {
            Ok(1)
        }
    }

    fn run_precisions(
        response: std::result::Result<Vec<u8>, String>,
    ) -> Result<BTreeMap<&'static str, LayerQuantization>> {
        hlse::base::test_objects::scope(Box::new(ManifestDispatcher { response }), || {
            hlse::checkpoint::lend_checkpoint(1, precisions)
        })
        .1
    }

    #[test]
    fn precisions_distinguishes_missing_manifest_from_read_and_parse_errors() {
        // Missing manifest falls back to the checkpoint's stored dense representation.
        let missing = run_precisions(Err(format!(
            "reading {MANIFEST}: No such file or directory (os error 2)"
        )))
        .expect("missing manifest should fall back to empty calibration map");
        assert!(missing.is_empty());

        // Valid manifest bytes load calibrated activation scales.
        let valid = manifest_header(serde_json::json!({
            "denoiser": {"enabled": true, "modules": {
                "denoiser.transformer.layers.0.mlp.down": {"activation_amax": 2688.0},
            }},
        }));
        let loaded = run_precisions(Ok(serde_json::to_vec(&valid).unwrap()))
            .expect("valid manifest should parse");
        assert_eq!(
            loaded
                .get("transformer")
                .and_then(|q| q.activation_scale("transformer.transformer_blocks.0.ff.net.2")),
            Some(1.0)
        );

        // Corrupt JSON manifest fails instead of falling back.
        let corrupt = run_precisions(Ok(b"{not valid json".to_vec()))
            .expect_err("corrupt JSON manifest must fail");
        assert!(corrupt.to_string().contains(MANIFEST), "{corrupt}");

        // Permission and I/O errors propagate instead of being swallowed as missing files.
        for io_err in [
            format!("reading {MANIFEST}: Permission denied (os error 13)"),
            format!("reading {MANIFEST}: Input/output error (os error 5)"),
            format!("reading {MANIFEST}: Is a directory (os error 21)"),
        ] {
            let error = run_precisions(Err(io_err.clone()))
                .expect_err("non-NotFound read errors must propagate");
            assert_eq!(error.to_string(), io_err);
        }
    }
}
