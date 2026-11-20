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
//! module in `fp8` or `nvfp4` has these projections encoded as its component loads:
//!
//! ```text
//! module        component              projections (module patterns of the component)
//! attention     every network          transformer_blocks.*.attn.{to_q, to_k, to_v,
//!                                      to_gate_compress, to_out.0}
//! mlp           every network          transformer_blocks.*.ff.{net.0.proj, net.2}
//! text_encoder  text_encoder           model.language_model.layers.*.self_attn.{q,k,v,o}_proj,
//!                                      model.language_model.layers.*.mlp.{gate,up,down}_proj
//! video_vae     vae                    decoder.transformer_blocks.*.attn.{to_q, to_k, to_v,
//!                                      to_out.0}, decoder.transformer_blocks.*.ff.{net.0.proj,
//!                                      net.2}
//! ```
//!
//! `video_vae = "bf16"` is refused: the decoder's raster, its splice and its codec are FP16.
//!
//! A packed ModelOpt export states its calibration in `modelopt_manifest.json`: every calibrated
//! projection by its path in the exporter's module tree, which names a projection a component
//! stores under its own name, and the export takes no policy:
//!
//! ```text
//! listed path                                              component        stored module
//! denoiser.transformer.layers.<i>.mlp.gate_up.projections.{gate, up}
//!                                                          transformer      transformer_blocks.<i>.ff.net.0.proj
//! denoiser.transformer.layers.<i>.mlp.down                 transformer      transformer_blocks.<i>.ff.net.2
//! reference_denoiser.transformer.layers.<i>.mlp.…          transformer_ref  as the denoiser's
//! video_decoder.decoder.decoder.decoder.layers.<i>.qkv.projections.{q, k, v}
//!                                                          vae              decoder.transformer_blocks.<i>.attn.to_{q, k, v}
//! video_decoder.decoder.decoder.decoder.layers.<i>.output  vae              decoder.transformer_blocks.<i>.attn.to_out.0
//! video_decoder.decoder.decoder.decoder.layers.<i>.mlp.gate_up.projections.{gate, up}
//!                                                          vae              decoder.transformer_blocks.<i>.ff.net.0.proj
//! video_decoder.decoder.decoder.decoder.layers.<i>.mlp.down
//!                                                          vae              decoder.transformer_blocks.<i>.ff.net.2
//! ```
//!
//! The exporter lists a feed-forward's gate and up halves apart, and the component stores them as
//! one projection; a component the manifest lists nothing for is dense.

use std::collections::BTreeMap;

use serde_json::Value;
use uniserve::options::{PrecisionMode, Quantization, WeightFormat};
use uniserve::prelude::*;
use uniserve::video::{Encoding, Precision};

/// A packed export's manifest, at the root of the export.
pub(crate) const MANIFEST: &str = "modelopt_manifest.json";

/// The modules a policy selects, in the order of every table below.
const MODULES: [&str; 4] = ["attention", "mlp", "text_encoder", "video_vae"];

/// The positions of the modules in [`MODULES`].
const ATTENTION: usize = 0;
const MLP: usize = 1;
const TEXT_ENCODER: usize = 2;
const VIDEO_VAE: usize = 3;

/// A network's blocks, and below a block its attention's input and output projections and its
/// feed-forward's two.
const NETWORK_BLOCKS: &str = "transformer_blocks";
const NETWORK_ATTENTION: [&str; 5] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_gate_compress",
    "attn.to_out.0",
];
const NETWORK_FEED_FORWARD: [&str; 2] = ["ff.net.0.proj", "ff.net.2"];

/// The text encoder's language layers, and below a layer its attention's and its feed-forward's
/// projections.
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

/// The video VAE decoder's blocks, and below a block its attention's four projections and its
/// feed-forward's two.
const DECODER_BLOCKS: &str = "decoder.transformer_blocks";
const DECODER_PROJECTIONS: [&str; 6] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];

/// Each mode's representation of [`MODULES`].
const fn tier(mode: PrecisionMode) -> [WeightFormat; 4] {
    use WeightFormat::{Bf16, Fp8, Fp16, Nvfp4};
    match mode {
        PrecisionMode::Quality => [Bf16, Bf16, Bf16, Fp16],
        PrecisionMode::Balanced => [Bf16, Bf16, Bf16, Nvfp4],
        PrecisionMode::Performance => [Bf16, Fp8, Bf16, Nvfp4],
        PrecisionMode::Maximum => [Bf16, Nvfp4, Fp8, Nvfp4],
    }
}

/// The representations a selection may give each of [`MODULES`].
const SELECTABLE: [&[WeightFormat]; 4] = {
    use WeightFormat::{Bf16, Fp8, Fp16, Nvfp4};
    [
        &[Bf16, Fp8, Nvfp4],
        &[Bf16, Fp8, Nvfp4],
        &[Bf16, Fp8, Nvfp4],
        &[Fp16, Bf16, Nvfp4],
    ]
};

/// The encoding a projection of a module in `format` takes at load, or `None` for the
/// checkpoint's own representation.
const fn encoding(format: WeightFormat) -> Option<Encoding> {
    match format {
        WeightFormat::Fp8 => Some(Encoding::Fp8),
        WeightFormat::Nvfp4 => Some(Encoding::Nvfp4),
        WeightFormat::Bf16 | WeightFormat::Fp16 => None,
    }
}

/// The module patterns `prefix.*.<projection>` of `projections`, each encoded as `encoding`.
fn patterns(prefix: &str, projections: &[&str], encoding: Encoding) -> Vec<(String, Encoding)> {
    projections
        .iter()
        .map(|projection| (format!("{prefix}.*.{projection}"), encoding))
        .collect()
}

/// `items` as prose: `a`, `a and b`, `a, b and c`.
fn listed(items: impl Iterator<Item = String>) -> String {
    let items: Vec<String> = items.collect();
    match items.split_last() {
        None => String::new(),
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
    }
}

/// The precision `policy` gives each component it converts, by the component's name: every
/// network of `networks`, the text encoder and the video VAE. An empty policy converts none.
///
/// # Errors
///
/// A selection of a module the model does not have or of a representation its module does not
/// take, or a policy that gives the video VAE `bf16`, which its decoder does not compute in.
pub(crate) fn converted(
    policy: &Quantization,
    networks: &[&'static str],
) -> Result<BTreeMap<&'static str, Precision>> {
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

    // Every network's blocks: their attention and feed-forward projections.
    let mut network = Vec::new();
    if let Some(encoding) = encoding(resolved[ATTENTION]) {
        network.extend(patterns(NETWORK_BLOCKS, &NETWORK_ATTENTION, encoding));
    }
    if let Some(encoding) = encoding(resolved[MLP]) {
        network.extend(patterns(NETWORK_BLOCKS, &NETWORK_FEED_FORWARD, encoding));
    }
    if !network.is_empty() {
        for name in networks {
            precisions.insert(*name, Precision::Converted(network.clone()));
        }
    }

    // The text encoder's language layers; its vision tower keeps its own representation.
    if let Some(encoding) = encoding(resolved[TEXT_ENCODER]) {
        let converted = patterns(LANGUAGE_LAYERS, &TEXT_PROJECTIONS, encoding);
        precisions.insert("text_encoder", Precision::Converted(converted));
    }

    // The video VAE decoder's blocks.
    if let Some(encoding) = encoding(resolved[VIDEO_VAE]) {
        let converted = patterns(DECODER_BLOCKS, &DECODER_PROJECTIONS, encoding);
        precisions.insert("vae", Precision::Converted(converted));
    }
    Ok(precisions)
}

/// The stored projection of a gated feed-forward the exporter lists as `listed`, its path below
/// the feed-forward: the fused `gate_up` for either half, `down` for the projection back.
fn feed_forward(listed: &[&str], [gate_up, down]: [&'static str; 2]) -> Option<&'static str> {
    match listed {
        ["gate_up", "projections", "gate" | "up"] => Some(gate_up),
        ["down"] => Some(down),
        _ => None,
    }
}

/// The component and the stored module of the path `listed` of a packed export's manifest, or
/// `None` for a path that names no projection this model stores packed.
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

/// The precision a packed export's manifest `manifest` states for each component it calibrates,
/// by the component's name: each path it lists with the module the component stores it as.
///
/// # Errors
///
/// A manifest that lists no component, or a listed path that names no projection a MiniMax-H3
/// component stores packed: a calibration the model cannot place would otherwise be dropped,
/// and its projection read without one.
pub(crate) fn calibrated(manifest: &Value) -> Result<BTreeMap<&'static str, Precision>> {
    let stages = manifest
        .get("components")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::new(format!("{MANIFEST} states no `components`")))?;

    let mut listed: BTreeMap<&'static str, Vec<(String, String)>> = BTreeMap::new();
    for stage in stages.values() {
        let Some(modules) = stage.get("modules").and_then(Value::as_object) else {
            continue;
        };
        for path in modules.keys() {
            let (component, module) = stored_module(path).ok_or_else(|| {
                Error::new(format!(
                    "{MANIFEST} calibrates `{path}`, which names no projection a MiniMax-H3 \
                     component stores packed: the feed-forward projections of a network's \
                     blocks and the attention and feed-forward projections of the video \
                     decoder's blocks"
                ))
            })?;
            listed
                .entry(component)
                .or_default()
                .push((path.clone(), module));
        }
    }
    Ok(listed
        .into_iter()
        .map(|(component, modules)| (component, Precision::Calibrated(modules)))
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

    /// The encoding the patterns of `precision` give `module`'s weight, matched as the base
    /// matches a pattern: `*` any run of characters, the whole name.
    fn encoded(precision: Option<&Precision>, module: &str) -> Option<Encoding> {
        let Some(Precision::Converted(patterns)) = precision else {
            return None;
        };
        let matches = |pattern: &str| {
            let (head, tail) = pattern.split_once('*').unwrap_or((pattern, ""));
            module.len() >= head.len() + tail.len()
                && module.starts_with(head)
                && module.ends_with(tail)
        };
        patterns
            .iter()
            .find(|(pattern, _)| matches(pattern))
            .map(|(_, encoding)| *encoding)
    }

    /// Each mode converts exactly the modules its tier narrows, to the encoding of the
    /// representation it gives them; a selection overrides the mode for its module.
    #[test]
    fn each_mode_converts_the_projections_of_the_modules_its_tier_narrows() {
        let networks = ["transformer"];
        let schemes = |policy: &Quantization| {
            let precisions = converted(policy, &networks).unwrap();
            [
                encoded(
                    precisions.get("transformer"),
                    "transformer_blocks.7.attn.to_q",
                ),
                encoded(
                    precisions.get("transformer"),
                    "transformer_blocks.3.ff.net.2",
                ),
                encoded(
                    precisions.get("text_encoder"),
                    "model.language_model.layers.49.mlp.down_proj",
                ),
                encoded(
                    precisions.get("vae"),
                    "decoder.transformer_blocks.35.attn.to_v",
                ),
            ]
        };
        use Encoding::{Fp8, Nvfp4};
        assert_eq!(schemes(&Quantization::default()), [None; 4]);
        assert_eq!(
            schemes(&policy(Some(PrecisionMode::Balanced), &[])),
            [None, None, None, Some(Nvfp4)]
        );
        assert_eq!(
            schemes(&policy(Some(PrecisionMode::Performance), &[])),
            [None, Some(Fp8), None, Some(Nvfp4)]
        );
        assert_eq!(
            schemes(&policy(Some(PrecisionMode::Maximum), &[])),
            [None, Some(Nvfp4), Some(Fp8), Some(Nvfp4)]
        );
        assert_eq!(
            schemes(&policy(None, &[("attention", WeightFormat::Fp8)])),
            [Some(Fp8), None, None, None]
        );
    }

    /// A selection of an unknown module, of a representation its module does not take, and a
    /// video VAE in BF16 are refused by name.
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

    /// A manifest's paths name the projections their components store: both halves of a fused
    /// feed-forward one module, the decoder's attention and feed-forward projections; a path of
    /// another tree is refused.
    #[test]
    fn a_listed_path_names_the_projection_its_component_stores() {
        let manifest: Value = serde_json::json!({"components": {
            "denoiser": {"enabled": true, "modules": {
                "denoiser.transformer.layers.7.mlp.gate_up.projections.gate": {},
                "denoiser.transformer.layers.7.mlp.gate_up.projections.up": {},
                "denoiser.transformer.layers.49.mlp.down": {},
            }},
            "video_decoder": {"enabled": true, "modules": {
                "video_decoder.decoder.decoder.decoder.layers.35.qkv.projections.k": {},
                "video_decoder.decoder.decoder.decoder.layers.0.mlp.down": {},
            }},
            "text_encoder": {"enabled": false, "modules": {}},
        }});
        let precisions = calibrated(&manifest).unwrap();
        let Some(Precision::Calibrated(network)) = precisions.get("transformer") else {
            panic!("the network is calibrated");
        };
        let mut modules: Vec<&str> = network.iter().map(|(_, module)| module.as_str()).collect();
        modules.sort_unstable();
        assert_eq!(
            modules,
            [
                "transformer_blocks.49.ff.net.2",
                "transformer_blocks.7.ff.net.0.proj",
                "transformer_blocks.7.ff.net.0.proj",
            ]
        );
        let Some(Precision::Calibrated(decoder)) = precisions.get("vae") else {
            panic!("the decoder is calibrated");
        };
        assert!(
            decoder
                .iter()
                .any(|(_, module)| module == "decoder.transformer_blocks.35.attn.to_k")
        );
        assert!(!precisions.contains_key("text_encoder"));

        let stray = serde_json::json!({"components": {"denoiser": {"modules": {
            "denoiser.refiner.layers.0.mlp.down": {},
        }}}});
        assert!(calibrated(&stray).is_err());
    }
}
