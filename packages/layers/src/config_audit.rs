//! Strict full-key `config.json` coverage audit utilities for model packages.
//!
//! Model configuration structs use `serde::Deserialize` without `deny_unknown_fields` so production
//! loading stays forward-compatible with Hugging Face / Diffusers metadata keys (such as
//! `transformers_version` or `initializer_range`). Without a mechanical check, however, a new
//! inference-critical parameter (such as `dspark_block_size`) can be silently ignored at
//! deserialization time.
//!
//! [`check_all_keys_accounted`] proves mechanically — without a manually maintained parallel list
//! of parsed keys — that every key present in a `config.json` (and any specified nested objects)
//! is **either**:
//! 1. genuinely deserialized and type-checked by the package's config parser (replacing its value
//!    with an incompatible JSON poison value causes parsing to fail), **or**
//! 2. explicitly registered in `non_inference_keys` (and conversely, any key listed in
//!    `non_inference_keys` that IS consumed by the parser is rejected as misclassified).

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

/// Re-exported JSON value type for [`crate::audit_local_models`] match predicates so model crates
/// do not need a direct `serde_json` dependency.
pub type JsonValue = Value;

/// Deserializes `json` into `T`, returning a plain string error for use in
/// [`check_all_keys_accounted`] closures without requiring model crates to add `serde_json`.
pub fn parse_json<T: DeserializeOwned>(json: &str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|err| err.to_string())
}

/// Parses raw JSON text into a [`Value`] for test-only local checkpoint filtering without
/// requiring model crates to depend directly on `serde_json`.
pub fn parse_value(json: &str) -> Result<Value, String> {
    serde_json::from_str(json).map_err(|err| err.to_string())
}

/// Sentinel poison value injected for scalar, null, or array leaves so any typed `Deserialize`
/// implementation rejects it.
fn poison_for(original: &Value) -> Value {
    match original {
        Value::Object(_) => Value::from(123_456_789_i64),
        _ => serde_json::json!({"__hlse_config_audit_poison__": [1, 2, 3]}),
    }
}

fn collect_leaf_paths(
    object: &Map<String, Value>,
    prefix: &str,
    nested_objects: &[&str],
    out: &mut Vec<String>,
) {
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    for key in keys {
        let path = if prefix.is_empty() {
            key.to_owned()
        } else {
            format!("{prefix}.{key}")
        };
        if let Some(Value::Object(child)) = object.get(key)
            && nested_objects.contains(&path.as_str())
        {
            if child.is_empty() {
                out.push(path);
            } else {
                collect_leaf_paths(child, &path, nested_objects, out);
            }
            continue;
        }
        out.push(path);
    }
}

fn set_path(root: &mut Value, path: &str, replacement: Value) -> Result<(), String> {
    let mut cursor = root;
    let segments: Vec<&str> = path.split('.').collect();
    for &segment in &segments[..segments.len() - 1] {
        cursor = cursor
            .as_object_mut()
            .and_then(|map| map.get_mut(segment))
            .ok_or_else(|| format!("missing parent object for path '{path}'"))?;
    }
    let leaf = segments[segments.len() - 1];
    let map = cursor
        .as_object_mut()
        .ok_or_else(|| format!("parent of '{path}' is not a JSON object"))?;
    map.insert(leaf.to_owned(), replacement);
    Ok(())
}

fn get_path<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    let mut cursor = root;
    for segment in path.split('.') {
        cursor = cursor.as_object()?.get(segment)?;
    }
    Some(cursor)
}

/// Mechanically verifies that every key in `json` (descending into `nested_objects`) is either
/// consumed by `parse` (poisoning its value causes `parse` to return `Err`) or explicitly listed
/// in `non_inference_keys` (and not consumed by `parse`).
pub fn check_all_keys_accounted(
    label: &str,
    json: &str,
    nested_objects: &[&str],
    non_inference_keys: &[&str],
    parse: impl Fn(&str) -> Result<(), String>,
) -> Result<(), Vec<String>> {
    if let Err(err) = parse(json) {
        return Err(vec![format!(
            "{label}: baseline config parse failed: {err}"
        )]);
    }
    let root: Value = serde_json::from_str(json)
        .map_err(|err| vec![format!("{label}: invalid JSON input: {err}")])?;
    let Some(object) = root.as_object() else {
        return Err(vec![format!("{label}: root JSON value must be an object")]);
    };

    let mut paths = Vec::new();
    collect_leaf_paths(object, "", nested_objects, &mut paths);

    let mut errors = Vec::new();
    for path in paths {
        let Some(original) = get_path(&root, &path) else {
            errors.push(format!("{label}: internal error resolving path '{path}'"));
            continue;
        };
        let mut mutated = root.clone();
        if let Err(err) = set_path(&mut mutated, &path, poison_for(original)) {
            errors.push(format!("{label}: {err}"));
            continue;
        }
        let Ok(mutated_json) = serde_json::to_string(&mutated) else {
            errors.push(format!(
                "{label}: failed to serialize mutated JSON for '{path}'"
            ));
            continue;
        };
        let consumed = parse(&mutated_json).is_err();
        let listed_non_inference = non_inference_keys.contains(&path.as_str());

        if !consumed && !listed_non_inference {
            errors.push(format!(
                "{label}: unhandled config key '{path}' is neither deserialized by Config nor \
                 listed in NON_INFERENCE_KEYS"
            ));
        } else if consumed && listed_non_inference {
            errors.push(format!(
                "{label}: key '{path}' is listed in NON_INFERENCE_KEYS but IS consumed by Config"
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Panics with a detailed diagnostic listing every unhandled or misclassified key.
pub fn assert_all_keys_accounted(
    label: &str,
    json: &str,
    nested_objects: &[&str],
    non_inference_keys: &[&str],
    parse: impl Fn(&str) -> Result<(), String>,
) {
    if let Err(errors) =
        check_all_keys_accounted(label, json, nested_objects, non_inference_keys, parse)
    {
        panic!(
            "strict config.json key coverage failed ({} error(s)):\n  - {}",
            errors.len(),
            errors.join("\n  - ")
        );
    }
}

/// Proves that injecting a previously unknown key (e.g., a newly added checkpoint parameter)
/// causes [`check_all_keys_accounted`] to fail loudly.
pub fn assert_rejects_unknown_key(
    label: &str,
    json: &str,
    target_object: Option<&str>,
    nested_objects: &[&str],
    non_inference_keys: &[&str],
    parse: impl Fn(&str) -> Result<(), String>,
) {
    let mut value: Value = match serde_json::from_str(json) {
        Ok(v) => v,
        Err(err) => panic!("{label}: valid JSON fixture required: {err}"),
    };
    let synthetic = "__unhandled_future_model_param__";
    let path = match target_object {
        Some(parent) => format!("{parent}.{synthetic}"),
        None => synthetic.to_owned(),
    };
    if let Err(err) = set_path(&mut value, &path, Value::from(7_i64)) {
        panic!("{label}: failed to inject synthetic key '{path}': {err}");
    }
    let mutated = match serde_json::to_string(&value) {
        Ok(s) => s,
        Err(err) => panic!("{label}: failed to serialize synthetic fixture: {err}"),
    };
    match check_all_keys_accounted(label, &mutated, nested_objects, non_inference_keys, parse) {
        Ok(()) => panic!("{label}: synthetic unhandled key '{synthetic}' MUST fail coverage"),
        Err(errors) => {
            assert!(
                errors.iter().any(|e| e.contains(synthetic)),
                "expected error naming {synthetic}, got: {errors:?}"
            );
        }
    }
}

/// Test-only macro that sweeps every matching on-disk checkpoint under `$HLSE_MODELS_DIR`
/// (default `/workspace/models`) and runs [`crate::config_audit::assert_all_keys_accounted`].
///
/// Defined as a macro rather than a library function so production and `wasm32` builds of
/// `layers` contain zero `std::fs` code; the filesystem read expands strictly inside downstream
/// `#[cfg(test)]` functions. Returns `0` when the local models directory is absent so unit tests
/// remain portable in CI.
#[macro_export]
macro_rules! audit_local_models {
    (
        pipeline: $pipelines:expr,
        $subpath:expr,
        $matches:expr,
        $nested:expr,
        $non_inference:expr,
        $parse:expr $(,)?
    ) => {{
        #[allow(clippy::disallowed_methods)]
        fn run(
            pipelines: &[&str],
            subpath: &str,
            matches_fn: impl Fn(&$crate::config_audit::JsonValue) -> bool,
            nested: &[&str],
            non_inference: &[&str],
            parse_fn: impl Fn(&str) -> std::result::Result<(), String>,
        ) -> usize {
            let root =
                std::env::var("HLSE_MODELS_DIR").unwrap_or_else(|_| "/workspace/models".to_owned());
            let mut audited = 0_usize;
            if let Ok(entries) = std::fs::read_dir(std::path::Path::new(&root)) {
                let mut dirs: Vec<std::path::PathBuf> = entries
                    .filter_map(|entry| entry.ok().map(|e| e.path()))
                    .filter(|path| path.is_dir())
                    .collect();
                dirs.sort();
                for dir in dirs {
                    if !pipelines.is_empty() {
                        let pipeline_ok = ["model_index.json", "modular_model_index.json"]
                            .into_iter()
                            .any(|file| {
                                std::fs::read_to_string(dir.join(file))
                                    .ok()
                                    .and_then(|raw| $crate::config_audit::parse_value(&raw).ok())
                                    .is_some_and(|v| {
                                        $crate::config_audit::has_class_name(&v, pipelines)
                                    })
                            });
                        if !pipeline_ok {
                            continue;
                        }
                    }
                    let cfg_path = dir.join(subpath);
                    if !cfg_path.is_file() {
                        continue;
                    }
                    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
                        continue;
                    };
                    let Ok(value) = $crate::config_audit::parse_value(&raw) else {
                        continue;
                    };
                    if !matches_fn(&value) {
                        continue;
                    }
                    let label = format!(
                        "{}/{subpath}",
                        dir.file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("unknown")
                    );
                    $crate::config_audit::assert_all_keys_accounted(
                        &label,
                        &raw,
                        nested,
                        non_inference,
                        &parse_fn,
                    );
                    audited += 1;
                }
            }
            audited
        }
        run(
            $pipelines,
            $subpath,
            $matches,
            $nested,
            $non_inference,
            $parse,
        )
    }};
    (
        $subpath:expr,
        $matches:expr,
        $nested:expr,
        $non_inference:expr,
        $parse:expr $(,)?
    ) => {
        $crate::audit_local_models!(
            pipeline: &[],
            $subpath,
            $matches,
            $nested,
            $non_inference,
            $parse,
        )
    };
}

/// Returns whether a checkpoint JSON's `architectures` array contains any of `expected`.
#[must_use]
pub fn has_architecture(value: &Value, expected: &[&str]) -> bool {
    value
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arches| {
            arches
                .iter()
                .filter_map(Value::as_str)
                .any(|arch| expected.contains(&arch))
        })
}

/// Returns whether a Diffusers config JSON's `_class_name` matches any of `expected`.
#[must_use]
pub fn has_class_name(value: &Value, expected: &[&str]) -> bool {
    value
        .get("_class_name")
        .and_then(Value::as_str)
        .is_some_and(|name| expected.contains(&name))
}

/// Returns whether a checkpoint JSON either omits `quantization_config` (dense) or declares a
/// `quantization_config.quant_method` included in `supported_methods`.
#[must_use]
pub fn has_supported_quantization(value: &Value, supported_methods: &[&str]) -> bool {
    let Some(qc) = value.get("quantization_config") else {
        return true;
    };
    if qc.is_null() {
        return true;
    }
    qc.get("quant_method")
        .and_then(Value::as_str)
        .is_some_and(|method| supported_methods.contains(&method))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Sample {
        hidden_size: usize,
        nested: Nested,
    }

    #[derive(Deserialize)]
    struct Nested {
        theta: f64,
    }

    fn parse_sample(raw: &str) -> Result<(), String> {
        let sample: Sample = parse_json(raw)?;
        if sample.hidden_size == 0 || sample.nested.theta <= 0.0 {
            return Err("invalid sample bounds".to_owned());
        }
        Ok(())
    }

    #[test]
    fn poison_audit_accepts_full_coverage_and_rejects_unhandled_or_misclassified_keys() {
        let json = r#"{
            "hidden_size": 128,
            "model_type": "demo",
            "nested": { "theta": 10000.0, "rope_type": "default" }
        }"#;
        let nested = &["nested"];
        let non_inf = &["model_type", "nested.rope_type"];

        assert_all_keys_accounted("sample", json, nested, non_inf, parse_sample);
        assert_rejects_unknown_key(
            "sample",
            json,
            Some("nested"),
            nested,
            non_inf,
            parse_sample,
        );

        // Consumed key listed in NON_INFERENCE_KEYS must be rejected.
        let misclassified = check_all_keys_accounted(
            "sample",
            json,
            nested,
            &["hidden_size", "model_type", "nested.rope_type"],
            parse_sample,
        )
        .expect_err("consumed key in NON_INFERENCE_KEYS must fail");
        assert!(misclassified.iter().any(|e| e.contains("hidden_size")));
    }
}
