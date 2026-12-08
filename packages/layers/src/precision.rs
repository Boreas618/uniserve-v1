//! The floating-point element type a checkpoint's model computes in, as its `config.json` states
//! it, normalized once at a model package's loading boundary.
//!
//! Transformers writes the type by its PyTorch name under `torch_dtype`, or under `dtype` from
//! Transformers 5 on. A model's typed config reads it into a [`DType`] field:
//!
//! ```text
//! #[serde(
//!     rename = "torch_dtype",
//!     alias = "dtype",
//!     default = "layers::precision::unstated",
//!     deserialize_with = "layers::precision::dtype"
//! )]
//! pub dtype: DType,
//! ```

use hlse::tensor::DType;
use serde::{Deserialize, Deserializer};

/// The element type of a checkpoint that states none: BF16.
pub fn unstated() -> DType {
    DType::Bf16
}

/// Reads a checkpoint's compute type: `bfloat16` (`bf16`) or `null` is BF16 ([`unstated`]),
/// `float16` (`f16`) is F16, and `float32` (`f32`) is F32. The model loads its floating weights
/// in this type (`Checkpoint::weights`), and its activations follow them.
///
/// # Errors
///
/// A value that is neither `null` nor one of the recognized dtype strings.
pub fn dtype<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DType, D::Error> {
    match Option::<String>::deserialize(deserializer)?.as_deref() {
        None | Some("bfloat16" | "bf16") => Ok(unstated()),
        Some("float16" | "f16") => Ok(DType::F16),
        Some("float32" | "f32") => Ok(DType::F32),
        Some(other) => Err(serde::de::Error::custom(format!(
            "unsupported compute dtype `{other}`; expected bfloat16/bf16, float16/f16, or \
             float32/f32"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use hlse::tensor::DType;
    use serde::Deserialize;

    /// A config with only the compute type, read as a model's typed config reads it.
    #[derive(Deserialize)]
    struct Stated {
        #[serde(
            rename = "torch_dtype",
            alias = "dtype",
            default = "super::unstated",
            deserialize_with = "super::dtype"
        )]
        dtype: DType,
    }

    fn read(json: &str) -> DType {
        serde_json::from_str::<Stated>(json)
            .expect("a config")
            .dtype
    }

    #[test]
    fn the_stated_pytorch_name_selects_the_type() {
        assert_eq!(read(r#"{"torch_dtype": "float16"}"#), DType::F16);
        assert_eq!(read(r#"{"torch_dtype": "f16"}"#), DType::F16);
        assert_eq!(read(r#"{"torch_dtype": "float32"}"#), DType::F32);
        assert_eq!(read(r#"{"torch_dtype": "f32"}"#), DType::F32);
        assert_eq!(read(r#"{"torch_dtype": "bfloat16"}"#), DType::Bf16);
        assert_eq!(read(r#"{"torch_dtype": "bf16"}"#), DType::Bf16);
        assert_eq!(read(r#"{"dtype": "float16"}"#), DType::F16);
    }

    #[test]
    fn an_absent_or_null_type_is_bf16() {
        assert_eq!(read("{}"), DType::Bf16);
        assert_eq!(read(r#"{"torch_dtype": null}"#), DType::Bf16);
    }

    #[test]
    fn unknown_dtype_names_are_rejected() {
        for json in [
            r#"{"torch_dtype": "float8"}"#,
            r#"{"torch_dtype": "bflaot16"}"#,
            r#"{"dtype": ""}"#,
        ] {
            let err = serde_json::from_str::<Stated>(json)
                .err()
                .expect("unknown dtype must fail");
            assert!(
                err.to_string().contains("unsupported compute dtype"),
                "{err}"
            );
        }
    }
}
