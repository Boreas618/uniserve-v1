//! Strict reading of a checkpoint's JSON configuration into typed values for quantization
//! declarations and manifests (`crate::load::format`).

use serde_json::{Map, Value};

use crate::error::{Error, Result};

/// One JSON object of a checkpoint configuration, and the document it was read from.
#[derive(Clone, Debug)]
pub(crate) struct Fields<'a> {
    owner: String,
    values: &'a Map<String, Value>,
}

impl<'a> Fields<'a> {
    /// The fields of `value`, which must be a JSON object, read as `owner`.
    pub(crate) fn of(owner: impl Into<String>, value: &'a Value) -> Result<Self> {
        let owner = owner.into();
        match value.as_object() {
            Some(values) => Ok(Self { owner, values }),
            None => Err(Error::config(owner, "", "must be a JSON object")),
        }
    }

    /// The document this object belongs to, as refusals name it.
    pub(crate) fn owner(&self) -> &str {
        &self.owner
    }

    /// Whether the object states `key` with a value other than `null`.
    fn contains(&self, key: &str) -> bool {
        !matches!(self.values.get(key), None | Some(Value::Null))
    }

    /// The keys the object states, in the document's order.
    pub(crate) fn keys(&self) -> impl Iterator<Item = &'a str> + use<'a> {
        self.values.keys().map(String::as_str)
    }

    /// The raw value of `key`, ignoring `null`.
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.values.get(key).filter(|value| !value.is_null())
    }

    /// The refusal of `key` for `problem`.
    pub(crate) fn refuse(&self, key: &str, problem: impl Into<String>) -> Error {
        Error::config(self.owner.clone(), key, problem)
    }

    /// The value of a required field.
    fn member(&self, key: &str) -> Result<&'a Value> {
        self.get(key).ok_or_else(|| self.refuse(key, "is missing"))
    }

    /// The nested object a required field holds.
    pub(crate) fn object(&self, key: &str) -> Result<Fields<'a>> {
        Fields::of(format!("{}.{key}", self.owner), self.member(key)?)
    }

    /// A required positive integer that fits a `u32`.
    pub(crate) fn count(&self, key: &str) -> Result<u32> {
        let value = self.index(key)?;
        if value == 0 {
            return Err(self.refuse(key, "must be a positive integer, got 0"));
        }
        Ok(value)
    }

    /// A required non-negative integer that fits a `u32`.
    pub(crate) fn index(&self, key: &str) -> Result<u32> {
        self.member(key)?
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| self.refuse(key, "must be a non-negative integer"))
    }

    /// An optional non-negative integer that fits a `u32`.
    pub(crate) fn optional_index(&self, key: &str) -> Result<Option<u32>> {
        if self.contains(key) {
            self.index(key).map(Some)
        } else {
            Ok(None)
        }
    }

    /// A required finite positive number.
    pub(crate) fn positive(&self, key: &str) -> Result<f64> {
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

    /// A required string.
    pub(crate) fn text(&self, key: &str) -> Result<&'a str> {
        self.member(key)?
            .as_str()
            .ok_or_else(|| self.refuse(key, "must be a string"))
    }

    /// A required boolean.
    pub(crate) fn flag(&self, key: &str) -> Result<bool> {
        self.member(key)?
            .as_bool()
            .ok_or_else(|| self.refuse(key, "must be a boolean"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(text: &str) -> Value {
        serde_json::from_str(text).expect("a fixture is JSON")
    }

    #[test]
    fn a_required_field_is_refused_by_its_document_and_key() {
        let value = document(r#"{"depth": 0, "width": "wide", "nested": {"heads": 4}}"#);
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
    }

    #[test]
    fn optional_index_handles_absent_null_and_typed_values() {
        let value = document(r#"{"group": null, "size": 16, "bad": "one"}"#);
        let fields = Fields::of("config.json", &value).unwrap();
        assert_eq!(fields.optional_index("group").unwrap(), None);
        assert_eq!(fields.optional_index("missing").unwrap(), None);
        assert_eq!(fields.optional_index("size").unwrap(), Some(16));
        assert!(fields.optional_index("bad").is_err());
    }
}
