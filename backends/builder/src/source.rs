//! Resolved kernel source files, toolchain classification, and compile-request value encoding.
//!
//! Kernel source descriptors ([`hlse::compute::Source`]) and compile constants
//! ([`hlse::compute::Value`]) are defined once in `hlse::compute`. This module holds the
//! compile-cache counterparts specific to resolved source texts written into a compile workspace:
//! [`File`], [`Kind`], and the JSON value serializer shared by [`crate::Key`] and
//! [`crate::Jobs`].

use std::fmt;

use hlse::compute::{Source, Value};
use serde::Serialize;

/// One resolved file of a kernel source, written into the compile job's workspace at `path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct File<S = &'static str> {
    /// The file's path relative to the workspace, as the source's modules name it.
    pub path: S,
    /// The file's text.
    pub text: S,
}

/// A toolchain of the compile environment: what compiles one kind of [`Source`], and what a
/// compile job of it reserves of the host's memory (`builder_config.peak_memory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Triton,
    CuteDsl,
    Nvcc,
}

impl Kind {
    /// The toolchain that compiles `source`.
    pub const fn of<S, F>(source: &Source<S, F>) -> Self {
        match source {
            Source::Triton { .. } => Self::Triton,
            Source::CuteDsl { .. } => Self::CuteDsl,
            Source::Cuda { .. } => Self::Nvcc,
        }
    }

    /// The kind as the compile request names it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Triton => "triton",
            Self::CuteDsl => "cute_dsl",
            Self::Nvcc => "cuda",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Serializes an [`hlse::compute::Value`] in the untagged JSON form required by compile-cache key
/// digests ([`crate::Key`]) and Python compile requests (`hlse_compile.request.Request`): JSON's
/// own number, boolean, string, or array, and a Triton argument type as
/// `{"type": ..., "aligned": ...}`.
pub(crate) struct JsonValue<'a, S>(pub(crate) &'a Value<S>);

impl<S: AsRef<str>> Serialize for JsonValue<'_, S> {
    fn serialize<Ser: serde::Serializer>(
        &self,
        serializer: Ser,
    ) -> std::result::Result<Ser::Ok, Ser::Error> {
        use serde::ser::SerializeMap;

        match self.0 {
            Value::Integer(value) => serializer.serialize_i64(*value),
            Value::Float(value) => {
                if !value.is_finite() {
                    return Err(serde::ser::Error::custom(format!(
                        "non-finite float constant {value} cannot be represented in JSON"
                    )));
                }
                serializer.serialize_f64(*value)
            }
            Value::Bool(value) => serializer.serialize_bool(*value),
            Value::Text(value) => serializer.serialize_str(value.as_ref()),
            Value::List(values) => values.serialize(serializer),
            Value::Type { name, aligned } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", name.as_ref())?;
                map.serialize_entry("aligned", aligned)?;
                map.end()
            }
        }
    }
}
