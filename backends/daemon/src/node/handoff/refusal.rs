//! Refusing a handoff: what the next image reads of a handoff before the rest, and the handoff it
//! gives back to the image that wrote it.
//!
//! The next image reads the [`Envelope`] first, which names the descriptors the exec kept and
//! the previous image's executable among them. Every later failure (a handoff this image cannot
//! read whole, or one it reads and does not accept) then hands the previous image its own
//! handoff back, refused, and that image goes on serving as it was. The handoff given back is
//! the bytes the previous image wrote with the refusal stated in them ([`refused`]), never this
//! image's encoding of what it read: this image may not have read every field the previous one
//! needs.

use std::os::fd::RawFd;

use compile::sysroot::Named;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap as _, SerializeSeq as _, Serializer};
use serde::{Deserialize, Serialize};

/// The fields of a leader's or a member's handoff that a refusal needs, which every image writes
/// under these names.
#[derive(Debug, Deserialize)]
pub(super) struct Envelope {
    /// Why the next image refused this handoff, set in a handoff given back ([`refused`]).
    #[serde(default)]
    pub(super) refused: Option<String>,
    /// The index in `descriptors` of the previous image's executable, which a refusal executes
    /// again; `None` for a handoff that names no image to go back to.
    #[serde(default)]
    pub(super) previous: Option<usize>,
    /// The sysroot the previous image's environment states, which its exec restores.
    #[serde(default)]
    pub(super) sysroot: Option<Named>,
    /// The descriptor numbers the exec kept, in the order the handoff indexes them.
    pub(super) descriptors: Vec<RawFd>,
}

/// The handoff `payload` with the refusal `reason` stated and no previous image named, as the
/// image that wrote `payload` reads it back: every other field is as that image wrote it.
///
/// # Errors
///
/// Fails when `payload` is not a MessagePack map.
pub(super) fn refused(payload: &[u8], reason: &str) -> anyhow::Result<Vec<u8>> {
    let Raw::Map(mut entries) = service::msgpack::decode::<Raw>(payload)? else {
        anyhow::bail!("the handoff is not a map of its fields");
    };
    entries.retain(
        |(key, _)| !matches!(key, Raw::Str(name) if name == "refused" || name == "previous"),
    );
    entries.push((Raw::Str("refused".to_owned()), Raw::Str(reason.to_owned())));
    entries.push((Raw::Str("previous".to_owned()), Raw::Nil));
    Ok(service::msgpack::encode(&Raw::Map(entries))?)
}

/// A MessagePack value as it was written, which encodes back to the same value: a handoff's
/// fields, whatever the image that wrote them named.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Raw {
    Nil,
    Bool(bool),
    Unsigned(u64),
    Signed(i64),
    F32(f32),
    F64(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<Raw>),
    /// A map's entries in the order they were written.
    Map(Vec<(Raw, Raw)>),
}

impl Serialize for Raw {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Nil => serializer.serialize_unit(),
            Self::Bool(value) => serializer.serialize_bool(*value),
            Self::Unsigned(value) => serializer.serialize_u64(*value),
            Self::Signed(value) => serializer.serialize_i64(*value),
            Self::F32(value) => serializer.serialize_f32(*value),
            Self::F64(value) => serializer.serialize_f64(*value),
            Self::Str(value) => serializer.serialize_str(value),
            Self::Bin(value) => serializer.serialize_bytes(value),
            Self::Array(values) => {
                let mut seq = serializer.serialize_seq(Some(values.len()))?;
                for value in values {
                    seq.serialize_element(value)?;
                }
                seq.end()
            }
            Self::Map(entries) => {
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in entries {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Raw {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(RawVisitor)
    }
}

struct RawVisitor;

impl<'de> Visitor<'de> for RawVisitor {
    type Value = Raw;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a MessagePack value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Raw, E> {
        Ok(Raw::Nil)
    }

    fn visit_none<E: de::Error>(self) -> Result<Raw, E> {
        Ok(Raw::Nil)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Raw, D::Error> {
        Raw::deserialize(deserializer)
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Raw, E> {
        Ok(Raw::Bool(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Raw, E> {
        Ok(Raw::Unsigned(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Raw, E> {
        Ok(Raw::Signed(value))
    }

    fn visit_f32<E: de::Error>(self, value: f32) -> Result<Raw, E> {
        Ok(Raw::F32(value))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Raw, E> {
        Ok(Raw::F64(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Raw, E> {
        Ok(Raw::Str(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Raw, E> {
        Ok(Raw::Str(value))
    }

    fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Raw, E> {
        Ok(Raw::Bin(value.to_vec()))
    }

    fn visit_byte_buf<E: de::Error>(self, value: Vec<u8>) -> Result<Raw, E> {
        Ok(Raw::Bin(value))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Raw, A::Error> {
        let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(value) = seq.next_element()? {
            values.push(value);
        }
        Ok(Raw::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Raw, A::Error> {
        let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0));
        while let Some(entry) = map.next_entry()? {
            entries.push(entry);
        }
        Ok(Raw::Map(entries))
    }
}
