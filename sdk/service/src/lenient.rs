//! Reading a value that another build wrote, whose types may name fields this build's types no
//! longer have: a struct's field that the reading type does not name is skipped, never refused,
//! even by a type that refuses unknown fields (`#[serde(deny_unknown_fields)]`).
//!
//! The adapter wraps any serde [`Deserializer`] and stays in place through every nested value
//! the target type reads. A struct names its fields, aliases included, when it asks for a map
//! (`Deserializer::deserialize_struct`); the adapter reads each key and skips the value of one
//! that is not among them before the struct's own visitor sees it. A plain map, a sequence and
//! an enum's variants are read as they are, so a variant this build does not know is still
//! refused.
//!
//! Serde buffers an internally tagged or untagged enum (`#[serde(tag = ..)]`,
//! `#[serde(untagged)]`) and a struct with a flattened field before it reads them, outside the
//! adapter: inside those, an unknown field is refused as the type states.
//!
//! A boundary between two builds reads through it, such as the handoff of a hot restart. A
//! value a user states, such as a package's options, is read strictly instead, so a misspelled
//! option is refused.

use std::fmt;

use serde::de::{
    self, DeserializeSeed, Deserializer, EnumAccess, IntoDeserializer as _, MapAccess, SeqAccess,
    VariantAccess, Visitor,
};

/// The `T` that `deserializer` reads, with every field `T` and the types it holds do not name
/// skipped.
///
/// # Errors
///
/// Fails as `T::deserialize` does on everything else: a value of another type, a missing field,
/// an unknown enum variant.
pub fn deserialize<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: de::Deserialize<'de>,
    D: Deserializer<'de>,
{
    T::deserialize(Lenient(deserializer))
}

/// A deserializer that hands each visitor a [`SkippingVisitor`] wrapper, so the adapter reaches every
/// nested value.
struct Lenient<D>(D);

/// A visitor `inner` that reads a map's keys against `fields`, the names of the struct that asked
/// for it; `None` for a value that is not a struct.
struct SkippingVisitor<V> {
    inner: V,
    fields: Option<&'static [&'static str]>,
}

impl<V> SkippingVisitor<V> {
    fn of(inner: V) -> Self {
        Self {
            inner,
            fields: None,
        }
    }
}

/// A seed whose deserializer is wrapped as well, for the elements, values and variant contents
/// the target type reads through seeds.
struct Seed<S>(S);

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for Seed<S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<S::Value, D::Error> {
        self.0.deserialize(Lenient(deserializer))
    }
}

macro_rules! forward_deserialize {
    ($($method:ident),* $(,)?) => {
        $(
            fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
                self.0.$method(SkippingVisitor::of(visitor))
            }
        )*
    };
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Lenient<D> {
    type Error = D::Error;

    forward_deserialize!(
        deserialize_any,
        deserialize_bool,
        deserialize_i8,
        deserialize_i16,
        deserialize_i32,
        deserialize_i64,
        deserialize_i128,
        deserialize_u8,
        deserialize_u16,
        deserialize_u32,
        deserialize_u64,
        deserialize_u128,
        deserialize_f32,
        deserialize_f64,
        deserialize_char,
        deserialize_str,
        deserialize_string,
        deserialize_bytes,
        deserialize_byte_buf,
        deserialize_option,
        deserialize_unit,
        deserialize_seq,
        deserialize_map,
        deserialize_identifier,
        deserialize_ignored_any,
    );

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_unit_struct(name, SkippingVisitor::of(visitor))
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_newtype_struct(name, SkippingVisitor::of(visitor))
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple(len, SkippingVisitor::of(visitor))
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_tuple_struct(name, len, SkippingVisitor::of(visitor))
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        let visiting = SkippingVisitor {
            inner: visitor,
            fields: Some(fields),
        };
        self.0.deserialize_struct(name, fields, visiting)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_enum(name, variants, SkippingVisitor::of(visitor))
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! forward_visit {
    ($($method:ident($type:ty)),* $(,)?) => {
        $(
            fn $method<E: de::Error>(self, value: $type) -> Result<V::Value, E> {
                self.inner.$method(value)
            }
        )*
    };
}

impl<'de, V: Visitor<'de>> Visitor<'de> for SkippingVisitor<V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.expecting(formatter)
    }

    forward_visit!(
        visit_bool(bool),
        visit_i8(i8),
        visit_i16(i16),
        visit_i32(i32),
        visit_i64(i64),
        visit_i128(i128),
        visit_u8(u8),
        visit_u16(u16),
        visit_u32(u32),
        visit_u64(u64),
        visit_u128(u128),
        visit_f32(f32),
        visit_f64(f64),
        visit_char(char),
        visit_str(&str),
        visit_borrowed_str(&'de str),
        visit_string(String),
        visit_bytes(&[u8]),
        visit_borrowed_bytes(&'de [u8]),
        visit_byte_buf(Vec<u8>),
    );

    fn visit_none<E: de::Error>(self) -> Result<V::Value, E> {
        self.inner.visit_none()
    }

    fn visit_unit<E: de::Error>(self) -> Result<V::Value, E> {
        self.inner.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<V::Value, D::Error> {
        self.inner.visit_some(Lenient(deserializer))
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<V::Value, D::Error> {
        self.inner.visit_newtype_struct(Lenient(deserializer))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<V::Value, A::Error> {
        self.inner.visit_seq(Sequence(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        self.inner.visit_map(Map {
            inner: map,
            fields: self.fields,
        })
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<V::Value, A::Error> {
        self.inner.visit_enum(Enum(data))
    }
}

struct Sequence<A>(A);

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Sequence<A> {
    type Error = A::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, A::Error> {
        self.0.next_element_seed(Seed(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

/// A map read for a struct whose names are `fields` skips each entry whose key is a name
/// outside them; a plain map (`fields` is `None`) is read whole.
struct Map<A> {
    inner: A,
    fields: Option<&'static [&'static str]>,
}

/// A key of a struct's map: its field's name, or its index in a positional encoding.
enum Key {
    Name(String),
    Index(u64),
}

impl<'de> de::Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl Visitor<'_> for KeyVisitor {
            type Value = Key;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a field's name or index")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<Key, E> {
                Ok(Key::Name(name.to_owned()))
            }

            fn visit_bytes<E: de::Error>(self, name: &[u8]) -> Result<Key, E> {
                std::str::from_utf8(name)
                    .map(|name| Key::Name(name.to_owned()))
                    .map_err(|_| E::invalid_value(de::Unexpected::Bytes(name), &self))
            }

            fn visit_u64<E: de::Error>(self, index: u64) -> Result<Key, E> {
                Ok(Key::Index(index))
            }
        }

        deserializer.deserialize_identifier(KeyVisitor)
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for Map<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        let Some(fields) = self.fields else {
            return self.inner.next_key_seed(Seed(seed));
        };
        // Each unknown entry's value is read and dropped, then the next key is read; the struct's
        // visitor sees only the keys it names.
        loop {
            match self.inner.next_key::<Key>()? {
                None => return Ok(None),
                Some(Key::Name(name)) if !fields.contains(&name.as_str()) => {
                    self.inner.next_value::<de::IgnoredAny>()?;
                }
                Some(Key::Name(name)) => {
                    return seed.deserialize(name.into_deserializer()).map(Some);
                }
                Some(Key::Index(index)) => {
                    return seed.deserialize(index.into_deserializer()).map(Some);
                }
            }
        }
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        self.inner.next_value_seed(Seed(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        // Skipped entries make the count an upper bound only.
        self.fields.map_or_else(|| self.inner.size_hint(), |_| None)
    }
}

struct Enum<A>(A);

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for Enum<A> {
    type Error = A::Error;
    type Variant = Variant<A::Variant>;

    fn variant_seed<S: DeserializeSeed<'de>>(
        self,
        seed: S,
    ) -> Result<(S::Value, Self::Variant), A::Error> {
        let (value, variant) = self.0.variant_seed(seed)?;
        Ok((value, Variant(variant)))
    }
}

struct Variant<A>(A);

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Variant<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<S: DeserializeSeed<'de>>(self, seed: S) -> Result<S::Value, A::Error> {
        self.0.newtype_variant_seed(Seed(seed))
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, SkippingVisitor::of(visitor))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        let visiting = SkippingVisitor {
            inner: visitor,
            fields: Some(fields),
        };
        self.0.struct_variant(fields, visiting)
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Inner {
        kept: u32,
        #[serde(alias = "earlier")]
        named: Option<String>,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    enum Shape {
        Square { side: u32 },
        Wrapped(Inner),
    }

    #[derive(Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Outer {
        inner: Option<Inner>,
        list: Vec<Inner>,
        table: std::collections::BTreeMap<String, u32>,
        shapes: Vec<Shape>,
    }

    fn read(value: serde_json::Value) -> Result<Outer, serde_json::Error> {
        deserialize(value)
    }

    /// Fields the reading types do not name are skipped at every depth, under an option, a
    /// sequence and an enum's variants, while a plain map keeps every entry and an alias still
    /// reads as its field.
    #[test]
    fn a_field_the_reader_does_not_name_is_skipped_at_every_depth() {
        let written = serde_json::json!({
            "inner": {"kept": 1, "removed": [1, 2]},
            "list": [{"kept": 2, "earlier": "a", "removed": {"x": 1}}],
            "table": {"one": 1, "two": 2},
            "shapes": [
                {"Square": {"side": 3, "removed": true}},
                {"Wrapped": {"kept": 4, "removed": null}},
            ],
            "removed": "at the top",
        });
        let read = read(written).unwrap();
        assert_eq!(
            read,
            Outer {
                inner: Some(Inner {
                    kept: 1,
                    named: None
                }),
                list: vec![Inner {
                    kept: 2,
                    named: Some("a".to_owned())
                }],
                table: [("one".to_owned(), 1), ("two".to_owned(), 2)].into(),
                shapes: vec![
                    Shape::Square { side: 3 },
                    Shape::Wrapped(Inner {
                        kept: 4,
                        named: None
                    }),
                ],
            }
        );
    }

    /// Leniency covers unknown fields only: a missing field, a value of another type and an
    /// unknown variant are still refused.
    #[test]
    fn everything_but_an_unknown_field_is_refused_as_the_type_states() {
        let base = || {
            serde_json::json!({
                "inner": null, "list": [], "table": {}, "shapes": [],
            })
        };
        let mut missing = base();
        missing.as_object_mut().unwrap().remove("list");
        assert!(read(missing).is_err());
        let mut mistyped = base();
        mistyped["list"] = serde_json::json!("not a list");
        assert!(read(mistyped).is_err());
        let mut unknown_variant = base();
        unknown_variant["shapes"] = serde_json::json!([{"Circle": {"radius": 1}}]);
        assert!(read(unknown_variant).is_err());
        assert!(read(base()).is_ok());
    }
}
