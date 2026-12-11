//! Schema-fingerprinted soft-state checkpoint encoding for schedules.
//!
//! Every checkpoint payload type is declared with [`checkpoint_state!`], which derives both
//! `serde::{Serialize, Deserialize}` and a compile-time 64-bit structural [`Schema::FINGERPRINT`]
//! over the struct name, field count, field names, declaration order, and recursive field type
//! fingerprints. Adding, removing, renaming, reordering, or retyping any field (including inside
//! nested state types) automatically changes the wire fingerprint without hand-maintained version
//! numbers, preventing cross-version state corruption during schedule hot swaps.

use serde::Serialize;
use serde::de::DeserializeOwned;

/// FNV-1a 64-bit offset basis.
pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Wire header size: 4-byte policy magic tag + 8-byte little-endian schema fingerprint.
const HEADER_LEN: usize = 4 + 8;

/// Mixes length-prefixed `bytes` into an FNV-1a 64-bit accumulator so concatenated field names
/// never collide across boundaries.
pub(crate) const fn mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    hash = mix_u64(hash, bytes.len() as u64);
    let mut index = 0;
    while index < bytes.len() {
        hash ^= bytes[index] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        index += 1;
    }
    hash
}

/// Mixes one little-endian `u64` into an FNV-1a 64-bit accumulator.
pub(crate) const fn mix_u64(mut hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    let mut index = 0;
    while index < bytes.len() {
        hash ^= bytes[index] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        index += 1;
    }
    hash
}

/// Compile-time structural fingerprint of a serializable checkpoint state type.
pub(crate) trait Schema {
    /// Deterministic 64-bit fingerprint derived solely from the type's serialized shape.
    const FINGERPRINT: u64;
}

macro_rules! impl_primitive_schema {
    ($($ty:ty => $tag:literal),* $(,)?) => {
        $(
            impl Schema for $ty {
                const FINGERPRINT: u64 = mix_bytes(FNV_OFFSET, $tag.as_bytes());
            }
        )*
    };
}

impl_primitive_schema! {
    bool => "bool",
    u8 => "u8",
    u16 => "u16",
    u32 => "u32",
    u64 => "u64",
    i32 => "i32",
    i64 => "i64",
    f32 => "f32",
    f64 => "f64",
    String => "String",
}

impl<T: Schema> Schema for Option<T> {
    const FINGERPRINT: u64 = mix_u64(mix_bytes(FNV_OFFSET, b"Option"), T::FINGERPRINT);
}

impl<T: Schema> Schema for Vec<T> {
    const FINGERPRINT: u64 = mix_u64(mix_bytes(FNV_OFFSET, b"Vec"), T::FINGERPRINT);
}

impl<A: Schema, B: Schema> Schema for (A, B) {
    const FINGERPRINT: u64 = {
        let mut hash = mix_bytes(FNV_OFFSET, b"Tuple2");
        hash = mix_u64(hash, A::FINGERPRINT);
        mix_u64(hash, B::FINGERPRINT)
    };
}

impl<A: Schema, B: Schema, C: Schema, D: Schema> Schema for (A, B, C, D) {
    const FINGERPRINT: u64 = {
        let mut hash = mix_bytes(FNV_OFFSET, b"Tuple4");
        hash = mix_u64(hash, A::FINGERPRINT);
        hash = mix_u64(hash, B::FINGERPRINT);
        hash = mix_u64(hash, C::FINGERPRINT);
        mix_u64(hash, D::FINGERPRINT)
    };
}

/// Declares a checkpoint state struct with automatic `serde::{Serialize, Deserialize}` and a
/// compile-time [`Schema::FINGERPRINT`] derived from its exact name, field names, field order,
/// and recursive field type fingerprints.
macro_rules! checkpoint_state {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $fvis:vis $field:ident : $ty:ty
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(serde::Serialize, serde::Deserialize)]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                $fvis $field: $ty,
            )+
        }

        impl $crate::checkpoint::Schema for $name {
            const FINGERPRINT: u64 = {
                let mut hash = $crate::checkpoint::mix_bytes(
                    $crate::checkpoint::FNV_OFFSET,
                    stringify!($name).as_bytes(),
                );
                let mut count: u64 = 0;
                $(
                    hash = $crate::checkpoint::mix_bytes(hash, stringify!($field).as_bytes());
                    hash = $crate::checkpoint::mix_u64(
                        hash,
                        <$ty as $crate::checkpoint::Schema>::FINGERPRINT,
                    );
                    count += 1;
                )+
                $crate::checkpoint::mix_u64(hash, count)
            };
        }
    };
}

pub(crate) use checkpoint_state;

/// Encodes `value` under `[magic: 4][T::FINGERPRINT: 8][postcard payload]`.
pub(crate) fn encode<T: Schema + Serialize>(magic: [u8; 4], value: &T) -> Vec<u8> {
    let Ok(payload) = hlse::abi::encode(value) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&magic);
    out.extend_from_slice(&T::FINGERPRINT.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

/// Decodes a payload produced by [`encode`], returning `None` when the magic tag, shape-derived
/// schema fingerprint, or serialized bytes do not match `T`.
pub(crate) fn decode<T: Schema + DeserializeOwned>(magic: [u8; 4], bytes: &[u8]) -> Option<T> {
    if bytes.len() < HEADER_LEN || bytes[..4] != magic {
        return None;
    }
    let stored = u64::from_le_bytes(bytes[4..HEADER_LEN].try_into().ok()?);
    if stored != T::FINGERPRINT {
        return None;
    }
    hlse::abi::decode(&bytes[HEADER_LEN..]).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    checkpoint_state! {
        #[derive(Clone, Debug, PartialEq)]
        struct NestedV1 {
            flag: bool,
        }
    }

    checkpoint_state! {
        #[derive(Clone, Debug, PartialEq)]
        struct NestedV2 {
            flag: bool,
            deficit: i64,
        }
    }

    #[test]
    fn schema_fingerprint_changes_on_any_structural_edit_and_rejects_mismatched_bytes() {
        checkpoint_state! {
            #[derive(Debug, PartialEq)]
            struct Base {
                prefill: Option<u64>,
                tuned: Option<u64>,
            }
        }
        checkpoint_state! {
            #[derive(Debug, PartialEq)]
            struct AddedField {
                prefill: Option<u64>,
                tuned: Option<u64>,
                turn: bool,
            }
        }
        checkpoint_state! {
            #[derive(Debug, PartialEq)]
            struct Reordered {
                tuned: Option<u64>,
                prefill: Option<u64>,
            }
        }
        checkpoint_state! {
            #[derive(Debug, PartialEq)]
            struct Retyped {
                prefill: Option<u32>,
                tuned: Option<u64>,
            }
        }
        checkpoint_state! {
            #[derive(Debug, PartialEq)]
            struct ParentWithV1 {
                inner: NestedV1,
            }
        }
        checkpoint_state! {
            #[derive(Debug, PartialEq)]
            struct ParentWithV2 {
                inner: NestedV2,
            }
        }

        // Same struct name in separate scopes with added/reordered/retyped fields still produces
        // distinct fingerprints because field names, order, count, and nested types are hashed.
        mod v1 {
            checkpoint_state! {
                #[derive(Debug, PartialEq)]
                pub(super) struct SameName {
                    pub(super) a: u64,
                    pub(super) b: u64,
                }
            }
        }
        mod v2_added {
            checkpoint_state! {
                #[derive(Debug, PartialEq)]
                pub(super) struct SameName {
                    pub(super) a: u64,
                    pub(super) b: u64,
                    pub(super) c: bool,
                }
            }
        }
        mod v2_reordered {
            checkpoint_state! {
                #[derive(Debug, PartialEq)]
                pub(super) struct SameName {
                    pub(super) b: u64,
                    pub(super) a: u64,
                }
            }
        }
        mod v2_retyped {
            checkpoint_state! {
                #[derive(Debug, PartialEq)]
                pub(super) struct SameName {
                    pub(super) a: u32,
                    pub(super) b: u64,
                }
            }
        }

        assert_ne!(Base::FINGERPRINT, AddedField::FINGERPRINT);
        assert_ne!(Base::FINGERPRINT, Reordered::FINGERPRINT);
        assert_ne!(Base::FINGERPRINT, Retyped::FINGERPRINT);
        assert_ne!(ParentWithV1::FINGERPRINT, ParentWithV2::FINGERPRINT);
        assert_ne!(v1::SameName::FINGERPRINT, v2_added::SameName::FINGERPRINT);
        assert_ne!(
            v1::SameName::FINGERPRINT,
            v2_reordered::SameName::FINGERPRINT
        );
        assert_ne!(v1::SameName::FINGERPRINT, v2_retyped::SameName::FINGERPRINT);

        let magic = *b"TEST";
        let bytes = encode(magic, &v1::SameName { a: 7, b: 9 });
        assert_eq!(
            decode::<v1::SameName>(magic, &bytes),
            Some(v1::SameName { a: 7, b: 9 })
        );
        assert_eq!(decode::<v2_added::SameName>(magic, &bytes), None);
        assert_eq!(decode::<v2_reordered::SameName>(magic, &bytes), None);
        assert_eq!(decode::<v2_retyped::SameName>(magic, &bytes), None);
        assert_eq!(decode::<v1::SameName>(*b"OTHR", &bytes), None);

        // Legacy `[magic][1u8][...]` format is rejected cleanly.
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&magic);
        legacy.push(1);
        legacy.extend_from_slice(&7_u64.to_le_bytes());
        legacy.extend_from_slice(&9_u64.to_le_bytes());
        assert_eq!(decode::<v1::SameName>(magic, &legacy), None);
    }
}
