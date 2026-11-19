//! The wire between a program host and a program module: every message is JSON of the
//! corresponding type, as serde's derive writes it, in a buffer of the module's linear memory,
//! and a reply is a buffer the module allocated, packed as `ptr << 32 | len` (`0` for an empty
//! reply), which the host frees with the module's `free` export ([`crate::program`]).

use serde::Serialize;
use serde::de::DeserializeOwned;

/// Packs a reply buffer's pointer and length.
pub fn pack(ptr: u32, len: u32) -> u64 {
    (u64::from(ptr) << 32) | u64::from(len)
}

/// Splits a packed reply; `None` is the empty reply.
pub fn unpack(reply: u64) -> Option<(u32, u32)> {
    if reply == 0 {
        return None;
    }
    Some(((reply >> 32) as u32, reply as u32))
}

/// Encodes a message for the module's linear memory.
pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, serde_json::Error> {
    serde_json::to_vec(value)
}

/// Decodes a message from the module's linear memory.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, serde_json::Error> {
    serde_json::from_slice(bytes)
}
