//! The randomness of a module: none it can draw on.
//!
//! A module reaches nothing but its host functions, and the interface gives it no entropy. A
//! library a package links may still seed its hash maps through `getrandom` (the JSON Schema
//! validator a tag tool call's values are typed with does), which a `wasm32-unknown-unknown`
//! build reaches through its `custom` backend (the workspace's `.cargo/config.toml` selects it for
//! this target). Such maps hold one request's own values, so their seed guards against nothing a
//! request does not already control: the backend fills every draw from one deterministic
//! SplitMix64 sequence, and no import of the JavaScript runtime the default wasm backend would
//! need is linked. It lives in this crate, the module's boundary with the base, so that no
//! package carries `unsafe` code.

use std::sync::atomic::{AtomicU64, Ordering};

/// The golden-ratio increment of SplitMix64.
const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The state of the sequence, advanced by every eight bytes drawn.
static STATE: AtomicU64 = AtomicU64::new(GAMMA);

/// The `getrandom` 0.3 custom backend: fills `len` bytes at `dest` from the sequence.
///
/// # Safety
///
/// `dest` points to `len` writable bytes, as `getrandom` guarantees its backend.
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    // SAFETY: the caller's obligation.
    let bytes = unsafe { std::slice::from_raw_parts_mut(dest, len) };
    for chunk in bytes.chunks_mut(8) {
        let mut word = STATE
            .fetch_add(GAMMA, Ordering::Relaxed)
            .wrapping_add(GAMMA);
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^= word >> 31;
        chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
    }
    Ok(())
}
