//! The keys of the state the Storage Server keeps.
//!
//! Pure SHA-256 key computation lives in [`evoserve_core::key`]; this module re-exports it and
//! adapts [`crate::Scope`] for private storage keys.

pub use evoserve_core::key::{
    Digest, Key, device_weight, encoder_output, encoder_page, isolation, keyed_by_writer,
    latent_content, latent_seed, page_key, page_root, page_seed, page_seed_with_writer, weight,
    weight_with_writer,
};

/// The key of the private storage `name` of `bytes` bytes that the worker of `scope` created in
/// `epoch` on the GPU of identity `gpu`: a restarted main process of the same scope and epoch
/// maps it again.
pub fn exclusive(scope: &crate::Scope, name: &str, bytes: u64, gpu: &[u8; 16], epoch: u64) -> Key {
    evoserve_core::key::exclusive(
        &scope.deployment,
        &scope.group,
        scope.rank,
        name,
        bytes,
        gpu,
        epoch,
    )
}
