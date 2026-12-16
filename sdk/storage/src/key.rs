//! The keys of the state the Storage Server keeps.
//!
//! Pure SHA-256 key computation lives in [`hlse_core::key`]; this module re-exports it and
//! adapts [`crate::Scope`] for private storage keys.

pub use hlse_core::key::{
    Digest, Key, device_weight, encoder_output, encoder_page, isolation, keyed_by_writer,
    latent_content, latent_seed, page_key, page_root, page_seed, page_seed_with_writer, weight,
    weight_with_writer,
};

/// Device KV cache tier bit in cache-view updates (`bit 0`).
pub const CACHE_TIER_DEVICE: u8 = 1 << 0;

/// Host KV cache tier bit in cache-view updates (`bit 1`).
pub const CACHE_TIER_HOST: u8 = 1 << 1;

/// Expected in-flight prefix block bit in daemon-to-router cache-view updates (`bit 2`).
pub const CACHE_TIER_EXPECTED: u8 = 1 << 2;

/// Truncates a 32-byte block key to its little-endian 64-bit prefix for compact cache-view
/// tracking and routing lookups.
#[inline]
#[must_use]
pub fn key_prefix(key: &[u8; 32]) -> u64 {
    u64::from_le_bytes([
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
    ])
}

/// Builds the canonical per-request block-key isolation salt from an optional tenant isolation
/// key and an optional adapter ID. The computation identity is not part of the salt: every key
/// covers the serving declaration's computation digest (`Contexts::computation`) on its own.
///
/// Shared by scheduler admission, cross-layout prefix seeding, daemon expected-block tracking,
/// and router prefix hit lookups so all four derive byte-identical block keys.
#[must_use]
pub fn isolation_salt(isolation_key: Option<u64>, adapter: u32) -> Vec<u8> {
    let mut salt = Vec::with_capacity(18);
    if let Some(key) = isolation_key {
        salt.push(1);
        salt.extend_from_slice(&key.to_le_bytes());
    }
    if adapter != 0 {
        salt.push(2);
        salt.extend_from_slice(&adapter.to_le_bytes());
    }
    salt
}

/// Compact description of one [`hlse_core::contexts::ContextDecl`] for block-key hashing and
/// prefix-hit depth calculation outside the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheContextDecl {
    /// `false` = [`hlse_core::contexts::Kind::Append`], `true` =
    /// [`hlse_core::contexts::Kind::Overwrite`].
    pub overwrite: bool,
    /// Sliding window in tokens (`0` = unbounded).
    pub window: u32,
}

impl From<&hlse_core::contexts::ContextDecl> for CacheContextDecl {
    fn from(decl: &hlse_core::contexts::ContextDecl) -> Self {
        Self {
            overwrite: matches!(decl.kind, hlse_core::contexts::Kind::Overwrite),
            window: u32::try_from(decl.window).unwrap_or(u32::MAX),
        }
    }
}

impl CacheContextDecl {
    /// Reconstructs the matching [`hlse_core::contexts::ContextDecl`] for `Chained::new` and
    /// [`hlse_core::contexts::ops_tier::prefix_hit_depth`].
    #[must_use]
    pub fn to_core(self) -> hlse_core::contexts::ContextDecl {
        let kind = if self.overwrite {
            hlse_core::contexts::Kind::Overwrite
        } else {
            hlse_core::contexts::Kind::Append
        };
        hlse_core::contexts::ContextDecl::new("", kind, self.window as usize, false)
    }
}

/// Identifies the exact block-key hashing domain of one scheduler so the daemon and router derive
/// byte-identical 64-bit block key prefixes and deduplicate SHA-256 hashing across schedulers
/// sharing the same scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheKeyScope {
    /// The serving declaration's 32-byte computation digest (`Contexts::computation`: the cache
    /// classes' page seeds under the active numerics), which every block key covers.
    pub computation: [u8; 32],
    /// Tokens per cache block (`Contexts::block_size()`).
    pub block_size: u32,
    /// Context declarations (`Contexts::decls()`).
    pub contexts: Vec<CacheContextDecl>,
}

/// Precomputed 64-bit block key prefixes for one text prompt under one [`CacheKeyScope`].
#[derive(Clone, Debug)]
pub struct PromptCacheKeys {
    decls: Vec<hlse_core::contexts::ContextDecl>,
    block_size: usize,
    prompt_len: usize,
    /// Per-context 64-bit key prefixes aligned with
    /// [`hlse_core::contexts::ops_tier::prefix_hit_depth`]:
    /// - For `Append`: `keys[c][k]` is block `k` (`k = 0 .. full_blocks`).
    /// - For `Overwrite`: `keys[c][0]` is `0` (unused) and `keys[c][j]` is the snapshot at depth
    ///   `j * block_size` (`j = 1 ..= full_blocks`).
    keys: Vec<Vec<u64>>,
}

impl PromptCacheKeys {
    /// Computes the exact scheduler block-key prefixes for `prompt` under `scope`, `isolation_key`,
    /// and `adapter`. Returns `None` when `scope` has zero block size or no contexts, or when
    /// `prompt` has fewer than `block_size` tokens.
    #[must_use]
    pub fn compute(
        scope: &CacheKeyScope,
        prompt: &[u32],
        isolation_key: Option<u64>,
        adapter: u32,
    ) -> Option<Self> {
        let block_size = scope.block_size as usize;
        if block_size == 0 || scope.contexts.is_empty() || prompt.len() < block_size {
            return None;
        }
        let computation = hlse_core::key::Key(scope.computation);
        let decls: Vec<hlse_core::contexts::ContextDecl> =
            scope.contexts.iter().map(|d| d.to_core()).collect();
        let salt = isolation_salt(isolation_key, adapter);
        let chained = hlse_core::contexts::Chained::new(
            salt,
            prompt.to_vec(),
            Vec::new(),
            block_size,
            computation,
            &decls,
        )?;
        let full_blocks = prompt.len() / block_size;
        let append_digests = chained.block_digests();
        let mut keys = Vec::with_capacity(decls.len());
        for (c, decl) in decls.iter().enumerate() {
            if matches!(decl.kind, hlse_core::contexts::Kind::Append) {
                let row = append_digests
                    .get(c)
                    .map(|digests| {
                        digests
                            .iter()
                            .take(full_blocks)
                            .map(|k| key_prefix(&k.0))
                            .collect()
                    })
                    .unwrap_or_default();
                keys.push(row);
            } else {
                let mut row = Vec::with_capacity(full_blocks + 1);
                row.push(0);
                for j in 1..=full_blocks {
                    let prefix = chained
                        .snapshot_digest(computation, c, j)
                        .map_or(0, |k| key_prefix(&k.0));
                    row.push(prefix);
                }
                keys.push(row);
            }
        }
        Some(Self {
            decls,
            block_size,
            prompt_len: prompt.len(),
            keys,
        })
    }

    /// Computes the exact cache-hit depth in tokens using the Verus-verified
    /// [`hlse_core::contexts::ops_tier::prefix_hit_depth`] rule against any key membership oracle
    /// `has_key`.
    #[must_use]
    pub fn hit_tokens(&self, has_key: impl Fn(u64) -> bool) -> u32 {
        let present: Vec<Vec<bool>> = self
            .decls
            .iter()
            .enumerate()
            .map(|(c, decl)| {
                if matches!(decl.kind, hlse_core::contexts::Kind::Append) {
                    self.keys[c].iter().map(|&k| has_key(k)).collect()
                } else {
                    self.keys[c]
                        .iter()
                        .enumerate()
                        .map(|(j, &k)| j > 0 && has_key(k))
                        .collect()
                }
            })
            .collect();
        let depth = hlse_core::contexts::prefix_hit_depth(
            &self.decls,
            self.block_size,
            self.prompt_len,
            &present,
        );
        u32::try_from(depth).unwrap_or(u32::MAX)
    }

    /// Returns the ordered 64-bit block key prefixes for context `context` (`0..full_blocks` for
    /// `Append`, or `[0, snap_1, ..., snap_full_blocks]` for `Overwrite`).
    #[must_use]
    pub fn context_keys(&self, context: usize) -> &[u64] {
        self.keys.get(context).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Returns every distinct 64-bit block key prefix this prompt is expected to publish once
    /// prefilled (covering all full blocks across every declared context).
    #[must_use]
    pub fn all_prefixes(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for (c, decl) in self.decls.iter().enumerate() {
            let iter = if matches!(decl.kind, hlse_core::contexts::Kind::Append) {
                self.keys[c].iter()
            } else {
                self.keys[c].get(1..).unwrap_or(&[]).iter()
            };
            out.extend(iter.copied());
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// The key of the private storage `name` of `bytes` bytes that the worker of `scope` created in
/// `epoch` on the GPU of identity `gpu`: a restarted main process of the same scope and epoch
/// maps it again.
pub fn exclusive(scope: &crate::Scope, name: &str, bytes: u64, gpu: &[u8; 16], epoch: u64) -> Key {
    hlse_core::key::exclusive(
        &scope.deployment,
        &scope.group,
        scope.rank,
        name,
        bytes,
        gpu,
        epoch,
    )
}

/// The Storage Server key of a zero-copy host-mapped read-only weight whose logical key is
/// `weight`, placed on `numa_node` (when known).
///
/// Distinct from [`device_weight`] (device HBM) and [`weight`] (`weights = "host"` streaming), so
/// ranks on the same NUMA node, hot-update successors, and in-process shadow sandboxes share one
/// physical `memfd` mapping with zero host-RAM duplication while ranks on distinct NUMA nodes keep
/// local NUMA-affine copies.
#[must_use]
pub fn host_weight(weight: &Key, numa_node: Option<u32>) -> Key {
    let mut digest = Digest::new(b"hlse.host-weight");
    digest.bytes(&weight.0);
    match numa_node {
        Some(node) => {
            digest.number(1);
            digest.number(u64::from(node));
        }
        None => {
            digest.number(0);
        }
    }
    Key(digest.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_weight_separates_numa_nodes_and_device_keys() {
        let logical = weight("model.layers.1.engram.embed.weight|host_mapped");
        let numa0 = host_weight(&logical, Some(0));
        let numa1 = host_weight(&logical, Some(1));
        let no_numa = host_weight(&logical, None);
        let gpu0 = device_weight(&logical, &[0u8; 16]);

        assert_ne!(numa0, numa1);
        assert_ne!(numa0, no_numa);
        assert_ne!(numa0, logical);
        assert_ne!(numa0, gpu0);
        assert_eq!(numa0, host_weight(&logical, Some(0)));
    }
}
