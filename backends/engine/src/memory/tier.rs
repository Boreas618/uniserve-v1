//! Storage tier backend registrations (`specs/core.md` §5.1, §5.2, §5.4).
//!
//! Blocks outside device memory live in registered `Tier` implementations (`uniserve::tier::Tier`):
//! host memory is a native backend registration (`"host"`), and packages (such as `packages/mock`
//! registering `"mock"`) supply additional tiers over the exact same interface (`holds`, `get`,
//! `put`).
//!
//! Keeping both `"host"` (native host memory) and `"mock"` (deterministic filled tier) behind the
//! same trait ensures `Tier` always has at least two registrations tested in lightweight checks
//! (§5.4) and lets mock deployments skip prompt prefill without any mock mode in the base.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use uniserve_core::Key;

use crate::error::{Error, Result};

/// One native or package-backed storage tier outside device memory (`uniserve::tier::Tier`).
pub trait TierBackend: Send + Sync {
    /// Registration key of this tier (e.g., `"host"`, `"mock"`, `"remote/mooncake"`).
    fn name(&self) -> &str;

    /// Whether this tier currently holds the shared block identified by `key`.
    fn holds(&self, key: &Key) -> bool;

    /// Reads the block identified by `key` into `dst`, a private byte buffer allocated by the base.
    fn get(&self, key: &Key, dst: &mut [u8]) -> Result<()>;

    /// Stores the immutable content of `src` under `key`.
    fn put(&self, key: &Key, src: &[u8]) -> Result<()>;
}

/// Built-in host-memory tier (`"host"`): keeps evicted shared blocks in host RAM keyed by digest.
#[derive(Default)]
pub struct HostMemoryTier {
    name: String,
    blocks: RwLock<HashMap<Key, Vec<u8>>>,
    capacity_bytes: usize,
    used_bytes: RwLock<usize>,
}

impl HostMemoryTier {
    /// Creates a host-memory tier storing up to `capacity_bytes` of shared blocks.
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            name: "host".to_owned(),
            blocks: RwLock::new(HashMap::new()),
            capacity_bytes,
            used_bytes: RwLock::new(0),
        }
    }

    /// Number of blocks currently retained in host memory.
    pub fn len(&self) -> usize {
        self.blocks.read().map(|b| b.len()).unwrap_or(0)
    }

    /// Whether no blocks are currently retained.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl TierBackend for HostMemoryTier {
    fn name(&self) -> &str {
        &self.name
    }

    fn holds(&self, key: &Key) -> bool {
        self.blocks
            .read()
            .map(|b| b.contains_key(key))
            .unwrap_or(false)
    }

    fn get(&self, key: &Key, dst: &mut [u8]) -> Result<()> {
        let blocks = self
            .blocks
            .read()
            .map_err(|_| Error::Invariant("host tier lock poisoned".into()))?;
        let Some(bytes) = blocks.get(key) else {
            return Err(Error::Invalid("requested key is not in host tier".into()));
        };
        if bytes.len() != dst.len() {
            return Err(Error::Invalid(format!(
                "host tier block length {} does not match destination buffer {}",
                bytes.len(),
                dst.len()
            )));
        }
        dst.copy_from_slice(bytes);
        Ok(())
    }

    fn put(&self, key: &Key, src: &[u8]) -> Result<()> {
        let mut blocks = self
            .blocks
            .write()
            .map_err(|_| Error::Invariant("host tier lock poisoned".into()))?;
        let mut used = self
            .used_bytes
            .write()
            .map_err(|_| Error::Invariant("host tier usage lock poisoned".into()))?;
        if blocks.contains_key(key) {
            return Ok(());
        }
        if self.capacity_bytes > 0 && src.len() > self.capacity_bytes {
            return Err(Error::Invalid(format!(
                "block of {} bytes exceeds host tier capacity {}",
                src.len(),
                self.capacity_bytes
            )));
        }
        // Evict arbitrary existing entries if capacity would be exceeded.
        while self.capacity_bytes > 0 && used.saturating_add(src.len()) > self.capacity_bytes {
            let Some(victim) = blocks.keys().next().copied() else {
                break;
            };
            if let Some(removed) = blocks.remove(&victim) {
                *used = used.saturating_sub(removed.len());
            }
        }
        *used = used.saturating_add(src.len());
        blocks.insert(*key, src.to_vec());
        Ok(())
    }
}

/// Native mirror of `packages/mock::Filled` (`Tier: "mock"`): reports every key present and fills
/// destination blocks deterministically from `(seed, key)` so a deployment registering `mock`
/// skips prompt prefill and begins decode immediately (`specs/core.md` §5.2).
pub struct MockTier {
    seed: u64,
}

impl MockTier {
    /// Creates a deterministic mock tier seeded with `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }
}

impl TierBackend for MockTier {
    fn name(&self) -> &str {
        "mock"
    }

    fn holds(&self, _key: &Key) -> bool {
        true
    }

    fn get(&self, key: &Key, dst: &mut [u8]) -> Result<()> {
        let mut state = self.seed ^ u64::from_le_bytes(key.0[0..8].try_into().unwrap_or([0; 8]));
        for byte in dst.iter_mut() {
            // SplitMix64 step for fast, deterministic non-zero mock block fill.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *byte = (z ^ (z >> 31)) as u8;
        }
        Ok(())
    }

    fn put(&self, _key: &Key, _src: &[u8]) -> Result<()> {
        Ok(())
    }
}

/// Ordered registry of active [`TierBackend`] registrations.
///
/// Lookups consult registrations from most-recently registered (highest precedence, e.g., a
/// deployment package's `"mock"` tier) down to built-in native tiers (`"host"`), matching
/// `specs/design.md` §3.3 precedence rules.
#[derive(Default, Clone)]
pub struct TierRegistry {
    tiers: Vec<Arc<dyn TierBackend>>,
}

impl TierRegistry {
    /// Creates an empty tier registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry pre-populated with the built-in `"host"` tier.
    pub fn with_host(capacity_bytes: usize) -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(HostMemoryTier::new(capacity_bytes)));
        reg
    }

    /// Registers a tier implementation; later registrations take precedence over earlier ones.
    pub fn register(&mut self, tier: Arc<dyn TierBackend>) {
        self.tiers.push(tier);
    }

    /// Removes the most recent registration with `name` (used on fault `unregister`).
    pub fn unregister(&mut self, name: &str) -> bool {
        if let Some(pos) = self.tiers.iter().rposition(|t| t.name() == name) {
            self.tiers.remove(pos);
            true
        } else {
            false
        }
    }

    /// Returns the highest-precedence tier holding `key`, if any.
    pub fn find(&self, key: &Key) -> Option<&Arc<dyn TierBackend>> {
        self.tiers.iter().rev().find(|tier| tier.holds(key))
    }

    /// Whether any registered tier holds `key`.
    pub fn holds(&self, key: &Key) -> bool {
        self.find(key).is_some()
    }

    /// Fetches `key` from the highest-precedence tier holding it into `dst`.
    pub fn get(&self, key: &Key, dst: &mut [u8]) -> Result<bool> {
        let Some(tier) = self.find(key) else {
            return Ok(false);
        };
        tier.get(key, dst)?;
        Ok(true)
    }

    /// Writes a published block into every registered tier (best-effort across tiers).
    pub fn put(&self, key: &Key, src: &[u8]) -> Result<()> {
        for tier in &self.tiers {
            tier.put(key, src)?;
        }
        Ok(())
    }

    /// Names of all registered tiers in lookup order (highest precedence first).
    pub fn names(&self) -> Vec<&str> {
        self.tiers.iter().rev().map(|t| t.name()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_mock_tier_registrations_both_satisfy_tier_contract() {
        // Dual registration check (§5.4): both native `host` and `mock` tiers.
        let mut reg = TierRegistry::with_host(4096);
        let k1 = Key([1u8; 32]);
        let k2 = Key([2u8; 32]);

        assert!(!reg.holds(&k1));
        reg.put(&k1, &[0xAB; 64]).unwrap();
        assert!(reg.holds(&k1));
        assert!(!reg.holds(&k2));

        let mut buf = [0u8; 64];
        assert!(reg.get(&k1, &mut buf).unwrap());
        assert_eq!(buf, [0xAB; 64]);
        assert!(!reg.get(&k2, &mut buf).unwrap());

        // Registering `mock` overlays every miss without touching the base or host tier.
        reg.register(Arc::new(MockTier::new(42)));
        assert_eq!(reg.names(), vec!["mock", "host"]);
        assert!(reg.holds(&k2));

        let mut mock_a = [0u8; 64];
        let mut mock_b = [0u8; 64];
        assert!(reg.get(&k2, &mut mock_a).unwrap());
        assert!(reg.get(&k2, &mut mock_b).unwrap());
        assert_eq!(mock_a, mock_b, "mock tier fill is deterministic per (seed, key)");

        // Unregistering `mock` restores `host` seamlessly.
        assert!(reg.unregister("mock"));
        assert!(!reg.holds(&k2));
        assert!(reg.holds(&k1));
    }
}
