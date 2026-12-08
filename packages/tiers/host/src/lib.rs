//! The storage tier of host memory (`Tier` at `"host"`): the shared blocks the base moves off
//! the devices, kept by their key in a byte-bounded LRU cache in the instance's memory, and copied
//! back into a block the base allocates when a request maps their key again.

use std::cell::RefCell;
use std::collections::BTreeMap;

use hlse::tensor::Tensor;
use hlse::tier::{Key, Tier};
use hlse::{Error, Result, base, register};

/// Default byte budget for the in-instance host tier cache (256 MiB), keeping memory usage
/// strictly bounded well below the 4 GiB `wasm32` linear-memory limit.
pub const DEFAULT_CAPACITY_BYTES: usize = 256 * 1024 * 1024;

struct Entry {
    bytes: Vec<u8>,
    last_used: u64,
}

struct Store {
    blocks: BTreeMap<Key, Entry>,
    used_bytes: usize,
    tick: u64,
}

impl Store {
    const fn new() -> Self {
        Self {
            blocks: BTreeMap::new(),
            used_bytes: 0,
            tick: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn insert(&mut self, key: Key, bytes: Vec<u8>, max_bytes: usize) -> Result<()> {
        let incoming = bytes.len();
        if incoming > max_bytes {
            return Err(Error::new(format!(
                "host tier block size ({incoming} bytes) exceeds capacity ({max_bytes} bytes)"
            )));
        }

        if let Some(old) = self.blocks.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes.len());
        }

        // Evict least-recently-used entries until the incoming block fits within the budget.
        while self.used_bytes.saturating_add(incoming) > max_bytes {
            let Some((&victim, _)) = self.blocks.iter().min_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            if let Some(removed) = self.blocks.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len());
            }
        }

        let tick = self.next_tick();
        self.used_bytes = self.used_bytes.saturating_add(incoming);
        self.blocks.insert(
            key,
            Entry {
                bytes,
                last_used: tick,
            },
        );
        Ok(())
    }
}

/// The blocks the host cache holds, by key, bounded to `max_bytes` with LRU eviction.
/// A module's instance runs one call at a time, so the store is borrowed by one call at a time.
pub struct HostCache {
    max_bytes: usize,
    store: RefCell<Store>,
}

impl Default for HostCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY_BYTES)
    }
}

impl HostCache {
    /// Creates a host cache bounded to at most `max_bytes` of stored block payload.
    pub const fn with_capacity(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            store: RefCell::new(Store::new()),
        }
    }

    /// Bytes currently held across all cached blocks.
    pub fn used_bytes(&self) -> usize {
        self.store.borrow().used_bytes
    }

    /// Maximum byte budget of this cache.
    pub const fn capacity_bytes(&self) -> usize {
        self.max_bytes
    }
}

impl Tier for HostCache {
    fn holds(&self, key: &Key) -> bool {
        self.store.borrow().blocks.contains_key(key)
    }

    fn get(&self, key: &Key, block: &mut Tensor) -> Result<()> {
        // Borrow the cached slice directly into `Tensor::from_bytes` to avoid cloning `Vec<u8>`,
        // releasing the `RefCell` borrow before invoking `base::copy`.
        let host = {
            let mut store = self.store.borrow_mut();
            let tick = store.next_tick();
            let entry = store
                .blocks
                .get_mut(key)
                .ok_or_else(|| Error::new("the host tier holds no block of this key"))?;
            entry.last_used = tick;
            Tensor::from_bytes(&entry.bytes, &block.shape(), block.dtype())?
        };
        base::copy(block.handle(), host.handle())
    }

    fn put(&self, key: &Key, block: &Tensor) -> Result<()> {
        let bytes = block.read_bytes()?;
        self.store.borrow_mut().insert(*key, bytes, self.max_bytes)
    }
}

/// Registers the host cache tier at `"host"`.
pub fn register() {
    register::tier("host", HostCache::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(byte: u8) -> Key {
        Key([byte; 32])
    }

    #[test]
    fn evicts_least_recently_used_blocks_at_capacity() {
        let mut store = Store::new();
        store.insert(key(1), vec![1; 4], 8).unwrap();
        store.insert(key(2), vec![2; 4], 8).unwrap();
        assert_eq!(store.used_bytes, 8);

        // Touch key(1) so key(2) becomes the LRU victim.
        let tick = store.next_tick();
        store.blocks.get_mut(&key(1)).unwrap().last_used = tick;

        store.insert(key(3), vec![3; 4], 8).unwrap();
        assert!(store.blocks.contains_key(&key(1)));
        assert!(!store.blocks.contains_key(&key(2)));
        assert!(store.blocks.contains_key(&key(3)));
        assert_eq!(store.used_bytes, 8);
    }

    #[test]
    fn overwrites_account_bytes_and_reject_oversized_blocks() {
        let mut store = Store::new();
        store.insert(key(1), vec![0; 6], 8).unwrap();
        assert_eq!(store.used_bytes, 6);

        // Replacing an existing key reclaims its previous size before checking capacity.
        store.insert(key(1), vec![0; 8], 8).unwrap();
        assert_eq!(store.used_bytes, 8);

        let err = store.insert(key(2), vec![0; 9], 8).unwrap_err();
        assert!(err.to_string().contains("exceeds capacity"));
        assert!(store.blocks.contains_key(&key(1)));
        assert_eq!(store.used_bytes, 8);
    }
}
