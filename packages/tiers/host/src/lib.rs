//! The storage tier of host memory (`Tier` at `"host"`): the shared blocks the base moves off
//! the devices, kept by their key in a byte-bounded O(1) LRU cache in the instance's memory, and
//! copied back into a block the base allocates when a request maps their key again.

use std::cell::RefCell;
use std::collections::BTreeMap;

use hlse::tensor::Tensor;
use hlse::tier::{Key, Tier};
use hlse::{Error, Result, base, register};

struct Node {
    key: Key,
    bytes: Vec<u8>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Intrusive index-slab doubly-linked LRU store: `head` is the most recently used entry and
/// `tail` is the least recently used eviction victim. Every lookup, touch, insertion, and
/// eviction runs in O(1) list operations (plus `BTreeMap` key index lookup) with no full-table
/// scan and no monotonic clock counter.
struct Store {
    index: BTreeMap<Key, usize>,
    nodes: Vec<Option<Node>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    used_bytes: usize,
}

impl Store {
    const fn new() -> Self {
        Self {
            index: BTreeMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            used_bytes: 0,
        }
    }

    /// Detaches `slot` from the doubly-linked list without freeing the node.
    fn unlink(&mut self, slot: usize) {
        let (prev, next) = {
            let Some(node) = self.nodes[slot].as_mut() else {
                return;
            };
            (node.prev.take(), node.next.take())
        };
        match prev {
            Some(p) => {
                if let Some(node) = self.nodes[p].as_mut() {
                    node.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(n) => {
                if let Some(node) = self.nodes[n].as_mut() {
                    node.prev = prev;
                }
            }
            None => self.tail = prev,
        }
    }

    /// Attaches a detached `slot` at the MRU head of the doubly-linked list.
    fn push_front(&mut self, slot: usize) {
        let old_head = self.head;
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = old_head;
        }
        match old_head {
            Some(h) => {
                if let Some(node) = self.nodes[h].as_mut() {
                    node.prev = Some(slot);
                }
            }
            None => self.tail = Some(slot),
        }
        self.head = Some(slot);
    }

    /// Promotes `slot` to the MRU head in O(1).
    fn touch(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        self.unlink(slot);
        self.push_front(slot);
    }

    /// Removes and frees `slot`, updating `used_bytes`.
    fn remove_slot(&mut self, slot: usize) -> Option<Node> {
        self.unlink(slot);
        let node = self.nodes[slot].take()?;
        self.used_bytes = self.used_bytes.saturating_sub(node.bytes.len());
        self.free.push(slot);
        Some(node)
    }

    /// Removes the LRU victim at `tail` in O(1).
    fn evict_lru(&mut self) -> bool {
        let Some(victim) = self.tail else {
            return false;
        };
        if let Some(node) = self.remove_slot(victim) {
            self.index.remove(&node.key);
            true
        } else {
            false
        }
    }

    fn get_and_touch(&mut self, key: &Key) -> Option<&[u8]> {
        let &slot = self.index.get(key)?;
        self.touch(slot);
        self.nodes[slot].as_ref().map(|node| node.bytes.as_slice())
    }

    fn insert(&mut self, key: Key, bytes: Vec<u8>, max_bytes: usize) -> Result<()> {
        let incoming = bytes.len();
        if incoming > max_bytes {
            return Err(Error::new(format!(
                "host tier block size ({incoming} bytes) exceeds capacity ({max_bytes} bytes)"
            )));
        }

        if let Some(old_slot) = self.index.remove(&key) {
            self.remove_slot(old_slot);
        }

        while self.used_bytes.saturating_add(incoming) > max_bytes {
            if !self.evict_lru() {
                break;
            }
        }

        let node = Node {
            key,
            bytes,
            prev: None,
            next: None,
        };
        let slot = match self.free.pop() {
            Some(reused) => {
                self.nodes[reused] = Some(node);
                reused
            }
            None => {
                let fresh = self.nodes.len();
                self.nodes.push(Some(node));
                fresh
            }
        };
        self.push_front(slot);
        self.index.insert(key, slot);
        self.used_bytes = self.used_bytes.saturating_add(incoming);
        Ok(())
    }
}

/// The blocks the host cache holds, by key, bounded to `max_bytes` with O(1) LRU eviction.
/// A module's instance runs one call at a time, so the store is borrowed by one call at a time.
pub struct HostCache {
    max_bytes: usize,
    store: RefCell<Store>,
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
        self.store.borrow().index.contains_key(key)
    }

    fn get(&self, key: &Key, block: &mut Tensor) -> Result<()> {
        // Borrow the cached slice directly into `Tensor::from_bytes` to avoid cloning `Vec<u8>`,
        // releasing the `RefCell` borrow before invoking `base::copy`.
        let host = {
            let mut store = self.store.borrow_mut();
            let bytes = store
                .get_and_touch(key)
                .ok_or_else(|| Error::new("the host tier holds no block of this key"))?;
            Tensor::from_bytes(bytes, &block.shape(), block.dtype())?
        };
        base::copy(block.handle(), host.handle())
    }

    fn put(&self, key: &Key, block: &Tensor) -> Result<()> {
        let bytes = block.read_bytes()?;
        self.store.borrow_mut().insert(*key, bytes, self.max_bytes)
    }
}

/// Registers the host cache tier at `"host"` with the explicit byte capacity `max_bytes`.
pub fn register(max_bytes: usize) {
    register::tier("host", HostCache::with_capacity(max_bytes));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(byte: u8) -> Key {
        Key([byte; 32])
    }

    #[test]
    fn evicts_least_recently_used_blocks_in_o1_order() {
        let mut store = Store::new();
        store.insert(key(1), vec![1; 4], 8).unwrap();
        store.insert(key(2), vec![2; 4], 8).unwrap();
        assert_eq!(store.used_bytes, 8);

        // Touch key(1) so key(2) becomes the LRU tail victim.
        assert_eq!(store.get_and_touch(&key(1)), Some(&[1u8; 4][..]));

        store.insert(key(3), vec![3; 4], 8).unwrap();
        assert!(store.index.contains_key(&key(1)));
        assert!(!store.index.contains_key(&key(2)));
        assert!(store.index.contains_key(&key(3)));
        assert_eq!(store.used_bytes, 8);

        // Next eviction drops key(1) because key(3) is newer.
        store.insert(key(4), vec![4; 4], 8).unwrap();
        assert!(!store.index.contains_key(&key(1)));
        assert!(store.index.contains_key(&key(3)));
        assert!(store.index.contains_key(&key(4)));
        assert_eq!(store.used_bytes, 8);
    }

    #[test]
    fn overwrites_account_bytes_reuse_slots_and_reject_oversized_blocks() {
        let mut store = Store::new();
        store.insert(key(1), vec![0; 6], 8).unwrap();
        assert_eq!(store.used_bytes, 6);

        // Replacing an existing key reclaims its previous size and reuses its slab slot.
        store.insert(key(1), vec![7; 8], 8).unwrap();
        assert_eq!(store.used_bytes, 8);
        assert_eq!(store.nodes.len(), 1);
        assert_eq!(store.get_and_touch(&key(1)), Some(&[7u8; 8][..]));

        let err = store.insert(key(2), vec![0; 9], 8).unwrap_err();
        assert!(err.to_string().contains("exceeds capacity"));
        assert!(store.index.contains_key(&key(1)));
        assert_eq!(store.used_bytes, 8);

        // Inserting a block larger than multiple small blocks evicts them in LRU order.
        let mut multi = Store::new();
        multi.insert(key(1), vec![1; 3], 9).unwrap();
        multi.insert(key(2), vec![2; 3], 9).unwrap();
        multi.insert(key(3), vec![3; 3], 9).unwrap();
        multi.insert(key(4), vec![4; 6], 9).unwrap();
        assert!(!multi.index.contains_key(&key(1)));
        assert!(!multi.index.contains_key(&key(2)));
        assert!(multi.index.contains_key(&key(3)));
        assert!(multi.index.contains_key(&key(4)));
        assert_eq!(multi.used_bytes, 9);
    }
}
