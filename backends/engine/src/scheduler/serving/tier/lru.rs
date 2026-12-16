//! O(1) advisory LRU recency index per host KV region.
//!
//! Membership is strictly advisory: authoritative host-tier occupancy lives exclusively in
//! `hlse_core::contexts::Contexts::tier_blocks()`. Every victim candidate yielded by [`HostLru`]
//! is verified against `Contexts::has_tier_block` before emitting `Input::ForgetTier` and
//! `Request::EvictHost`.

use std::collections::HashMap;

use storage::Key;

use crate::scheduler::catalogue::FastBuildHasher;

struct Node {
    key: Key,
    region: u8,
    class: u8,
    units: u32,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Default)]
struct RegionList {
    head: Option<usize>,
    tail: Option<usize>,
    units: u64,
}

/// Per-host-region doubly-linked intrusive LRU recency index (`head` = MRU, `tail` = LRU).
pub(in crate::scheduler) struct HostLru {
    index: HashMap<Key, usize, FastBuildHasher>,
    nodes: Vec<Option<Node>>,
    free: Vec<usize>,
    regions: HashMap<u8, RegionList>,
}

impl Default for HostLru {
    fn default() -> Self {
        Self::new()
    }
}

impl HostLru {
    pub(in crate::scheduler) fn new() -> Self {
        Self {
            index: HashMap::with_hasher(FastBuildHasher),
            nodes: Vec::new(),
            free: Vec::new(),
            regions: HashMap::new(),
        }
    }

    /// Inserts `key` at the MRU head of `region`, or promotes an existing entry to MRU head.
    pub(in crate::scheduler) fn touch(&mut self, key: Key, region: u8, class: u8, units: u32) {
        let units = units.max(1);
        if let Some(&slot) = self.index.get(&key) {
            let old = self.nodes[slot]
                .as_ref()
                .map(|n| (n.region, n.class, n.units));
            if let Some((old_region, old_class, old_units)) = old {
                if old_region == region && old_class == class && old_units == units {
                    let already_head = self
                        .regions
                        .get(&region)
                        .is_some_and(|list| list.head == Some(slot));
                    if !already_head {
                        self.unlink(slot, region);
                        self.push_front(slot, region);
                    }
                    return;
                }
                self.unlink(slot, old_region);
                if let Some(list) = self.regions.get_mut(&old_region) {
                    list.units = list.units.saturating_sub(u64::from(old_units));
                }
                if let Some(node) = self.nodes[slot].as_mut() {
                    node.region = region;
                    node.class = class;
                    node.units = units;
                }
                self.push_front(slot, region);
                let list = self.regions.entry(region).or_default();
                list.units = list.units.saturating_add(u64::from(units));
                return;
            }
        }

        let node = Node {
            key,
            region,
            class,
            units,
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
        self.index.insert(key, slot);
        self.push_front(slot, region);
        let list = self.regions.entry(region).or_default();
        list.units = list.units.saturating_add(u64::from(units));
    }

    /// Removes `key` from the recency index if present, returning its `(region, units)`.
    pub(in crate::scheduler) fn remove(&mut self, key: &Key) -> Option<(u8, u32)> {
        let slot = self.index.remove(key)?;
        let (region, units) = {
            let node = self.nodes[slot].as_ref()?;
            (node.region, node.units)
        };
        self.unlink(slot, region);
        self.nodes[slot] = None;
        self.free.push(slot);
        if let Some(list) = self.regions.get_mut(&region) {
            list.units = list.units.saturating_sub(u64::from(units));
        }
        Some((region, units))
    }

    /// Advisory total host units currently indexed in `region` in O(1).
    pub(in crate::scheduler) fn region_units(&self, region: u8) -> u64 {
        self.regions.get(&region).map_or(0, |list| list.units)
    }

    /// Iterates `(key, class, units)` of `region` from least recently used (`tail`) toward most
    /// recently used (`head`).
    pub(in crate::scheduler) fn iter_lru(&self, region: u8) -> LruIter<'_> {
        let cursor = self.regions.get(&region).and_then(|list| list.tail);
        LruIter {
            nodes: &self.nodes,
            cursor,
        }
    }

    fn unlink(&mut self, slot: usize, region: u8) {
        let (prev, next) = {
            let Some(node) = self.nodes[slot].as_mut() else {
                return;
            };
            (node.prev.take(), node.next.take())
        };
        if let Some(p) = prev {
            if let Some(node) = self.nodes[p].as_mut() {
                node.next = next;
            }
        } else if let Some(list) = self.regions.get_mut(&region) {
            list.head = next;
        }
        if let Some(n) = next {
            if let Some(node) = self.nodes[n].as_mut() {
                node.prev = prev;
            }
        } else if let Some(list) = self.regions.get_mut(&region) {
            list.tail = prev;
        }
    }

    fn push_front(&mut self, slot: usize, region: u8) {
        let old_head = self.regions.entry(region).or_default().head;
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = old_head;
        }
        match old_head {
            Some(head) => {
                if let Some(node) = self.nodes[head].as_mut() {
                    node.prev = Some(slot);
                }
            }
            None => {
                self.regions.entry(region).or_default().tail = Some(slot);
            }
        }
        self.regions.entry(region).or_default().head = Some(slot);
    }
}

pub(in crate::scheduler) struct LruIter<'a> {
    nodes: &'a [Option<Node>],
    cursor: Option<usize>,
}

impl Iterator for LruIter<'_> {
    type Item = (Key, u8, u32);

    fn next(&mut self) -> Option<Self::Item> {
        let slot = self.cursor?;
        let node = self.nodes[slot].as_ref()?;
        self.cursor = node.prev;
        Some((node.key, node.class, node.units))
    }
}
