//! The host tier of the rank's arena: the host regions its pages are copied through.
//!
//! A class whose pages have host copies copies them through a host region of the buffer pool,
//! the deployment's on the host: the Storage Server keeps one memfd per rank index, the rank's
//! part of every unit, which every epoch that names the region maps. The rank takes its part of
//! each such region from its process's mappings, writable and registered for device copies once
//! per process however many of its ranks copy with it ([`HostParts`]). The buffer pool
//! names a host copy of a block as a unit of the region, `(region, offset, bytes)` in the rank's
//! part, which holds the block whole (`layout::Class::host_bytes`): the device block's bytes as
//! they are, then the scales of the fields its class stores in E4M3, which the arena keeps in its
//! scale planes beside the pages.

use std::collections::BTreeMap;
use std::sync::Arc;

use platform::{Background, DeviceId, Stream};
use storage::runtime::Page;

use super::host_pages::{self, HostPart, HostParts};
use crate::error::{Error, Result};
use crate::storage::client::StorageClient;

/// Declared mapping parameters of one permanent host KV region on this rank.
#[derive(Clone, Copy)]
pub(crate) struct HostRegionConfig<'a> {
    pub(crate) name: &'a str,
    pub(crate) part_bytes: u64,
    pub(crate) active_units: u32,
}

/// One temporary switch-time host part mapped and registered outside `KvStorage`'s mutex, ready
/// for microsecond installation into [`HostCache`].
pub(crate) struct MappedTemporaryHost {
    pub(crate) class: u8,
    pub(crate) name: String,
    pub(crate) region: u8,
    pub(crate) part: Arc<HostPart>,
}

/// Temporary switch-time host entries removed from [`HostCache`] so the caller clears
/// [`super::CacheRegions::host`], removes them from `PageTable`, and drops `Arc<HostPart>`
/// outside `Mutex<KvStorage>`.
pub(crate) struct DetachedTemporaryHost {
    pub(crate) regions: Vec<u8>,
    pub(crate) class_names: Vec<(u8, String)>,
    pub(crate) dropped_parts: Vec<Arc<HostPart>>,
}

/// Pure region/class/temporary bookkeeping shared by [`HostCache`] and pure-CPU tests.
struct HostIndex<P> {
    /// Each region's part, by the region's name: the process's mapping, which other ranks of the
    /// process of the same index share.
    parts: BTreeMap<String, P>,
    /// The region each class copies its pages through, by name, in class order.
    classes: Vec<Option<String>>,
    /// The region number of each part, once the buffer pool numbered it.
    numbers: BTreeMap<u32, String>,
    /// Regions attached temporarily during switch-time host offload (`(class, region_number,
    /// name)`), removed cleanly by exact name on rollback/lift/shutdown without touching other
    /// live temporary classes or permanent `host_tier = true` mappings.
    temporary: Vec<(u8, u32, String)>,
}

impl<P> HostIndex<P> {
    fn new(parts: BTreeMap<String, P>, classes: Vec<Option<String>>) -> Self {
        Self {
            parts,
            classes,
            numbers: BTreeMap::new(),
            temporary: Vec::new(),
        }
    }

    fn empty(classes: usize) -> Self {
        Self::new(BTreeMap::new(), vec![None; classes])
    }

    fn install_temporary(&mut self, entries: Vec<(u8, String, u8, P)>) -> Vec<(u8, u8)> {
        let mut installed = Vec::with_capacity(entries.len());
        for (class, name, region, part) in entries {
            let class_idx = usize::from(class);
            if class_idx >= self.classes.len() {
                self.classes.resize(class_idx + 1, None);
            }
            let already_temp = self.temporary.iter().any(|(c, _, _)| *c == class);
            if self.classes[class_idx].is_some() && !already_temp {
                continue;
            }
            self.parts.insert(name.clone(), part);
            self.classes[class_idx] = Some(name.clone());
            self.numbers.insert(u32::from(region), name.clone());
            installed.push((class, region));
            if let Some(existing) = self.temporary.iter_mut().find(|(c, _, _)| *c == class) {
                existing.1 = u32::from(region);
                existing.2 = name;
            } else {
                self.temporary.push((class, u32::from(region), name));
            }
        }
        installed
    }

    fn detach_temporary(&mut self, names: &[String]) -> (Vec<u8>, Vec<(u8, String)>, Vec<P>) {
        if names.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let mut kept = Vec::with_capacity(self.temporary.len());
        let mut removed = Vec::new();
        for entry in std::mem::take(&mut self.temporary) {
            if names.iter().any(|name| name == &entry.2) {
                removed.push(entry);
            } else {
                kept.push(entry);
            }
        }
        self.temporary = kept;

        let mut regions = Vec::with_capacity(removed.len());
        let mut class_names = Vec::with_capacity(removed.len());
        let mut dropped_parts = Vec::new();
        for (class, number, name) in removed {
            if let Ok(region) = u8::try_from(number) {
                regions.push(region);
            }
            if self.numbers.get(&number).is_some_and(|n| n == &name) {
                self.numbers.remove(&number);
            }
            if let Some(slot) = self.classes.get_mut(usize::from(class))
                && slot.as_deref() == Some(name.as_str())
            {
                *slot = None;
            }
            let still_referenced = self
                .classes
                .iter()
                .any(|slot| slot.as_deref() == Some(name.as_str()));
            if !still_referenced && let Some(part) = self.parts.remove(&name) {
                dropped_parts.push(part);
            }
            class_names.push((class, name));
        }
        (regions, class_names, dropped_parts)
    }

    fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    fn has_temporary_region(&self, region_number: u8) -> bool {
        self.temporary
            .iter()
            .any(|&(_, number, _)| number == u32::from(region_number))
    }

    fn numbered(&mut self, regions: &[Option<u8>]) {
        for (name, region) in self.classes.iter().zip(regions) {
            if let (Some(name), Some(region)) = (name, region) {
                self.numbers.insert(u32::from(*region), name.clone());
            }
        }
    }
}

/// The rank's parts of the classes' host regions, by region name, and the stream their copies
/// run on.
pub(crate) struct HostCache {
    index: HostIndex<Arc<HostPart>>,
    /// The copy stream: page copies run on it beside the forwards on a batch's stream.
    stream: Stream,
}

impl HostCache {
    /// Takes part `part` (the rank's index in its worker group) of each host region of `regions`
    /// (by class: the region's name and the bytes of one unit of the rank's part, `None` for a
    /// class with no host copy) from the process's mappings `mapped`, which map a part at the
    /// rank's host's Storage Server through `client`, registered with `device`, when no rank of
    /// the process mapped it before. The copies run on `stream`.
    ///
    /// # Errors
    ///
    /// The server's refusal of a part, a part of no unit, or a part the process mapped with
    /// other bytes of a unit.
    pub(crate) fn map(
        background: &Background,
        (mapped, client): (&HostParts, &StorageClient),
        device: DeviceId,
        (regions, part): (&[Option<HostRegionConfig<'_>>], u32),
        stream: Stream,
    ) -> Result<Self> {
        // A part the device's rank index creates lies on the host NUMA node closest to the
        // device, so the copies between them cross no link between nodes.
        let numa_node = host_pages::numa_node(device);

        let mut parts = BTreeMap::new();
        for spec in regions.iter().flatten() {
            if parts.contains_key(spec.name) {
                continue;
            }
            let held = mapped.map(
                background,
                client,
                device,
                (spec.name, part),
                (spec.part_bytes, Some(spec.active_units)),
                numa_node,
            )?;
            parts.insert(spec.name.to_owned(), held);
        }

        Ok(Self {
            index: HostIndex::new(
                parts,
                regions
                    .iter()
                    .map(|region| region.map(|spec| spec.name.to_owned()))
                    .collect(),
            ),
            stream,
        })
    }

    /// An empty host tier over `stream` for a deployment running with `host_tier = false` that
    /// attaches temporary switch-time host regions on demand during `Event::Reclaim`.
    pub(crate) fn empty(classes: usize, stream: Stream) -> Self {
        Self {
            index: HostIndex::empty(classes),
            stream,
        }
    }

    /// Maps and incrementally registers temporary switch-time host parts `entries` (`(class,
    /// region_name, part_bytes, region_number, active_units)` each) for `part` on `device`
    /// outside `KvStorage`'s mutex.
    ///
    /// Registering a part's host segments with the device excludes the process's graph launches
    /// while each registration runs, so it enters the driver's gate as the caller's `background`
    /// admits it: a caller beside online steps holds one that yields to them
    /// ([`platform::Admission::Slack`]).
    pub(crate) fn map_temporary(
        background: &Background,
        (mapped, client): (&HostParts, &StorageClient),
        device: DeviceId,
        entries: &[(u8, String, u64, u8, Option<u32>)],
        part: u32,
    ) -> Result<Vec<MappedTemporaryHost>> {
        let numa_node = host_pages::numa_node(device);
        let mut ready = Vec::with_capacity(entries.len());
        for (class, name, bytes, region, active_units) in entries {
            let held = mapped.map(
                background,
                client,
                device,
                (name, part),
                (*bytes, *active_units),
                numa_node,
            )?;
            ready.push(MappedTemporaryHost {
                class: *class,
                name: name.clone(),
                region: *region,
                part: held,
            });
        }
        Ok(ready)
    }

    /// Installs pre-mapped temporary switch-time host parts into this rank's host tier without
    /// overwriting any permanent `host_tier = true` class mapping, returning the `(class,
    /// region_number)` pairs actually installed.
    pub(crate) fn install_temporary(&mut self, entries: Vec<MappedTemporaryHost>) -> Vec<(u8, u8)> {
        self.index.install_temporary(
            entries
                .into_iter()
                .map(|entry| (entry.class, entry.name, entry.region, entry.part))
                .collect(),
        )
    }

    /// Detaches only the temporary switch-time host regions named in `names` from this rank's host
    /// tier (leaving any other live temporary classes and permanent `host_tier = true` mappings
    /// untouched) so callers release `Arc<HostPart>` (`cuMemHostUnregister`) outside
    /// `Mutex<KvStorage>`.
    pub(crate) fn detach_temporary(&mut self, names: &[String]) -> DetachedTemporaryHost {
        let (regions, class_names, dropped_parts) = self.index.detach_temporary(names);
        DetachedTemporaryHost {
            regions,
            class_names,
            dropped_parts,
        }
    }

    /// Whether this host tier holds no mapped host parts (permanent or temporary).
    pub(crate) fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Whether temporary switch-time host region `region_number` is already installed.
    pub(crate) fn has_temporary_region(&self, region_number: u8) -> bool {
        self.index.has_temporary_region(region_number)
    }

    /// States the numbers the buffer pool gave the classes' host regions, in class order
    /// (`super::CacheRegions::host`).
    pub(crate) fn numbered(&mut self, regions: &[Option<u8>]) {
        self.index.numbered(regions);
    }

    /// The copy stream.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// The base host address of the part backing `page`'s region (0 if unmapped), used to qualify
    /// host-tier pages in traces so ranks do not collide on region numbers.
    pub(crate) fn base(&self, page: &Page) -> u64 {
        self.index
            .numbers
            .get(&page.arena)
            .and_then(|name| self.index.parts.get(name))
            .map_or(0, |part| part.base())
    }

    /// The lease of `page`, a page of a region whose part the tier maps: page-locked host
    /// memory.
    ///
    /// # Errors
    ///
    /// A region the tier maps no part of, or a page outside the part.
    pub(crate) fn address(&self, page: &Page) -> Result<platform::Lease> {
        let part = self
            .index
            .numbers
            .get(&page.arena)
            .and_then(|name| self.index.parts.get(name))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "a copy names region {}, whose host part the arena does not map",
                    page.arena
                ))
            })?;
        part.range(page.offset, page.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Partial-failure rollback of class 1 MUST detach ONLY class 1's temporary host region,
    /// leaving an already-live temporary class 0 (and any permanent `host_tier = true` class 2)
    /// completely intact and mapped.
    #[test]
    fn detach_temporary_removes_only_named_regions_and_preserves_live_classes() {
        let mut perm_parts = BTreeMap::new();
        perm_parts.insert("host kv 2 perm".to_owned(), "part-perm");
        let mut index = HostIndex::new(
            perm_parts,
            vec![None, None, Some("host kv 2 perm".to_owned())],
        );
        index.numbered(&[None, None, Some(12)]);

        // Wave 1 installs temporary class 0; Wave 2 installs temporary class 1 alongside it.
        assert_eq!(
            index.install_temporary(vec![(0, "host kv 0 aaa".to_owned(), 10, "part-0")]),
            vec![(0, 10)]
        );
        assert_eq!(
            index.install_temporary(vec![
                (1, "host kv 1 bbb".to_owned(), 11, "part-1"),
                // Permanent class 2 must never be overwritten by a temporary attach.
                (2, "host kv 2 temp".to_owned(), 13, "part-2-temp"),
            ]),
            vec![(1, 11)]
        );

        // Empty detach list is a strict no-op.
        let (regions, class_names, dropped) = index.detach_temporary(&[]);
        assert!(regions.is_empty());
        assert!(class_names.is_empty());
        assert!(dropped.is_empty());

        // Rolling back class 1 detaches ONLY class 1; class 0 and permanent class 2 remain live.
        let (regions, class_names, dropped) = index.detach_temporary(&["host kv 1 bbb".to_owned()]);
        assert_eq!(regions, vec![11]);
        assert_eq!(class_names, vec![(1, "host kv 1 bbb".to_owned())]);
        assert_eq!(dropped, vec!["part-1"]);

        assert!(index.has_temporary_region(10));
        assert!(!index.has_temporary_region(11));
        assert_eq!(index.parts.get("host kv 0 aaa"), Some(&"part-0"));
        assert_eq!(index.parts.get("host kv 1 bbb"), None);
        assert_eq!(index.parts.get("host kv 2 perm"), Some(&"part-perm"));
        assert_eq!(
            index.numbers.get(&10).map(String::as_str),
            Some("host kv 0 aaa")
        );
        assert_eq!(index.numbers.get(&11), None);
        assert_eq!(
            index.numbers.get(&12).map(String::as_str),
            Some("host kv 2 perm")
        );
        assert_eq!(index.classes[0].as_deref(), Some("host kv 0 aaa"));
        assert_eq!(index.classes[1], None);
        assert_eq!(index.classes[2].as_deref(), Some("host kv 2 perm"));
        assert!(!index.is_empty());

        // Attempting to detach permanent class 2 by name leaves it untouched; detaching class 0
        // removes class 0 cleanly while permanent class 2 stays mapped.
        let (regions, class_names, dropped) =
            index.detach_temporary(&["host kv 0 aaa".to_owned(), "host kv 2 perm".to_owned()]);
        assert_eq!(regions, vec![10]);
        assert_eq!(class_names, vec![(0, "host kv 0 aaa".to_owned())]);
        assert_eq!(dropped, vec!["part-0"]);
        assert!(!index.has_temporary_region(10));
        assert_eq!(index.parts.get("host kv 2 perm"), Some(&"part-perm"));
        assert!(!index.is_empty());
    }
}
