//! The host tier of the rank's arena: the host regions its pages are copied through.
//!
//! A class whose pages have host copies copies them through a host region of the buffer pool,
//! the deployment's on the host: the Storage Server keeps one memfd per rank index, the rank's
//! part of every unit, which every epoch that names the region maps. The rank takes its part of
//! each such region from its process's mappings, writable and registered for device copies once
//! per process however many of its ranks copy with it ([`HostParts`]). The buffer pool
//! names a host copy of a page as a page of the region, `(region, offset, bytes)` in the rank's
//! part, which holds the device page's bytes as they are: a host page is the device page,
//! byte for byte.

use std::collections::BTreeMap;
use std::sync::Arc;

use platform::{DeviceId, Stream};
use storage::runtime::Page;

use super::host_pages::{self, HostPart, HostParts};
use crate::error::{Error, Result};
use crate::storage::client::StorageClient;

/// One temporary switch-time host part mapped and CUDA-registered outside `KvStorage`'s lock,
/// ready for microsecond installation into [`HostCache`].
pub(crate) struct MappedTemporaryHost {
    pub(crate) class: u8,
    pub(crate) name: String,
    pub(crate) region: u8,
    pub(crate) part: Arc<HostPart>,
}

/// The rank's parts of the classes' host regions, by region name, and the stream their copies
/// run on.
pub(crate) struct HostCache {
    /// Each region's part, by the region's name: the process's mapping, which other ranks of the
    /// process of the same index share.
    parts: BTreeMap<String, Arc<HostPart>>,
    /// The region each class copies its pages through, by name, in class order.
    classes: Vec<Option<String>>,
    /// The region number of each part, once the buffer pool numbered it.
    numbers: BTreeMap<u32, String>,
    /// Regions attached temporarily during switch-time host offload (`(region_number, name)`),
    /// removed cleanly when the switch ends so steady-state `host_tier = false` keeps zero host
    /// mappings.
    temporary: Vec<(u32, String)>,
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
        (mapped, client): (&HostParts, &StorageClient),
        device: DeviceId,
        (regions, part): (&[Option<(&str, u64)>], u32),
        stream: Stream,
    ) -> Result<Self> {
        // A part the device's rank index creates lies on the host NUMA node closest to the
        // device, so the copies between them cross no link between nodes.
        let numa_node = host_pages::numa_node(device);

        let mut parts = BTreeMap::new();
        for (name, bytes) in regions.iter().flatten() {
            if parts.contains_key(*name) {
                continue;
            }
            let held = mapped.map(client, device, (name, part), *bytes, numa_node)?;
            parts.insert((*name).to_owned(), held);
        }

        Ok(Self {
            parts,
            classes: regions
                .iter()
                .map(|region| region.map(|(name, _)| name.to_owned()))
                .collect(),
            numbers: BTreeMap::new(),
            temporary: Vec::new(),
            stream,
        })
    }

    /// An empty host tier over `stream` for an arena whose deployment runs with `host_tier = false`
    /// and attaches temporary host regions only during switch-time reclaim.
    pub(crate) fn empty(classes: usize, stream: Stream) -> Self {
        Self {
            parts: BTreeMap::new(),
            classes: vec![None; classes],
            numbers: BTreeMap::new(),
            temporary: Vec::new(),
            stream,
        }
    }

    /// Maps and CUDA-registers temporary switch-time host parts `entries` (`(class, region_name,
    /// part_bytes, region_number, active_units)` each) for `part` on `device` WITHOUT requiring
    /// `&mut HostCache`, so callers never hold `KvStorage`'s mutex across Storage Server RPCs
    /// or `cuMemHostRegister`. When `active_units` is `Some(u)`, only `[0, u)` (page-aligned) is
    /// registered upfront, growing incrementally on subsequent switch reclaims.
    pub(crate) fn map_temporary(
        (mapped, client): (&HostParts, &StorageClient),
        device: DeviceId,
        entries: &[(u8, String, u64, u8, Option<u32>)],
        part: u32,
    ) -> Result<Vec<MappedTemporaryHost>> {
        let numa_node = host_pages::numa_node(device);
        let mut ready = Vec::with_capacity(entries.len());
        for (class, name, bytes, region_number, active_units) in entries {
            let held = mapped.map_prefix(
                client,
                device,
                (name, part),
                *bytes,
                *active_units,
                numa_node,
            )?;
            ready.push(MappedTemporaryHost {
                class: *class,
                name: name.clone(),
                region: *region_number,
                part: held,
            });
        }
        Ok(ready)
    }

    /// Installs already-mapped temporary switch-time host parts into this tier (microsecond
    /// metadata insert only, no I/O or CUDA driver calls).
    pub(crate) fn install_temporary(&mut self, mapped: Vec<MappedTemporaryHost>) {
        for MappedTemporaryHost {
            class,
            name,
            region,
            part,
        } in mapped
        {
            let number = u32::from(region);
            self.parts.entry(name.clone()).or_insert(part);
            self.numbers.insert(number, name.clone());
            if let Some(slot) = self.classes.get_mut(usize::from(class))
                && slot.is_none()
            {
                *slot = Some(name.clone());
            }
            if !self.temporary.iter().any(|(num, _)| *num == number) {
                self.temporary.push((number, name));
            }
        }
    }

    /// Removes temporary switch-time host parts matching `names` (or all temporary parts when
    /// `names` is empty) from this tier's lookup tables, returning `(detached_region_numbers,
    /// removed_names, dropped_parts)` so the caller unregisters (`HostParts::remove`) and drops
    /// `Arc<HostPart>` (`cuMemHostUnregister`) AFTER releasing `KvStorage`'s mutex.
    pub(crate) fn detach_temporary(
        &mut self,
        names: &[String],
    ) -> (Vec<u8>, Vec<String>, Vec<Arc<HostPart>>) {
        let mut detached = Vec::new();
        let mut removed_names = Vec::new();
        let mut dropped_parts = Vec::new();
        let mut kept = Vec::new();
        for (number, name) in std::mem::take(&mut self.temporary) {
            if !names.is_empty() && !names.iter().any(|target| target == &name) {
                kept.push((number, name));
                continue;
            }
            self.numbers.remove(&number);
            if let Some(held) = self.parts.remove(&name) {
                dropped_parts.push(held);
            }
            for slot in &mut self.classes {
                if slot.as_deref() == Some(name.as_str()) {
                    *slot = None;
                }
            }
            removed_names.push(name);
            if let Ok(region) = u8::try_from(number) {
                detached.push(region);
            }
        }
        self.temporary = kept;
        (detached, removed_names, dropped_parts)
    }

    /// Whether temporary switch-time host region `region` is already installed in this host tier.
    pub(crate) fn has_temporary_region(&self, region: u8) -> bool {
        let number = u32::from(region);
        self.temporary.iter().any(|(num, _)| *num == number)
    }

    /// Whether this host tier currently maps no host parts at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// States the numbers the buffer pool gave the classes' host regions, in class order
    /// (`super::CacheRegions::host`).
    pub(crate) fn numbered(&mut self, regions: &[Option<u8>]) {
        for (name, region) in self.classes.iter().zip(regions) {
            if let (Some(name), Some(region)) = (name, region) {
                self.numbers.insert(u32::from(*region), name.clone());
            }
        }
    }

    /// The copy stream.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// The base host address of the part backing `page`'s region (0 if unmapped), used to qualify
    /// host-tier pages in traces so ranks do not collide on region numbers.
    pub(crate) fn base(&self, page: &Page) -> u64 {
        self.numbers
            .get(&page.arena)
            .and_then(|name| self.parts.get(name))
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
            .numbers
            .get(&page.arena)
            .and_then(|name| self.parts.get(name))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "a copy names region {}, whose host part the arena does not map",
                    page.arena
                ))
            })?;
        part.range(page.offset, page.bytes)
    }
}
